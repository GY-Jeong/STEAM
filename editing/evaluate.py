import json
import os
import shutil
from pathlib import Path
from time import time
from typing import Tuple, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import AttributeSnippets, CFPlusDataset, get_tfidf_vectorizer
from util.eval_utils.eval_utils_counterfact import compute_rewrite_quality_counterfact
from util.eval_utils.eval_utils_one_hop import compute_rewrite_quality_one_hop
from pmet import PMETHyperParams, apply_pmet_to_model
from rome_original import ROMEHyperParams, apply_rome_to_model
from r_rome import R_ROMEHyperParams, apply_r_rome_to_model
from steam_pmet import STEAM_PMETHyperParams, apply_steam_pmet_to_model
from steam_rome import STEAM_ROMEHyperParams, apply_steam_rome_to_model
from steam_r_rome import STEAM_R_ROMEHyperParams, apply_steam_r_rome_to_model
from util import nethook
from util.globals import *

ALG_DICT = {
    "ROME": (ROMEHyperParams, apply_rome_to_model),
    "R-ROME": (R_ROMEHyperParams, apply_r_rome_to_model),
    "PMET": (PMETHyperParams, apply_pmet_to_model),
    "STEAM_ROME": (STEAM_ROMEHyperParams, apply_steam_rome_to_model),
    "STEAM_R_ROME": (STEAM_R_ROMEHyperParams, apply_steam_r_rome_to_model),
    "STEAM_PMET": (STEAM_PMETHyperParams, apply_steam_pmet_to_model),
}

DS_DICT = {
    "cf-plus": (CFPlusDataset, compute_rewrite_quality_counterfact),
}

# Number of reference triples sampled per edit (knowledge_cnt) -> minimum number of
# reference triples an edit must have to be evaluated (knowledge_cutoff).
KNOWLEDGE_CUTOFF = {128: 32, 32: 16, 16: 8}


def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    hparams_fname: str,
    ds_name: str,
    dataset_size_limit: int,
    continue_from_run: str,
    skip_generation_tests: bool,
    generation_test_interval: int,
    conserve_memory: bool,
    dir_name: str,
    num_edits: int = 1,
    use_cache: bool = False,
    model_path: str = None,
    device: int = 0,
    lambda_weight: float = 5.0,
    knowledge_cnt: int = 64,
    trial: int = 1,
    alignment_range: Tuple[int, int] = (13, 18),
):
    # Set algorithm-specific variables
    params_class, apply_algo = ALG_DICT[alg_name]
    is_steam = "STEAM" in alg_name

    # Determine run directory
    # Create new dir if not continuing from prev run OR prev run doesn't exist
    if (
        continue_from_run is None
        or not (run_dir := RESULTS_DIR / dir_name / continue_from_run).exists()
    ):
        continue_from_run = None
    if continue_from_run is None:
        if is_steam:
            run_id = f'batch_{num_edits}_{int(lambda_weight)}_{alignment_range[0]}_{alignment_range[1]}_{model_name.split("/")[-1]}'
        else:
            run_id = f'batch_{num_edits}_{model_name.split("/")[-1]}'
        run_dir = RESULTS_DIR / dir_name / f"trial_{trial}" / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be stored at {run_dir}")

    # Get run hyperparameters
    params_path = (
        run_dir / "params.json"
        if continue_from_run is not None
        else HPARAMS_DIR / alg_name / hparams_fname
    )
    hparams = params_class.from_json(params_path)
    hparams.device = device

    if not (run_dir / "params.json").exists():
        shutil.copyfile(params_path, run_dir / "params.json")
    print(f"Executing {alg_name} with parameters {hparams}")

    model_kwargs = {
        "output_hidden_states": True,
        "return_dict_in_generate": True
    }

    # Instantiate vanilla model
    token = os.environ.get("HF_TOKEN")
    if type(model_name) is str:
        model_id = model_path + model_name if model_path else model_name
        print(f"Instantiating model: {model_name} from {model_id}")
        model = AutoModelForCausalLM.from_pretrained(model_id, token=token, **model_kwargs).to(f"cuda:{device}")
        tok = AutoTokenizer.from_pretrained(model_id, token=token)
        tok.pad_token = tok.eos_token
    else:
        model, tok = model_name
        model_name = model.config._name_or_path

    print(f"tok.padding_side: {tok.padding_side}")
    tok.padding_side = 'right'
    hparams.tok_padding_side = tok.padding_side

    # Load data
    print("Loading dataset, attribute snippets, tf-idf data")
    snips = AttributeSnippets(DATA_DIR) if not skip_generation_tests else None
    vec = get_tfidf_vectorizer(DATA_DIR) if not skip_generation_tests else None

    ds_class, ds_eval_method = DS_DICT[ds_name]
    knowledge_cutoff = KNOWLEDGE_CUTOFF.get(knowledge_cnt, 32)
    ds = ds_class(DATA_DIR, tok=tok, size=dataset_size_limit, model_name=model_name, knowledge_cutoff=knowledge_cutoff)

    # Get cache templates
    cache_template = None
    if use_cache:
        cache_template = (
            KV_DIR
            / f"{model_name.replace('/', '_')}_{alg_name}"
            / f"{ds_name}_layer_{{}}_{{}}_clamp_{{}}_case_{{}}.npz"
        )
        print(f"Will load cache from {cache_template}")
    print(f"kvs cache template: {cache_template}")

    # Iterate through dataset
    for record_chunks in chunks(ds, num_edits):
        case_result_template = str(run_dir / "{}_edits-case_{}.json")

        # Is the chunk already done?
        already_finished = True
        for record in record_chunks:
            if not Path(
                case_result_template.format(num_edits, record["case_id"])
            ).exists():
                already_finished = False
                break
        if already_finished:
            continue

        # Compute weight changes + record weights that changed
        case_ids = [record["case_id"] for record in record_chunks]
        args_conserve_memory = (
            dict(return_orig_weights_device=("cpu" if conserve_memory else f"cuda:{device}"))
            if conserve_memory
            else dict()
        )
        etc_args = dict(cache_template=cache_template) if "PMET" in alg_name else dict()

        # Reference triples (semantic anchors) of the new target entity
        steam_args = dict()
        if is_steam:
            target_new_ids = [record['requested_rewrite']['target_new']['id'] for record in record_chunks]
            if num_edits > 1:
                selected_triples = [ds.triple_data[ds.entity_to_triple_idx[target_new_id]]['recalled_fact'] for target_new_id in target_new_ids]
            else:
                selected_triples = ds.triple_data[ds.entity_to_triple_idx[target_new_ids[0]]]['recalled_fact']
            steam_args = dict(triple_knowledge=selected_triples, knowledge_cnt=knowledge_cnt, lambda_weight=lambda_weight, alignment_range=alignment_range)
        start = time()

        edited_model, weights_copy = apply_algo(
            model,
            tok,
            [
                {"case_id": record["case_id"], **record["requested_rewrite"]}
                for record in record_chunks
            ],
            hparams,
            copy=False,
            return_orig_weights=True,
            **args_conserve_memory,
            **etc_args,
            **steam_args,
        )
        exec_time = time() - start
        print("Execution took", exec_time)

        # Evaluate new model
        print("Start evaluation")
        start = time()
        gen_test_vars = [snips, vec]
        for record in record_chunks:
            out_file = Path(case_result_template.format(num_edits, record["case_id"]))
            if out_file.exists():
                print(f"Skipping {out_file}; already exists")
                continue

            metrics = {
                "case_id": record["case_id"],
                "grouped_case_ids": case_ids,
                "num_edits": num_edits,
                "requested_rewrite": record["requested_rewrite"],
                "time": exec_time,
                "post": ds_eval_method(
                    edited_model,
                    tok,
                    record,
                    *(
                        gen_test_vars
                        if record["case_id"] % generation_test_interval == 0
                        else [None, None]
                    ),  # Only test generation every generation_test_interval cases
                    device
                ),
                "portability": compute_rewrite_quality_one_hop(
                    model=edited_model,
                    tok=tok,
                    record=record,
                )
            }

            # Dump metrics in .json
            with open(out_file, "w") as f:
                json.dump(metrics, f, indent=1)

        # Restore original weights
        with torch.no_grad():
            for k, v in weights_copy.items():
                nethook.get_parameter(model, k)[...] = v.to(f"cuda:{device}")
        print("Evaluation took", time() - start)


def chunks(arr, n):
    """Yield successive n-sized chunks from arr."""
    for i in range(0, len(arr), n):
        yield arr[i : i + n]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alg_name",
        choices=list(ALG_DICT.keys()),
        default="STEAM_ROME",
        help="Editing algorithm to use. Results are saved in results/<alg_name>/trial_<trial>/<run_id>.",
        required=False,
    )
    parser.add_argument(
        "--model_path",
        default=None,
        help="Optional local directory prefix; the model is loaded from <model_path><model_name>.",
    )
    parser.add_argument(
        "--model_name",
        choices=["EleutherAI/gpt-j-6B", "meta-llama/Meta-Llama-3-8B", "Qwen/Qwen2-7B", "gpt2-xl"],
        default="EleutherAI/gpt-j-6B",
        help="Model to edit.",
        required=False,
    )
    parser.add_argument(
        "--hparams_fname",
        type=str,
        default="gpt-j-6b.json",
        help="Name of hyperparameters file, located in the hparams/<alg_name> folder.",
        required=False,
    )
    parser.add_argument(
        "--ds_name",
        choices=list(DS_DICT.keys()),
        default="cf-plus",
        help="Dataset to perform evaluations on (CounterFact+).",
    )
    parser.add_argument(
        "--continue_from_run",
        type=str,
        default=None,
        help="If continuing from previous run, set to run_id. Otherwise, leave as None.",
    )
    parser.add_argument(
        "--dataset_size_limit",
        type=int,
        default=None,
        help="Truncate the dataset to first n records.",
    )
    parser.add_argument(
        "--skip_generation_tests",
        dest="skip_generation_tests",
        action="store_true",
        help="Only run fast probability-based tests without slow generation tests. "
        "Useful for quick debugging and hyperparameter sweeps.",
    )
    parser.add_argument(
        "--generation_test_interval",
        type=int,
        default=1,
        help="One generation test is performed every [flag_value] iterations. If -1, generation tests are skipped.",
    )
    parser.add_argument(
        "--conserve_memory",
        dest="conserve_memory",
        action="store_true",
        help="Reduce memory usage during evaluation at the cost of a minor slowdown. "
        "Backs up model weights on CPU instead of GPU.",
    )
    parser.add_argument(
        "--num_edits",
        type=int,
        default=1,
        help="Number of rewrites to perform simultaneously (batch editing with PMET / STEAM_PMET).",
    )
    parser.add_argument(
        "--use_cache",
        dest="use_cache",
        action="store_true",
        help="Use cached k/v pairs (PMET / STEAM_PMET). The cache key does not include "
        "lambda / alignment range, so clear it when changing those.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Device to run the algorithm on.",
    )
    parser.add_argument(
        "--lambda_weight",
        type=float,
        default=5.0,
        help="Weight of the STEAM alignment loss (lambda).",
    )
    parser.add_argument(
        "--knowledge_cnt",
        type=int,
        default=64,
        help="Maximum number of reference triples (semantic anchors) sampled per edit.",
    )
    parser.add_argument(
        "--trial",
        type=int,
        default=1,
        help="Trial number (results of each trial are stored separately).",
    )
    parser.add_argument(
        "--alignment_start",
        type=int,
        default=13,
        help="First hidden-state index of the alignment layer range (inclusive).",
    )
    parser.add_argument(
        "--alignment_end",
        type=int,
        default=18,
        help="Last hidden-state index of the alignment layer range (exclusive).",
    )
    parser.set_defaults(skip_generation_tests=False, conserve_memory=False, use_cache=False)
    args = parser.parse_args()

    main(
        args.alg_name,
        args.model_name,
        args.hparams_fname,
        args.ds_name,
        args.dataset_size_limit,
        args.continue_from_run,
        args.skip_generation_tests,
        args.generation_test_interval,
        args.conserve_memory,
        dir_name=args.alg_name,
        num_edits=args.num_edits,
        use_cache=args.use_cache,
        model_path=args.model_path,
        device=args.device,
        lambda_weight=args.lambda_weight,
        knowledge_cnt=args.knowledge_cnt,
        trial=args.trial,
        alignment_range=(args.alignment_start, args.alignment_end),
    )
