"""
Latent-space analysis of edited knowledge (Figures 1, 4, 5 and 6 of the paper).

For every edit (s, r, o -> o*) of the analysis set, this script
  1. extracts, with the unedited model, the residual streams of the reference triples
     (semantic anchors) of o* and of the edit prompt,
  2. applies the edit with ROME or STEAM (ROME + STEAM),
  3. extracts the residual stream of the edit prompt again with the edited model,
  4. computes the layer-wise cosine similarity between the anchor mean and the edit
     prompt before / after editing, and optionally draws the 3D PCA of all of them.

Similarities are saved as `<output_dir>/<alg>/<model>/*.npy` and can be plotted with
`plot_cosine_similarity.py`.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import (
    compute_cosine_similarities,
    get_hidden_states_by_layer,
    get_hidden_states_for_target_knowledge,
    plot_embeddings_3d_by_layer,
)
from dsets import load_json, load_reference_triples
from rome_original import ROMEHyperParams, apply_rome_to_model
from steam_rome import STEAM_ROMEHyperParams, apply_steam_rome_to_model
from util import nethook
from util.globals import BENCHMARK_DIR, HPARAMS_DIR

HPARAMS_FNAMES = {"gpt-j-6B": "gpt-j-6b.json", "gpt2-xl": "gpt2-xl.json"}


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(args):
    seed_everything(42)
    model_short = args.model_name.split("/")[-1]
    device = f"cuda:{args.device}"

    params_class = STEAM_ROMEHyperParams if args.alg_name == "STEAM_ROME" else ROMEHyperParams
    hparams = params_class.from_json(HPARAMS_DIR / args.alg_name / HPARAMS_FNAMES[model_short])
    hparams.device = args.device

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, output_hidden_states=True, return_dict_in_generate=True
    ).to(device)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    hparams.tok_padding_side = tok.padding_side

    dataset = load_json(BENCHMARK_DIR / "counterfact_1000.json")
    triple_data, entity_to_triple_idx = load_reference_triples(args.model_name, ds_name="counterfact_1000")
    plot_ids = set(load_json(args.case_ids)) if args.plot_3d else set()

    save_dir = os.path.join(args.output_dir, args.alg_name.lower(), model_short)
    os.makedirs(save_dir, exist_ok=True)

    all_mean_to_target_sims = []
    all_mean_to_original_target_sims = []
    all_target_to_original_target_sims = []
    cos = torch.nn.CosineSimilarity(dim=-1)

    for idx, sample in enumerate(dataset):
        rewrite = sample["requested_rewrite"]
        triple_idx = entity_to_triple_idx.get(rewrite["target_new"]["id"])
        if triple_idx is None or triple_data[triple_idx]["recalled_fact_cnt"] < args.min_anchors:
            continue
        print(f"[{idx}] {rewrite['prompt'].format(rewrite['subject'])} -> {rewrite['target_new']['str']}")

        # 1. Anchors and edit prompt before editing
        hidden_states, generated_text, _ = get_hidden_states_by_layer(
            model, tok, hparams, sample, triple_data, entity_to_triple_idx, knowledge_cnt=args.anchor_cnt
        )

        # 2. Edit
        request = [{"case_id": sample["case_id"], **rewrite}]
        if args.alg_name == "STEAM_ROME":
            _, weights_copy = apply_steam_rome_to_model(
                model, tok, request, hparams,
                triple_knowledge=triple_data[triple_idx]["recalled_fact"],
                knowledge_cnt=args.knowledge_cnt,
                copy=False,
                return_orig_weights=True,
                lambda_weight=args.lambda_weight,
                alignment_range=(args.alignment_start, args.alignment_end),
            )
        else:
            _, weights_copy = apply_rome_to_model(model, tok, request, hparams, copy=False, return_orig_weights=True)

        # 3. Edit prompt after editing
        target_hidden_states, target_text = get_hidden_states_for_target_knowledge(model, tok, hparams, sample, " ")
        hidden_states["target_knowledge"] = target_hidden_states.permute(1, 0, 2)
        generated_text["target_knowledge"] = target_text

        # 4. Layer-wise cosine similarity to the anchor mean
        mean_to_target_sim, mean_to_original_target_sim = compute_cosine_similarities(
            hidden_states["mean_of_triple_knowledge"],
            hidden_states["target_knowledge"],
            hidden_states["original_target_knowledge"],
        )
        target_to_original_target_sim = cos(
            hidden_states["target_knowledge"], hidden_states["original_target_knowledge"]
        )[0]
        all_mean_to_target_sims.append(mean_to_target_sim.squeeze().cpu().numpy())
        all_mean_to_original_target_sims.append(mean_to_original_target_sim.squeeze().cpu().numpy())
        all_target_to_original_target_sims.append(target_to_original_target_sim.cpu().numpy())

        if idx in plot_ids:
            plot_embeddings_3d_by_layer(
                triple_hidden_states=hidden_states["triple_knowledge"],
                target_hidden_states=hidden_states["target_knowledge"],
                original_target_hidden_states=hidden_states["original_target_knowledge"],
                generated_triple_text=generated_text["triple_knowledge"],
                generated_target_text=generated_text["target_knowledge"],
                generated_original_target_text=generated_text["original_target_knowledge"],
                title=rewrite["target_new"]["str"],
                save_path=os.path.join(save_dir, "pca", f"{rewrite['target_new']['str']}_{idx}"),
            )

        # Restore original weights
        with torch.no_grad():
            for k, v in weights_copy.items():
                nethook.get_parameter(model, k)[...] = v.to(device)

    # (num_layers, num_samples)
    mean_to_target = np.stack(all_mean_to_target_sims).transpose(1, 0)
    mean_to_original = np.stack(all_mean_to_original_target_sims).transpose(1, 0)
    np.save(f"{save_dir}/mean_to_target.npy", mean_to_target)
    np.save(f"{save_dir}/mean_to_original.npy", mean_to_original)
    np.save(f"{save_dir}/mean_to_target_avg.npy", mean_to_target.mean(axis=1))
    np.save(f"{save_dir}/mean_to_original_avg.npy", mean_to_original.mean(axis=1))
    np.save(f"{save_dir}/avg_target_to_original_target.npy", np.stack(all_target_to_original_target_sims).mean(axis=0))
    with open(f"{save_dir}/args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved similarities of {mean_to_target.shape[1]} edits to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--alg_name", choices=["ROME", "STEAM_ROME"], default="ROME")
    parser.add_argument("--model_name", choices=["EleutherAI/gpt-j-6B", "gpt2-xl"], default="EleutherAI/gpt-j-6B")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--min_anchors", type=int, default=32,
                        help="Skip edits whose new target has fewer reference triples.")
    parser.add_argument("--anchor_cnt", type=int, default=32,
                        help="Number of anchors used for the analysis / visualization.")
    parser.add_argument("--knowledge_cnt", type=int, default=64,
                        help="Maximum number of anchors used by STEAM during editing.")
    parser.add_argument("--lambda_weight", type=float, default=5.0)
    parser.add_argument("--alignment_start", type=int, default=13)
    parser.add_argument("--alignment_end", type=int, default=18)
    parser.add_argument("--plot_3d", action="store_true", help="Draw 3D PCA plots for the edits in --case_ids.")
    parser.add_argument("--case_ids", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_ids.json"),
                        help="Indices (into data/counterfact_1000.json) of the edits to draw with --plot_3d.")
    parser.add_argument("--output_dir", default="./outputs")
    main(parser.parse_args())
