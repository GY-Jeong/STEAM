import collections
from fuzzywuzzy import fuzz
import json
from pprint import pprint
from typing import List, Optional

import numpy as np
from scipy.stats import hmean

from dsets import load_reference_triples
from util.globals import *


def main(
    dir_name,
    runs: Optional[List],
    first_n_cases=None,
    get_uncompressed=False,
    abs_path=False,
    knowledge_threshold=0,
    model_name=None,
):  # runs = None -> all runs
    summaries = []
    uncompressed = []

    # Number of reference triples per new target entity
    triple_data, _ = load_reference_triples(model_name)
    object_id_to_knowledge_cnt = {}
    for data in triple_data:
        object_id_to_knowledge_cnt[data['object_id']] = data['recalled_fact_cnt']


    for run_dir in (RESULTS_DIR / dir_name if not abs_path else dir_name).iterdir():
        portability_tot = 0
        portability_suc = 0
        # Skip if we're not interested
        if runs is not None and all(run not in str(run_dir) for run in runs):
            continue

        # Iterate through all case files
        cur_sum = collections.defaultdict(lambda: [])
        files = list(run_dir.glob("*case_*.json"))
        files.sort(key=lambda x: int(str(x).split("_")[-1].split(".")[0]))
        cases = 0
        for case_file in files:
            try:
                with open(case_file, "r") as f:
                    data = json.load(f)
            except json.JSONDecodeError:
                print(f"Could not decode {case_file} due to format error; skipping.")

            case_id = data["case_id"]

            object_id = data["requested_rewrite"]["target_new"]["id"]
            if object_id not in object_id_to_knowledge_cnt:
                continue
            if object_id_to_knowledge_cnt[object_id] < knowledge_threshold:
                continue
            
            if first_n_cases is not None and cases >= first_n_cases:
                break

            if ("portability" in data):
                port_text = data["portability"]["text"]
                port_target = data["portability"]["portability_target"]
            else:
                port_text = data["post"]["text"]
                port_target = data["post"]["portability_target"]

            # Portability: fuzzy match between the generated answer and the gold answer
            similarity = fuzz.partial_ratio(port_text, port_target)
            threshold = 70

            if similarity >= threshold:
                portability_suc = portability_suc+1

            portability_tot = portability_tot+1

            if "time" in data:
                cur_sum["time"].append(data["time"])

            for prefix in ["pre", "post"]:
                # Probability metrics for which new should be lower (better) than true
                for key in ["rewrite_prompts_probs", "paraphrase_prompts_probs"]:
                    if prefix not in data or key not in data[prefix]:
                        continue

                    sum_key_discrete = f"{prefix}_{key.split('_')[0]}_success"
                    sum_key_cont = f"{prefix}_{key.split('_')[0]}_diff"

                    cur_sum[sum_key_discrete].append(
                        np.mean(
                            [
                                x["target_true"] > x["target_new"]
                                for x in data[prefix][key]
                            ]
                        )
                    )
                    cur_sum[sum_key_cont].append(
                        np.mean(
                            [
                                np.exp(-x["target_new"]) - np.exp(-x["target_true"])
                                for x in data[prefix][key]
                            ]
                        )
                    )

                # Probability metrics for which true should be lower (better) than new
                sum_key_discrete = f"{prefix}_neighborhood_success"
                sum_key_cont = f"{prefix}_neighborhood_diff"
                key = "neighborhood_prompts_probs"
                if prefix in data and key in data[prefix]:
                    cur_sum[sum_key_discrete].append(
                        np.mean(
                            [
                                x["target_true"] < x["target_new"]
                                for x in data[prefix][key]
                            ]
                        )
                    )
                    cur_sum[sum_key_cont].append(
                        np.mean(
                            [
                                np.exp(-x["target_true"]) - np.exp(-x["target_new"])
                                for x in data[prefix][key]
                            ]
                        )
                    )

                # Accuracy-based evaluation metrics
                for key in ["rewrite", "paraphrase", "neighborhood"]:
                    sum_key = f"{prefix}_{key}_acc"
                    key = f"{key}_prompts_correct"

                    if prefix not in data or key not in data[prefix]:
                        continue

                    cur_sum[sum_key].append(np.mean(data[prefix][key]))

                # Generation metrics that can be directly averaged
                for key in ["ngram_entropy", "reference_score", "essence_score"]:
                    if prefix in data and key in data[prefix]:
                        cur_sum[f"{prefix}_{key}"].append(data[prefix][key])
            cases += 1
        if len(cur_sum) == 0:
            continue

        num_items = len(cur_sum[next(iter(cur_sum.keys()))])
        metadata = {
            "run_dir": str(run_dir),
            "num_cases": num_items,
            "port_acc": 0,
            "port_tot": 0,
            "port_suc": 0,
        }

        metadata["port_acc"] = round((portability_suc/portability_tot)*100, 2)
        metadata["port_tot"] = portability_tot
        metadata["port_suc"] = portability_suc

        uncompressed.append(dict(cur_sum, **metadata))

        cur_sum = {k: (np.mean(v), np.std(v)) for k, v in cur_sum.items()}
        for k, v in cur_sum.items():
            if all(exclude not in k for exclude in ["essence_score", "time"]):
                # Constant multiplication scales linearly with mean and stddev
                cur_sum[k] = tuple(np.around(z * 100, 2) for z in v)

        for prefix in ["pre", "post"]:
            for k_efficacy, k_generalization, k_specificity in [
                (
                    f"{prefix}_rewrite_success",
                    f"{prefix}_paraphrase_success",
                    f"{prefix}_neighborhood_success",
                ),
                # (
                #     f"{prefix}_rewrite_acc",
                #     f"{prefix}_paraphrase_acc",
                #     f"{prefix}_neighborhood_acc",
                # ),
            ]:
                if all(k in cur_sum for k in [k_efficacy, k_generalization, k_specificity]):
                    hmean_list = [
                        cur_sum[k_efficacy][0],
                        cur_sum[k_generalization][0],
                        cur_sum[k_specificity][0],
                    ]

                    # if f"{prefix}_ngram_entropy" in cur_sum:
                    #     hmean_list.append(2 ** (cur_sum[f"{prefix}_ngram_entropy"][0] / 100))
                    # if f"{prefix}_reference_score" in cur_sum:
                    #     hmean_list.append(cur_sum[f"{prefix}_reference_score"][0])

                    cur_sum[f"{prefix}_score"] = (hmean(hmean_list), np.nan)
                    if prefix == "post" and metadata["port_acc"] > 0:
                        # Edit score reported in the paper: harmonic mean of
                        # efficacy, paraphrase, neighborhood and portability
                        cur_sum["edit_score"] = (hmean(hmean_list + [metadata["port_acc"]]), np.nan)
                    break
        cur_sum.update(metadata)
        pprint(cur_sum)
        summaries.append(cur_sum)


    return uncompressed if get_uncompressed else summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir_name", 
        default=None,
        type=str, help="Name of directory to scan for runs."
    )
    parser.add_argument(
        "--runs",
        type=str,
        default=None,
        help="By default, summarizes each run in <dir_name>. "
        "If runs are specified, only evaluates those specific runs.",
    )
    parser.add_argument(
        "--first_n_cases",
        type=int,
        default=None,
        help="Restricts evaluation to first n cases in dataset. "
        "Useful for comparing different in-progress runs on the same slice of data.",
    )
    parser.add_argument(
        "--knowledge_threshold",
        type=int,
        default=0,
        help="Threshold for knowledge count",
    )
    parser.add_argument(
        "--model_name",
        choices=["Llama-3-8B", "Qwen2-7B", "gpt2-xl", "gpt-j"],
        default="gpt-j",
        help="Model to edit.",
        required=False,
    )
    args = parser.parse_args()

    main(
        args.dir_name,
        None if args.runs is None else args.runs.split(","),
        args.first_n_cases,
        knowledge_threshold=args.knowledge_threshold,
        model_name = args.model_name,
    )
