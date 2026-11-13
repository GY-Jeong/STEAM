"""
Step 2. Keep only the reference triples that the (unedited) model already knows.

Each triple (s, r, o*) collected in step 1 is verbalized with the prompt templates of
relation r in `relation_dict.json`. A triple is kept if, for any template, greedy
decoding from the prompt reproduces the object o* exactly. Kept triples are stored
with the prompt that recalled the object and the mean probability of the object
tokens, sorted by that probability. These recalled triples are the semantic anchors
used by STEAM.

Output format (list, one item per target entity):
    {"object", "object_id", "survival_rate", "recalled_fact_cnt",
     "recalled_fact": [{"subject", "subject_id", "relation", "relation_id",
                        "prediction_prob", "prompt"}, ...]}
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

RELATION_DICT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relation_dict.json")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def recall_object(model, tok, prompt, target, device):
    """
    Greedily decodes len(target) tokens after `prompt`.

    Returns (is_recalled, mean probability of the target tokens).
    """
    target_tokens = tok.encode(target, add_special_tokens=False)
    prompt_tok = tok(prompt, return_tensors="pt").to(device)
    gen = model.generate(
        input_ids=prompt_tok["input_ids"],
        attention_mask=prompt_tok["attention_mask"],
        max_new_tokens=len(target_tokens),
        pad_token_id=tok.eos_token_id,
        do_sample=False,
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )
    probs = F.softmax(torch.stack(gen.scores, dim=1), dim=-1)
    target_prob = probs.gather(
        2, torch.tensor(target_tokens, device=device).unsqueeze(0).unsqueeze(-1)
    ).squeeze(-1).mean(dim=1).item()

    gen_tokens = gen.sequences[0].tolist()
    is_recalled = np.mean(np.equal(target_tokens, gen_tokens[-len(target_tokens):])) == 1.0
    return is_recalled, target_prob


def filter_object(model, tok, item, relation_dict, device):
    target = item["object_name"]
    if target[0] != " ":
        # Space required for correct tokenization
        target = " " + target

    filtered_item = {
        "object": item["object_name"],
        "object_id": item["object_id"],
        "survival_rate": 0.0,
        "recalled_fact_cnt": 0,
        "recalled_fact": [],
    }
    for fact in item["triples"]:
        for prompt in relation_dict[fact["relation_id"]]:
            prompt = prompt.format(fact["subject"])
            is_recalled, prediction_prob = recall_object(model, tok, prompt, target, device)
            if is_recalled:
                filtered_item["recalled_fact"].append({**fact, "prediction_prob": prediction_prob, "prompt": prompt})
                filtered_item["recalled_fact_cnt"] += 1
                break

    filtered_item["recalled_fact"].sort(key=lambda x: x["prediction_prob"], reverse=True)
    if len(item["triples"]) > 0:
        filtered_item["survival_rate"] = round(filtered_item["recalled_fact_cnt"] / len(item["triples"]) * 100, 1)
    return filtered_item


def main(args):
    seed_everything(42)
    device = f"cuda:{args.device}"

    with open(RELATION_DICT_PATH, "r") as f:
        relation_dict = json.load(f)
    with open(args.input, "r", encoding="utf-8") as f:
        triple_data = json.load(f)

    token = os.environ.get("HF_TOKEN")
    dtype = torch.float16 if args.fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_name, token=token, torch_dtype=dtype).to(device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(args.model_name, token=token)
    tok.pad_token = tok.eos_token

    # Resume from a partially written output file
    filtered = []
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            filtered = json.load(f)
    done = {item["object_id"] for item in filtered}

    for item in tqdm(triple_data, desc="Filtering triples"):
        if item["object_id"] in done or item["object_name"] is None:
            continue
        try:
            filtered_item = filter_object(model, tok, item, relation_dict, device)
        except Exception as e:
            print(f"Error processing object {item['object_name']}: {e}")
            continue
        print(f"Object: {filtered_item['object']}, Recalled Fact Count: {filtered_item['recalled_fact_cnt']}, "
              f"Survival Rate: {filtered_item['survival_rate']}")
        filtered.append(filtered_item)

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(filtered, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="EleutherAI/gpt-j-6B")
    parser.add_argument("--input", default="./outputs/counterfact_plus_triples.json",
                        help="Output of collect_wikidata_triples.py")
    parser.add_argument("--output", default="./outputs/counterfact_plus_gpt-j-6b.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    main(parser.parse_args())
