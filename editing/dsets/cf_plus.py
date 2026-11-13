import gzip
import json
import typing
from pathlib import Path

from torch.utils.data import Dataset

from util.globals import *

# Model name keyword -> file stem of the reference triples (semantic anchors)
# collected from Wikidata and filtered by `data_construction/filter_recalled_triples.py`.
MODEL_KEYS = {
    "gpt-j": "gpt-j-6b",
    "gpt2-xl": "gpt2-xl",
    "llama": "llama3-8b",
    "qwen": "qwen2-7b",
}


def load_json(path):
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        path = path.with_name(path.name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def model_key(model_name: str) -> str:
    for keyword, key in MODEL_KEYS.items():
        if keyword in model_name.lower():
            return key
    raise ValueError(f"Unsupported model: {model_name}")


def reference_triple_path(model_name: str, ds_name: str = "counterfact_plus") -> Path:
    return BENCHMARK_DIR / "reference_triples" / f"{ds_name}_{model_key(model_name)}.json.gz"


def load_reference_triples(model_name: str, ds_name: str = "counterfact_plus"):
    """
    Returns (triple_data, entity_to_triple_idx), where triple_data[i]["recalled_fact"]
    holds the reference triples of the object entity triple_data[i]["object_id"].
    """
    triple_data = load_json(reference_triple_path(model_name, ds_name))
    entity_to_triple_idx = {sample["object_id"]: idx for idx, sample in enumerate(triple_data)}
    return triple_data, entity_to_triple_idx


class CFPlusDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        multi: bool = False,
        size: typing.Optional[int] = None,
        *args,
        **kwargs,
    ):
        cf_loc = BENCHMARK_DIR / "counterfact_plus.json"
        self.triple_data, self.entity_to_triple_idx = load_reference_triples(kwargs["model_name"])
        original = load_json(cf_loc)

        # Keep only edits whose new target has enough reference triples
        cutoff = kwargs.get("knowledge_cutoff", 32)
        self.data = []
        for item in original:
            target_new_id = item["requested_rewrite"]["target_new"]["id"]
            triple_idx = self.entity_to_triple_idx[target_new_id]
            if len(self.triple_data[triple_idx]["recalled_fact"]) < cutoff:
                continue
            self.data.append(item)

        if size is not None:
            self.data = self.data[:size]

        print(f"Loaded dataset with {len(self)} elements")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]
