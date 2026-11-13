from pathlib import Path

import yaml

EDITING_ROOT = Path(__file__).resolve().parent.parent

with open(EDITING_ROOT / "globals.yml", "r") as stream:
    data = yaml.safe_load(stream)

(RESULTS_DIR, DATA_DIR, STATS_DIR, HPARAMS_DIR, KV_DIR, BENCHMARK_DIR) = (
    EDITING_ROOT / z
    for z in [
        data["RESULTS_DIR"],
        data["DATA_DIR"],
        data["STATS_DIR"],
        data["HPARAMS_DIR"],
        data["KV_DIR"],
        data["BENCHMARK_DIR"],
    ]
)

REMOTE_ROOT_URL = data["REMOTE_ROOT_URL"]
