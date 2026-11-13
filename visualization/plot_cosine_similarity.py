"""
Layer-wise cosine similarity between the edit prompt and the semantic anchors,
before and after editing (Figure 4 of the paper).

    python plot_cosine_similarity.py --sim_dir precomputed/rome/gpt-j-6B --model_name gpt-j-6B
"""
import argparse
import os

import numpy as np

from utils import plot_cosine_similarity


def main(args):
    mean_to_original = np.load(os.path.join(args.sim_dir, "mean_to_original.npy"))
    mean_to_target = np.load(os.path.join(args.sim_dir, "mean_to_target.npy"))
    print(f"Loaded similarities of {mean_to_target.shape[1]} edits over {mean_to_target.shape[0]} layers")

    save_path = args.save_path or os.path.join(args.sim_dir, "cosine_similarity.png")
    plot_cosine_similarity(mean_to_target, mean_to_original, args.model_name, args.edit_layer, save_path)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim_dir", default="precomputed/rome/gpt-j-6B",
                        help="Directory with mean_to_original.npy / mean_to_target.npy (output of latent_analysis.py).")
    parser.add_argument("--model_name", default="gpt-j-6B")
    parser.add_argument("--edit_layer", type=int, default=None, help="Defaults to 5 for GPT-J and 17 for GPT-2 XL.")
    parser.add_argument("--save_path", default=None)
    main(parser.parse_args())
