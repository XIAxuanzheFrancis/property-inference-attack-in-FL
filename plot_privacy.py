import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from distributed_sgd import SAVE_DIR


def build_filename(task='gender', attr='race', prop_id=2, k=5, alpha_B=0.0, n_workers=2):
    filename = "lfw_psMT_{}_{}_{}_alpha{}_k{}".format(task, attr, prop_id, alpha_B, k)
    if n_workers > 2:
        filename += "_n{}".format(n_workers)
    return filename


def load_privacy_npz(filename):
    path = SAVE_DIR + filename + "_privacy.npz"
    data = np.load(path)

    privacy_rounds = data["privacy_rounds"]
    privacy_aucs = data["privacy_aucs"]
    privacy_f1s = data["privacy_f1s"]

    return privacy_rounds, privacy_aucs, privacy_f1s


def plot_metric(rounds, values, metric_name, save_prefix=None):
    plt.figure()
    plt.plot(rounds, values, marker='o')
    plt.xlabel("FL rounds")
    plt.ylabel(metric_name)
    plt.title("{} vs FL rounds".format(metric_name))
    plt.grid(True)
    plt.ylim(0.5, 1)
    if save_prefix is not None:
        out_path = "{}_privacy_{}.png".format(save_prefix, metric_name.lower())
        plt.savefig(out_path, bbox_inches="tight")
        print("Saved figure:", out_path)


def main():
    parser = argparse.ArgumentParser(description="Plot privacy metrics (AUC, F1) vs FL rounds.")
    parser.add_argument("--task", type=str, default="gender")
    parser.add_argument("--attr", type=str, default="race")
    parser.add_argument("--prop_id", type=int, default=2)
    parser.add_argument("--alpha_B", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--n_workers", type=int, default=2)
    parser.add_argument("--save_fig", action="store_true")

    args = parser.parse_args()

    filename = build_filename(
        task=args.task,
        attr=args.attr,
        prop_id=args.prop_id,
        k=args.k,
        alpha_B=args.alpha_B,
        n_workers=args.n_workers
    )

    print("Loading privacy metrics from:", SAVE_DIR + filename + "_privacy.npz")

    privacy_rounds, privacy_aucs, privacy_f1s = load_privacy_npz(filename)

    print("Privacy eval rounds:", privacy_rounds)
    print("Number of evaluation points:", len(privacy_rounds))

    save_prefix = None
    if args.save_fig:
        save_prefix = SAVE_DIR + filename

    plot_metric(privacy_rounds, privacy_aucs, "AUC", save_prefix=save_prefix)
    plot_metric(privacy_rounds, privacy_f1s, "F1-score", save_prefix=save_prefix)


if __name__ == "__main__":
    main()
