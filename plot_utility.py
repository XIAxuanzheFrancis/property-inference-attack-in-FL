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


def load_utility_npz(filename):
    path = SAVE_DIR + filename + "_utility.npz"
    data = np.load(path)

    eval_rounds    = data["eval_rounds"]
    client_losses  = data["client_losses"]
    client_accs    = data["client_accs"]
    client_recalls = data["client_recalls"]
    client_f1s     = data["client_f1s"]

    if "client_precs" in data:
        client_precs = data["client_precs"]
    else:
        client_precs = np.zeros_like(client_accs)
    if "global_losses" in data.files:
        global_losses  = data["global_losses"]
        global_accs    = data["global_accs"]
        global_recalls = data["global_recalls"]
        global_f1s     = data["global_f1s"]
        global_precs   = data["global_precs"]
    else:
        global_losses = global_accs = global_recalls = global_f1s = global_precs = None

    return eval_rounds, client_losses, client_accs, client_recalls, client_f1s, client_precs, global_losses, global_accs, global_recalls, global_f1s, global_precs


def plot_metric(eval_rounds, metric_array, metric_name, save_prefix=None, global_metric=None):
    n_clients = metric_array.shape[0]

    plt.figure()
    for cid in range(n_clients):
        if metric_array[cid].size == 0:
            continue
        plt.plot(eval_rounds, metric_array[cid], marker = 'o', label="Client {}".format(cid))

    if global_metric is not None and np.size(global_metric) > 0:
        plt.plot(eval_rounds,
             global_metric,
             marker='s',
             linestyle='--',
             label="Global U_test")
    plt.xlabel("FL rounds")
    plt.ylabel(metric_name)
    plt.title("{} vs FL rounds".format(metric_name))
    plt.legend()
    plt.grid(True)

    if save_prefix is not None:
        out_path = "{}_{}.png".format(save_prefix, metric_name.lower())
        plt.savefig(out_path, bbox_inches="tight")
        print("Saved figure:", out_path)


def main():
    parser = argparse.ArgumentParser(description="Plot per-client model utility metrics vs FL rounds.")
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

    print("Loading utility metrics from:", SAVE_DIR + filename + "_utility.npz")

    (eval_rounds,
     client_losses,
     client_accs,
     client_recalls,
     client_f1s,
     client_precs,
     global_losses,
     global_accs,
     global_recalls,
     global_f1s,
     global_precs) = load_utility_npz(filename)

    print("Eval rounds:", eval_rounds)
    print("Number of clients:", client_losses.shape[0])
    print("Number of evaluation points:", client_losses.shape[1])

    save_prefix = None
    if args.save_fig:
        save_prefix = SAVE_DIR + filename

    plot_metric(eval_rounds, client_losses,  "Loss",
                save_prefix=save_prefix, global_metric=global_losses)
    plot_metric(eval_rounds, client_accs,    "Accuracy",
                save_prefix=save_prefix, global_metric=global_accs)
    plot_metric(eval_rounds, client_recalls, "Recall",
                save_prefix=save_prefix, global_metric=global_recalls)
    plot_metric(eval_rounds, client_f1s,     "F1-score",
                save_prefix=save_prefix, global_metric=global_f1s)
    plot_metric(eval_rounds, client_precs,   "Precision",
                save_prefix=save_prefix, global_metric=global_precs)


if __name__ == "__main__":
    main()
