from __future__ import print_function
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


SAVE_DIR = './grads/'


def plot_metric(eval_rounds, client_values, metric_name, save_prefix=None, save_fig=False):
    plt.figure()
    n_clients = client_values.shape[0]

    for cid in range(n_clients):
        plt.plot(eval_rounds,
                 client_values[cid],
                 marker='o',
                 linestyle='-',
                 label='Client {}'.format(cid))

    plt.xlabel('Federated rounds')
    plt.ylabel(metric_name)
    plt.title('{} per client'.format(metric_name))
    plt.legend(loc='best')
    plt.grid(True)

    if save_fig and save_prefix is not None:
        metric_tag = metric_name.lower().replace(' ', '_').replace('-', '_')
        out_path = '{}_{}.png'.format(save_prefix, metric_tag)
        plt.savefig(out_path, bbox_inches='tight')
        print('Saved figure:', out_path)
        plt.close()
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz_path',
                        type=str,
                        default=os.path.join(SAVE_DIR, 'lfw_fedavg_gender_race_2_utility.npz'),
                        help='Path to fedavg utility npz file')
    parser.add_argument('--save_fig',
                        action='store_true',
                        help='Save figures instead of showing them')
    args = parser.parse_args()

    npz_path = args.npz_path
    print('Loading FedAvg utility metrics from:', npz_path)

    data = np.load(npz_path)
    eval_rounds = data['eval_rounds']
    client_losses = data['client_losses']
    client_accs = data['client_accs']
    client_recalls = data['client_recalls']
    client_f1s = data['client_f1s']
    client_precs = data['client_precs']

    print('Eval rounds:', eval_rounds)
    print('Number of clients:', client_losses.shape[0])
    print('Number of evaluation points:', client_losses.shape[1])

    base = os.path.splitext(npz_path)[0]
    save_prefix = base

    plot_metric(eval_rounds, client_losses, 'Loss',
                save_prefix=save_prefix, save_fig=args.save_fig)
    plot_metric(eval_rounds, client_accs, 'Accuracy',
                save_prefix=save_prefix, save_fig=args.save_fig)
    plot_metric(eval_rounds, client_precs, 'Precision',
                save_prefix=save_prefix, save_fig=args.save_fig)
    plot_metric(eval_rounds, client_recalls, 'Recall',
                save_prefix=save_prefix, save_fig=args.save_fig)
    plot_metric(eval_rounds, client_f1s, 'F1-score',
                save_prefix=save_prefix, save_fig=args.save_fig)


if __name__ == '__main__':
    main()
