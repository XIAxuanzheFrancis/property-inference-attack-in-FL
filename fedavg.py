import os
import sys
import time
import lasagne
import numpy as np
import theano
import theano.tensor as T

from collections import OrderedDict
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score

from split_data import prepare_data_biased
from load_lfw import load_lfw_with_attrs, BINARY_ATTRS, MULTI_ATTRS

SAVE_DIR = './grads/'
if not os.path.exists(SAVE_DIR):
    os.mkdir(SAVE_DIR)



def build_cnn_feat_extractor(input_var=None, input_shape=(None, 3, 50, 50), n=128):
    assert isinstance(n, int)
    network = OrderedDict()
    network['input'] = lasagne.layers.InputLayer(shape=input_shape, input_var=input_var)
    network['conv1'] = lasagne.layers.Conv2DLayer(
        network['input'], num_filters=32, filter_size=(3, 3),
        nonlinearity=lasagne.nonlinearities.rectify,
        W=lasagne.init.GlorotUniform())
    network['pool1'] = lasagne.layers.MaxPool2DLayer(network['conv1'], pool_size=(2, 2))

    network['conv2'] = lasagne.layers.Conv2DLayer(
        network['pool1'], num_filters=64, filter_size=(3, 3),
        nonlinearity=lasagne.nonlinearities.rectify)
    network['pool2'] = lasagne.layers.MaxPool2DLayer(network['conv2'], pool_size=(2, 2))

    network['conv3'] = lasagne.layers.Conv2DLayer(
        network['pool2'], num_filters=n, filter_size=(3, 3),
        nonlinearity=lasagne.nonlinearities.rectify)
    network['pool3'] = lasagne.layers.MaxPool2DLayer(network['conv3'], pool_size=(2, 2))

    network['fc1'] = lasagne.layers.DenseLayer(
        network['pool3'],
        num_units=256,
        nonlinearity=lasagne.nonlinearities.rectify)
    return network


def build_cnn(input_var=None, classes=2, input_shape=(None, 3, 50, 50), n=128):
    network = build_cnn_feat_extractor(input_var, input_shape, n)
    network['fc2'] = lasagne.layers.DenseLayer(
        network['fc1'],
        num_units=classes,
        nonlinearity=lasagne.nonlinearities.linear)
    return network


def iterate_minibatches(inputs, targets, batchsize, shuffle=False):
    assert len(inputs) == len(targets)
    if shuffle:
        indices = np.arange(len(inputs))
        np.random.shuffle(indices)

    for start_idx in range(0, len(inputs) - batchsize + 1, batchsize):
        if shuffle:
            excerpt = indices[start_idx:start_idx + batchsize]
        else:
            excerpt = slice(start_idx, start_idx + batchsize)
        yield inputs[excerpt], targets[excerpt]


def build_worker(input_shape, classes=2, lr=0.01, seed=54321):
    lasagne.random.set_rng(np.random.RandomState(seed))

    input_var = T.tensor4('inputs')
    target_var = T.ivector('targets')

    network_dict = build_cnn(input_var, classes=classes, input_shape=input_shape)
    network = network_dict['fc2']
    prediction = lasagne.layers.get_output(network)
    prediction = lasagne.nonlinearities.softmax(prediction)

    loss = lasagne.objectives.categorical_crossentropy(prediction, target_var)
    loss = loss.mean()

    params = lasagne.layers.get_all_params(network, trainable=True)
    updates = lasagne.updates.sgd(loss, params, lr)

    train_fn = theano.function([input_var, target_var], loss, updates=updates)
    return params, train_fn



def train_fedavg_lfw(task='gender',
                     attr='race',
                     prop_id=2,
                     p_prop=0.5,
                     n_workers=2,
                     num_rounds=300,
                     local_epochs=1,
                     batchsize=32,
                     lr=0.01,
                     train_size=0.3,
                     seed=12345):

    x, y, prop = load_lfw_with_attrs(task, attr)
    prop_dict = MULTI_ATTRS[attr] if attr in MULTI_ATTRS else BINARY_ATTRS[attr]
    print 'Training {} and inferring {} property {} with {} data'.format(
        task, attr, prop_dict[prop_id], len(x))

    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    prop = np.asarray(prop, dtype=np.int32)

    indices = np.arange(len(x))
    prop_indices = indices[prop == prop_id]
    nonprop_indices = indices[prop != prop_id]
    prop[prop_indices] = 1
    prop[nonprop_indices] = 0

    data = (x, y, prop)
    splitted_X, splitted_y, X_test, y_test = prepare_data_biased(
        data,
        train_size=train_size,
        n_workers=n_workers,
        p_prop=p_prop,
        seed=seed,
        victim_all_nonprop=False
    )

    p_test = y_test[:, 1]
    y_test = y_test[:, 0]


    client_datasets = []
    for i in range(n_workers):
        if i == 0:
            X_i = np.vstack([splitted_X[0][0], splitted_X[0][1]])
            y_i = np.concatenate([splitted_y[0][0][:, 0],
                                  splitted_y[0][1][:, 0]])
        else:
            X_i = splitted_X[i]
            y_i = splitted_y[i][:, 0]

        X_i = np.asarray(X_i, dtype=np.float32)
        y_i = np.asarray(y_i, dtype=np.int32)
        client_datasets.append((X_i, y_i))
        print 'Client {} has {} samples'.format(i, len(X_i))

    classes = len(np.unique(y_test))
    input_shape = (None, 3, x.shape[2], x.shape[3]) if x.ndim == 4 else (None, 3, 62, 47)

    input_var = T.tensor4('inputs')
    target_var = T.ivector('targets')

    network_dict = build_cnn(input_var, classes=classes, input_shape=input_shape)
    network = network_dict['fc2']

    test_prediction = lasagne.layers.get_output(network, deterministic=True)
    test_prediction_prob = lasagne.nonlinearities.softmax(test_prediction)

    test_loss_vec = lasagne.objectives.categorical_crossentropy(test_prediction_prob, target_var)
    test_loss = test_loss_vec.mean()

    test_acc = T.sum(T.eq(T.argmax(test_prediction, axis=1), target_var),
                     dtype=theano.config.floatX)

    val_fn = theano.function([input_var, target_var], [test_loss, test_acc])
    pred_fn = theano.function([input_var], T.argmax(test_prediction, axis=1))

    global_params = lasagne.layers.get_all_params(network, trainable=True)

    worker_params = []
    worker_train_fns = []
    for i in range(n_workers):
        p_i, train_fn_i = build_worker(input_shape, classes=classes, lr=lr, seed=seed + i)
        worker_params.append(p_i)
        worker_train_fns.append(train_fn_i)


    for p_list in worker_params:
        for p_g, p_l in zip(global_params, p_list):
            p_l.set_value(p_g.get_value())

    client_losses = [[] for _ in range(n_workers)]
    client_accs = [[] for _ in range(n_workers)]
    client_recalls = [[] for _ in range(n_workers)]
    client_f1s = [[] for _ in range(n_workers)]
    client_precs = [[] for _ in range(n_workers)]
    eval_rounds = []

    #FedAvg
    eval_interval = 10
    start_time = time.time()

    for rnd in range(num_rounds):
        for p_list in worker_params:
            for p_g, p_l in zip(global_params, p_list):
                p_l.set_value(p_g.get_value())

        n_samples_list = []
        for cid in range(n_workers):
            X_c, y_c = client_datasets[cid]
            n_c = len(X_c)
            n_samples_list.append(n_c)

            for _ in range(local_epochs):
                for xb, yb in iterate_minibatches(X_c, y_c, batchsize=batchsize, shuffle=True):
                    worker_train_fns[cid](xb, yb)

        total_n = float(sum(n_samples_list))
        for idx, p_g in enumerate(global_params):
            avg_param = None
            for cid in range(n_workers):
                w_c = worker_params[cid][idx].get_value()
                weight = n_samples_list[cid] / total_n
                if avg_param is None:
                    avg_param = weight * w_c
                else:
                    avg_param += weight * w_c
            p_g.set_value(avg_param.astype(np.float32))

        if (rnd + 1) % eval_interval == 0:
            eval_rounds.append(rnd + 1)

            test_loss_val, test_acc_val = val_fn(X_test, y_test)
            test_loss_val = float(test_loss_val)
            test_acc_val = float(test_acc_val) / len(y_test) * 100.0

            sys.stderr.write("Round {} / {} took {:.3f}s\n".format(
                rnd + 1, num_rounds, time.time() - start_time))
            sys.stderr.write("  [global] test loss {:.4f}, test acc {:.2f} %\n".format(
                test_loss_val, test_acc_val))
            start_time = time.time()

            for cid, (X_c, y_c) in enumerate(client_datasets):
                if len(X_c) == 0:
                    continue

                loss_c, _ = val_fn(X_c, y_c)
                loss_c = float(loss_c)

                y_pred = pred_fn(X_c)
                y_true = y_c

                acc_c = accuracy_score(y_true, y_pred)
                rec_c = recall_score(y_true, y_pred, average='macro')
                f1_c = f1_score(y_true, y_pred, average='macro')
                prec_c = precision_score(y_true, y_pred, average='macro')

                client_losses[cid].append(loss_c)
                client_accs[cid].append(acc_c)
                client_recalls[cid].append(rec_c)
                client_f1s[cid].append(f1_c)
                client_precs[cid].append(prec_c)

                sys.stderr.write(
                    "  [client {}] loss {:.4f}, acc {:.3f}, prec {:.3f}, recall {:.3f}, f1 {:.3f}\n".format(
                        cid, loss_c, acc_c, prec_c, rec_c, f1_c
                    )
                )

    eval_rounds_arr = np.array(eval_rounds)
    client_losses_arr = np.array(client_losses)
    client_accs_arr = np.array(client_accs)
    client_recalls_arr = np.array(client_recalls)
    client_f1s_arr = np.array(client_f1s)
    client_precs_arr = np.array(client_precs)

    filename = "lfw_fedavg_{}_{}_{}".format(task, attr, prop_id)
    np.savez(os.path.join(SAVE_DIR, filename + "_utility.npz"),
             eval_rounds=eval_rounds_arr,
             client_losses=client_losses_arr,
             client_accs=client_accs_arr,
             client_recalls=client_recalls_arr,
             client_f1s=client_f1s_arr,
             client_precs=client_precs_arr)

    print "Saved FedAvg utility metrics to:", os.path.join(SAVE_DIR, filename + "_utility.npz")


if __name__ == '__main__':
    train_fedavg_lfw(
        task='gender',
        attr='race',
        prop_id=2,
        p_prop=0.5,
        n_workers=2,
        num_rounds=100,
        local_epochs=1,
        batchsize=32,
        lr=0.01,
        train_size=0.3,
        seed=12345
    )
