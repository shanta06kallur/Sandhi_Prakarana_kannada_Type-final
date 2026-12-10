"""Keras part of the Sandhi split + type code: encoder with a split decoder and a type classifier head.

Data loading, metrics and plots live in sandhi_type_common (also used by the IndicBART notebook).
"""
import time
import numpy as np
import keras
from keras import ops
from keras.models import Model
from keras.layers import Input, SimpleRNN, LSTM, Dense, Dropout, Bidirectional, Concatenate

from sandhi_type_common import *


# ------------------------------------------------------------------ model
def make_masked_acc(pad_idx, name='acc'):
    def masked_acc(y_true, y_pred):
        keep = 1.0 - y_true[..., pad_idx]
        hit = ops.cast(ops.equal(ops.argmax(y_true, -1), ops.argmax(y_pred, -1)), 'float32')
        return ops.sum(hit * keep) / ops.maximum(ops.sum(keep), 1.0)
    masked_acc.__name__ = name
    return masked_acc


def build_models(kind, vec, latent=128, type_hidden=64, dropout=0.3):
    """kind: 'RNN' | 'LSTM' | 'BiLSTM'. Returns (train_model, encoder_model, decoder_model)."""
    V, n_cls = vec.V, len(vec.classes)
    enc_in = Input(shape=(None, V))
    if kind == 'RNN':
        _, h = SimpleRNN(latent, return_state=True)(enc_in)
        states, dec_dim, dec_layer = [h], latent, SimpleRNN(latent, return_sequences=True, return_state=True)
    elif kind == 'LSTM':
        _, h, c = LSTM(latent, return_state=True)(enc_in)
        states, dec_dim, dec_layer = [h, c], latent, LSTM(latent, return_sequences=True, return_state=True)
    elif kind == 'BiLSTM':
        _, fh, fc, bh, bc = Bidirectional(LSTM(latent, return_state=True))(enc_in)
        states = [Concatenate()([fh, bh]), Concatenate()([fc, bc])]
        dec_dim, dec_layer = 2 * latent, LSTM(2 * latent, return_sequences=True, return_state=True)
    else:
        raise ValueError(kind)

    dec_in = Input(shape=(None, V))
    dec_seq, *_ = dec_layer(dec_in, initial_state=states)
    split_dense = Dense(V, activation='softmax', name='split')
    split_out = split_dense(dec_seq)

    t = Dense(type_hidden, activation='relu')(Concatenate()(states) if len(states) > 1 else states[0])
    type_out = Dense(n_cls, activation='softmax', name='type')(Dropout(dropout)(t))

    model = Model([enc_in, dec_in], [split_out, type_out])
    model.compile(optimizer='rmsprop',
                  loss={'split': 'categorical_crossentropy', 'type': 'categorical_crossentropy'},
                  metrics={'split': [make_masked_acc(vec.PAD, 'acc')], 'type': ['accuracy']})

    encoder_model = Model(enc_in, states + [type_out])
    st_in = [Input(shape=(dec_dim,)) for _ in states]
    step_seq, *step_states = dec_layer(dec_in, initial_state=st_in)
    decoder_model = Model([dec_in] + st_in, [split_dense(step_seq)] + step_states)
    return model, encoder_model, decoder_model


class EpochLogger(keras.callbacks.Callback):
    def __init__(self, test_data, every=10):
        super().__init__()
        self.test_data, self.every, self.history, self.t0 = test_data, every, {}, None

    def on_train_begin(self, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        res = self.model.evaluate(*self.test_data, batch_size=512, verbose=0, return_dict=True)
        logs.update({'test_' + k: v for k, v in res.items()})
        for k, v in logs.items():
            self.history.setdefault(k, []).append(float(v))
        n = epoch + 1
        if n == 1 or n % self.every == 0:
            keys = ['loss', 'split_acc', 'type_accuracy', 'val_loss', 'val_split_acc', 'val_type_accuracy', 'test_split_acc', 'test_type_accuracy']
            print(f'Epoch {n:>3} | ' + ' | '.join(f'{k}: {logs[k]:.4f}' for k in keys if k in logs) + f' | {time.time() - self.t0:5.0f}s')


# ------------------------------------------------------------------ decoding
def predict(encoder_model, decoder_model, vec, words, batch=512):
    """Greedy-decode the split and return (split_strings, type_probabilities)."""
    x = vec.encode(words)
    outs = encoder_model.predict(x, batch_size=batch, verbose=0)
    states, type_probs = list(outs[:-1]), outs[-1]
    n, V = len(words), vec.V
    rev = {i: c for c, i in vec.tok.items()}
    target = np.zeros((n, 1, V), dtype='float32'); target[:, 0, vec.tok[START]] = 1.0
    idx_all = np.zeros((n, vec.max_dec), dtype=int)
    for t in range(vec.max_dec):
        o = decoder_model.predict([target] + states, batch_size=batch, verbose=0)
        probs, states = o[0], list(o[1:])
        idx = probs[:, -1, :].argmax(-1)
        idx_all[:, t] = idx
        target = np.zeros((n, 1, V), dtype='float32'); target[np.arange(n), 0, idx] = 1.0
    decoded = []
    for row in idx_all:
        s = ''
        for i in row:
            if rev[i] == STOP:
                break
            s += rev[i]
        decoded.append(s.replace(PADCH, '').replace(START, ''))
    return decoded, type_probs
