"""Framework-free part of the Sandhi split + type code (data, metrics, plots) - shared by the Keras and IndicBART notebooks.

Dataset line:  Complex_Word => Prefix + Suffix -> Sandhi_Name
"""
import os, re, time, zlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                             accuracy_score, balanced_accuracy_score, matthews_corrcoef)

import devnagri_reader as dr

START, STOP, PADCH = '&', '$', '*'
_LINE = re.compile(r'^(.+?)\s*=>\s*(.+?)\s*\+\s*(.+?)\s*->\s*(.+?)\s*$')


# ------------------------------------------------------------------ data
def load_dataset(path):
    """Returns DataFrame[word, prefix, suffix, sandhi_type] with the text cleaned but still in Kannada."""
    rows = []
    with open(path, encoding='utf-8') as fp:
        for line in fp:
            m = _LINE.match(line.strip())
            if not m:
                continue
            word, pre, suf = (dr.read_devnagri_text(x).replace(' ', '') for x in m.groups()[:3])
            if word and pre and suf:
                rows.append((word, pre, suf, m.group(4).strip()))
    return pd.DataFrame(rows, columns=['word', 'prefix', 'suffix', 'sandhi_type'])


def split_dataset(df, seed=1):
    """~80/20 split grouped by word (a word with two analyses never straddles the split).

    The fold of a word is a CRC32 hash of the word, so the split is identical in every Python / scikit-learn
    environment (the Keras and the IndicBART notebooks therefore score the very same test words).
    Rows are then shuffled: the file is sorted by sandhi type and Keras' validation_split takes the *last* rows.
    """
    is_test = np.array([zlib.crc32(w.encode('utf-8')) % 5 == 0 for w in df['word']])
    rng = np.random.RandomState(seed)
    tr, te = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    return (df.iloc[rng.permutation(tr)].reset_index(drop=True), df.iloc[rng.permutation(te)].reset_index(drop=True))


class Vectorizer:
    def __init__(self, df):
        chars = set(''.join(df['word'])) | set(''.join(df['prefix'])) | set(''.join(df['suffix'])) | {'+', START, STOP, PADCH}
        self.chars = sorted(chars)
        self.tok = {c: i for i, c in enumerate(self.chars)}
        self.V, self.PAD = len(self.chars), self.tok[PADCH]
        self.classes = sorted(df['sandhi_type'].unique(), key=lambda c: -(df['sandhi_type'] == c).sum())
        self.cls = {c: i for i, c in enumerate(self.classes)}
        self.max_enc = int(df['word'].str.len().max())
        self.max_dec = int((df['prefix'].str.len() + df['suffix'].str.len()).max()) + 3     # & ... + ... $

    def encode(self, words):
        x = np.zeros((len(words), self.max_enc, self.V), dtype='float32')
        x[:, :, self.PAD] = 1.0
        for i, w in enumerate(words):
            for t, ch in enumerate(w[:self.max_enc]):
                x[i, t, :] = 0.0
                x[i, t, self.tok[ch]] = 1.0
        return x

    def targets(self, df):
        n = len(df)
        dec_in = np.zeros((n, self.max_dec, self.V), dtype='float32'); dec_in[:, :, self.PAD] = 1.0
        dec_out = np.zeros_like(dec_in)
        for i, (p, s) in enumerate(zip(df['prefix'], df['suffix'])):
            for t, ch in enumerate(START + p + '+' + s + STOP):
                dec_in[i, t, self.PAD] = 0.0
                dec_in[i, t, self.tok[ch]] = 1.0
                if t > 0:
                    dec_out[i, t - 1, self.PAD] = 0.0
                    dec_out[i, t - 1, self.tok[ch]] = 1.0
        # positions after the stop token are padding in the target as well
        dec_out_pad = (dec_out.sum(-1) == 0)
        dec_out[dec_out_pad, self.PAD] = 1.0
        y_type = np.eye(len(self.classes), dtype='float32')[[self.cls[c] for c in df['sandhi_type']]]
        return dec_in, dec_out, y_type


def parse_split(s):
    if '+' in s:
        p, q = s.split('+', 1)
        return p, q.replace('+', '')
    return s, ''




# ------------------------------------------------------------------ metrics
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def split_metrics(pred_strings, test_df):
    """Scores for the split task. 'Split accuracy' = the whole 'prefix+suffix' string is exactly right."""
    gold = (test_df['prefix'] + '+' + test_df['suffix']).tolist()
    pp, ps = zip(*[parse_split(s) for s in pred_strings])
    exact = np.array([p == g for p, g in zip(pred_strings, gold)])
    pad = '∅'
    yt, yp = [], []
    for p, g in zip(pred_strings, gold):
        L = max(len(p), len(g))
        yt += list(g.ljust(L, pad)); yp += list(p.ljust(L, pad))
    yt, yp = np.array(yt), np.array(yp)
    keep = ~((yt == pad) & (yp == pad))
    yt, yp = yt[keep], yp[keep]
    labels = sorted(set(yt) | set(yp))
    cm = confusion_matrix(yt, yp, labels=labels)
    pw, rw, fw, _ = precision_recall_fscore_support(yt, yp, labels=labels, average='weighted', zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(yt, yp, labels=labels, average='macro', zero_division=0)
    scores = {'Samples': len(gold), 'Split accuracy (prefix+suffix)': exact.mean(),
              'Prefix accuracy': np.mean([a == b for a, b in zip(pp, test_df['prefix'])]),
              'Suffix accuracy': np.mean([a == b for a, b in zip(ps, test_df['suffix'])]),
              'Char accuracy': float(np.mean(yt == yp)),
              'Precision (w)': pw, 'Recall (w)': rw, 'F1 (w)': fw, 'F1 (macro)': fm,
              'Edit similarity': np.mean([1 - edit_distance(p, g) / max(len(p), len(g), 1) for p, g in zip(pred_strings, gold)])}
    return scores, cm, labels, exact


def type_metrics(probs, test_df, vec):
    y = np.array([vec.cls[c] for c in test_df['sandhi_type']])
    p = probs.argmax(-1)
    L = list(range(len(vec.classes)))
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, labels=L, average='weighted', zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, labels=L, average='macro', zero_division=0)
    scores = {'Samples': len(y), 'Accuracy': accuracy_score(y, p), 'Balanced accuracy': balanced_accuracy_score(y, p),
              'Precision (w)': pw, 'Recall (w)': rw, 'F1 (w)': fw,
              'Precision (macro)': pm, 'Recall (macro)': rm, 'F1 (macro)': fm,
              'MCC': matthews_corrcoef(y, p),
              'ROC-AUC (macro OvR)': roc_auc_score(y, probs, multi_class='ovr', average='macro', labels=L)}
    pc, rc, fc, sup = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    per_class = pd.DataFrame({'Precision': pc, 'Recall': rc, 'F1': fc, 'Support': sup}, index=vec.classes)
    return scores, confusion_matrix(y, p, labels=L), per_class


# ------------------------------------------------------------------ plots
def setup_plots():
    plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 220, 'text.hinting': 'none', 'text.hinting_factor': 1, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.spines.top': False, 'axes.spines.right': False})
    for f in ('Noto Sans Kannada', 'Noto Serif Kannada', 'Lohit Kannada', 'Tunga'):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = [f, 'DejaVu Sans']   # Kannada glyphs from f, Latin / digits fall back to DejaVu
            break


def plot_history(hist, title, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    ep = np.arange(1, len(hist['loss']) + 1)
    best = int(np.argmin(hist['val_loss'])) + 1
    for ax, key, label in zip(axes, ['loss', 'split_acc', 'type_accuracy'], ['Total loss', 'Split token accuracy', 'Type accuracy']):
        for pre, name, st in [('', 'Train', '-'), ('val_', 'Validation', '-'), ('test_', 'Test', '--')]:
            if pre + key in hist:
                ax.plot(ep, hist[pre + key], st, lw=1.6, label=name)
        ax.axvline(best, color='gray', ls=':', lw=1, label=f'Best val-loss epoch ({best})')
        ax.set_xlabel('Epoch'); ax.set_title(label); ax.legend(frameon=False)
    fig.suptitle(title, fontweight='bold'); fig.tight_layout()
    fig.savefig(path, bbox_inches='tight'); plt.show()


def draw_confusion(ax, cm, labels, title, fs=10):
    m = cm.astype(float) / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(m, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=fs, rotation=90 if len(labels) > 14 else 30, ha='center' if len(labels) > 14 else 'right')
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(title, fontsize=10); ax.grid(False)
    if len(labels) <= 16:
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f'{m[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if m[i, j] > 0.5 else 'black')
    return im


def plot_confusions(items, suptitle, path):
    fig, axes = plt.subplots(1, len(items), figsize=(8.5 * len(items), 7.5), squeeze=False)
    for ax, (title, cm, labels) in zip(axes[0], items):
        im = draw_confusion(ax, cm, labels, title)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label='Row-normalised share')
    fig.suptitle(suptitle, fontweight='bold')
    fig.savefig(path, bbox_inches='tight'); plt.show()


def plot_scores(split_scores, type_scores, title, path):
    """Two heat-map rows: split metrics and type metrics."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 5))
    for ax, sc, name in zip(axes, (split_scores, type_scores), ('Sandhi split', 'Sandhi type')):
        keys = [k for k in sc if k != 'Samples']
        vals = np.array([[sc[k] for k in keys]], dtype=float)
        ax.imshow(np.clip(vals, 0, 1), cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=25, ha='right', fontsize=10)
        ax.set_yticks([0]); ax.set_yticklabels([name]); ax.grid(False)
        for j, v in enumerate(vals[0]):
            ax.text(j, 0, f'{v:.3f}', ha='center', va='center', fontsize=9, color='white' if v > 0.6 else 'black')
    fig.suptitle(title, fontweight='bold'); fig.tight_layout()
    fig.savefig(path, bbox_inches='tight'); plt.show()
