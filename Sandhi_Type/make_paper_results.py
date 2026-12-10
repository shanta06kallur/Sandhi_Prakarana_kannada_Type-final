"""Builds every table (LaTeX) and figure (600 dpi) of the manuscript from the stored per-seed runs in results/seeds/.

    python make_paper_results.py

Reads   results/seeds/<model>_seed<k>_*                 split + type (run_seed.py)
        results/seeds/formation_<model>_seed<k>_*       formation    (run_task_seed.py)
        results/seeds/windowsplit_<model>_seed<k>_*     two-stage window splitting (run_task_seed.py)
Writes  ../Manuscript_TALLIP/tables/*.tex, ../Manuscript_TALLIP/figures/*.png|pdf, results/paper_numbers.json, results/paper_*.csv
Nothing is trained here; a task or model whose runs are missing is skipped with a note.
"""
import os, sys, json, itertools, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sandhi_type_common as L

SEED_DIR = os.path.join(HERE, 'results', 'seeds')
RES = os.path.join(HERE, 'results')
PAPER = os.path.join(HERE, '..', os.environ.get('PAPER_DIR', 'Manuscript_TALLIP'))
LETTERS = os.environ.get('PANEL_LETTERS') == '1'
TAB, FIG = os.path.join(PAPER, 'tables'), os.path.join(PAPER, 'figures')
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

SEEDS = [42, 1, 2, 3, 4]
MODELS = ['RNN', 'LSTM', 'BiLSTM', 'IndicBART', 'mT5']
REC = ['RNN', 'LSTM', 'BiLSTM']
N_BOOT = 10000
TYPE_EN = {'ಲೋಪ ಸಂಧಿ': 'Lopa', 'ಆಗಮ ಸಂಧಿ': 'Aagama', 'ವೃದ್ಧಿ ಸಂಧಿ': 'Vriddhi', 'ಗುಣ ಸಂಧಿ': 'Guna', 'ಯಣ್ ಸಂಧಿ': 'Yan', 'ಜಶ್ತ್ವ ಸಂಧಿ': 'Jashtva',
           'ಅನುನಾಸಿಕ ಸಂಧಿ': 'Anunasika', 'ಸವರ್ಣದೀರ್ಘ ಸಂಧಿ': 'Savarnadeergha', 'ಆದೇಶ ಸಂಧಿ': 'Aadesha', 'ಶ್ಚುತ್ವ ಸಂಧಿ': 'Shchutva'}
FAMILY = {'Lopa': 'Kannada', 'Aagama': 'Kannada', 'Aadesha': 'Kannada', 'Savarnadeergha': 'Sanskrit vowel', 'Guna': 'Sanskrit vowel', 'Vriddhi': 'Sanskrit vowel',
          'Yan': 'Sanskrit vowel', 'Jashtva': 'Sanskrit consonant', 'Shchutva': 'Sanskrit consonant', 'Anunasika': 'Sanskrit consonant'}
COL = {'RNN': '#4477AA', 'LSTM': '#EE6677', 'BiLSTM': '#228833', 'IndicBART': '#CCBB44', 'mT5': '#AA3377', 'BiLSTM (two-stage)': '#66CCEE',
       'LSTM (two-stage)': '#BBBBBB', 'RNN (two-stage)': '#999933'}
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'], 'savefig.dpi': 600, 'figure.dpi': 110, 'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.spines.top': False, 'axes.spines.right': False})
NUM = {}                                                         # every number quoted in the text ends up here


def load(prefix, model):
    """-> (list of score dicts, list of prediction frames) over SEEDS, or None if a run is missing."""
    sc, pr = [], []
    for s in SEEDS:
        stem = os.path.join(SEED_DIR, f'{prefix}{model.lower()}_seed{s}')
        if not os.path.exists(stem + '_scores.json'):
            return None
        sc.append(json.load(open(stem + '_scores.json', encoding='utf-8')))
        pr.append(pd.read_csv(stem + '_predictions.csv', encoding='utf-8-sig', keep_default_na=False))
    return sc, pr


def ms(v, d=2):
    v = np.asarray(v, float) * 100
    return f'{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}'


def bold_best(rows, cols):
    """rows: list of dict(label=..., vals={col: array}); returns LaTeX body with the best mean per column in bold."""
    best = {c: max(np.mean(r['vals'][c]) for r in rows if c in r['vals']) for c in cols}
    out = []
    for r in rows:
        cells = []
        for c in cols:
            if c not in r['vals']:
                cells.append('--'); continue
            t = ms(r['vals'][c])
            cells.append('\\textbf{' + t + '}' if np.isclose(np.mean(r['vals'][c]), best[c]) else t)
        out.append(' & '.join([r['label']] + r.get('pre', []) + cells) + ' \\\\')
        if r.get('rule'):
            out.append('\\midrule')
    return '\n'.join(out)


def write(name, text):
    with open(os.path.join(TAB, name), 'w', encoding='utf-8') as fp:
        fp.write(text + '\n')


def ttl(ax, text, i):
    if LETTERS:
        ax.set_title(chr(97 + i), loc='left', fontweight='bold', fontsize=11)
    else:
        ax.set_title(text, fontsize=10)


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight')


def params(n):
    return f'{n / 1e6:.1f} M' if n >= 1e6 else f'{n / 1e3:.1f} K'


def pfmt(p):
    return '$<$ 0.001' if p < 0.001 else f'{p:.3f}'


# ---------------------------------------------------------------------------------------------------------- data
df = L.load_dataset(os.path.join(HERE, '..', 'Data', 'sandhiset.txt'))
train_df, test_df = L.split_dataset(df, seed=1)
classes = list(df['sandhi_type'].value_counts().index)
gold_type = test_df['sandhi_type'].to_numpy()
wlen = test_df['word'].str.len().to_numpy()
NUM['data'] = {'pairs': len(df), 'distinct_words': int(df['word'].nunique()), 'train': len(train_df), 'test': len(test_df),
               'train_fit': len(train_df) - int(0.2 * len(train_df)), 'validation': int(0.2 * len(train_df)),
               'mean_word_len': float(df['word'].str.len().mean()), 'max_word_len': int(df['word'].str.len().max()),
               'distinct_input_pairs': int(len(df.drop_duplicates(['prefix', 'suffix']))),
               'ambiguous_input_pairs': int((df.groupby(['prefix', 'suffix'])['word'].nunique() > 1).sum()),
               'words_with_two_analyses': int((df.groupby('word').size() > 1).sum()),
               'test_prefix_seen': float(np.mean(test_df['prefix'].isin(set(train_df['prefix'])))),
               'test_suffix_seen': float(np.mean(test_df['suffix'].isin(set(train_df['suffix']))))}
ex = df.groupby('sandhi_type').first()
rows = []
for c in classes:
    e = TYPE_EN[c]
    rows.append(f"{e} & {FAMILY[e]} & {(df.sandhi_type == c).sum():,} & {100 * (df.sandhi_type == c).mean():.1f} & {(train_df.sandhi_type == c).sum():,} & {(test_df.sandhi_type == c).sum():,} & "
                f"\\kn{{{ex.loc[c, 'word']}}} $\\Rightarrow$ \\kn{{{ex.loc[c, 'prefix']}}} + \\kn{{{ex.loc[c, 'suffix']}}} \\\\")
rows.append(f"\\midrule\nTotal & & {len(df):,} & 100.0 & {len(train_df):,} & {len(test_df):,} & \\\\")
write('tab_corpus.tex', '\n'.join(rows))

# ---------------------------------------------------------------------------------------------------------- load runs
joint = {m: load('', m) for m in MODELS}
form = {m: load('formation_', m) for m in MODELS}
win = {m: load('windowsplit_', m) for m in REC}
for name, d in [('split+type', joint), ('formation', form), ('window split', win)]:
    miss = [m for m, v in d.items() if v is None]
    print(f'{name}: {"all runs present" if not miss else "MISSING " + ", ".join(miss)}')
joint = {m: v for m, v in joint.items() if v}; form = {m: v for m, v in form.items() if v}; win = {m: v for m, v in win.items() if v}
for d in (joint, form, win):
    for m, (sc, pr) in d.items():
        key = 'Complex word' if 'Complex word' in pr[0] else 'Gold word'
        assert all(p[key].tolist() == test_df['word'].tolist() for p in pr), f'{m}: runs not aligned with the test set'

J = lambda m, f: np.array([f(s) for s in joint[m][0]])
F = lambda m, k: np.array([s['scores'][k] for s in form[m][0]])
W = lambda m, k: np.array([s['scores'][k] for s in win[m][0]])
# per-word correctness [seed, word]
C = {'formation': {m: np.stack([p['Correct'].astype(str).eq('True').to_numpy() for p in form[m][1]]) for m in form},
     'split': {m: np.stack([p['Split correct'].astype(str).eq('True').to_numpy() for p in joint[m][1]]) for m in joint},
     'type': {m: np.stack([p['Type correct'].astype(str).eq('True').to_numpy() for p in joint[m][1]]) for m in joint},
     'joint': {m: np.stack([p['Both correct'].astype(str).eq('True').to_numpy() for p in joint[m][1]]) for m in joint}}
for m in win:
    C['split'][m + ' (two-stage)'] = np.stack([p['Split correct'].astype(str).eq('True').to_numpy() for p in win[m][1]])

# ---------------------------------------------------------------------------------------------------------- Table: formation
if form:
    cols = ['Word accuracy', 'Char accuracy', 'F1 (w)', 'F1 (macro)', 'Edit similarity']
    rows = [{'label': m, 'pre': [params(form[m][0][0]['parameters'])], 'vals': {c: F(m, c) for c in cols}, 'rule': m == 'BiLSTM' and len(form) > 3} for m in MODELS if m in form]
    write('tab_formation.tex', bold_best(rows, cols))
    NUM['formation'] = {m: {c: [float(F(m, c).mean() * 100), float(F(m, c).std(ddof=1) * 100)] for c in cols} | {'per_seed_word_acc': (F(m, 'Word accuracy') * 100).round(2).tolist()} for m in form}

# ---------------------------------------------------------------------------------------------------------- Table: splitting
if joint:
    cols = ['Word accuracy', 'Prefix accuracy', 'Suffix accuracy', 'Edit similarity']
    kmap = {'Word accuracy': 'Split accuracy (prefix+suffix)', 'Prefix accuracy': 'Prefix accuracy', 'Suffix accuracy': 'Suffix accuracy', 'Edit similarity': 'Edit similarity'}
    rows = []
    for m in REC:
        if m in joint:
            rows.append({'label': m, 'pre': ['end-to-end', params(joint[m][0][0]['parameters'])], 'vals': {c: J(m, lambda s, c=c: s['split'][kmap[c]]) for c in cols}})
    if rows: rows[-1]['rule'] = True
    for m in REC:
        if m in win:
            rows.append({'label': m, 'pre': ['two-stage window', params(win[m][0][0]['parameters'])], 'vals': {c: W(m, c) for c in cols}})
    if win: rows[-1]['rule'] = True
    for m in ('IndicBART', 'mT5'):
        if m in joint:
            rows.append({'label': m, 'pre': ['end-to-end', params(joint[m][0][0]['parameters'])], 'vals': {c: J(m, lambda s, c=c: s['split'][kmap[c]]) for c in cols}})
    write('tab_splitting.tex', bold_best(rows, cols))
    NUM['splitting'] = {r['label'] + ' | ' + r['pre'][0]: {c: [float(np.mean(r['vals'][c]) * 100), float(np.std(r['vals'][c], ddof=1) * 100)] for c in cols} |
                        {'per_seed': (np.asarray(r['vals']['Word accuracy']) * 100).round(2).tolist()} for r in rows}

    # ------------------------------------------------------------------------------------------------------ Table: type + joint
    cols = ['Accuracy', 'Balanced accuracy', 'F1 (macro)', 'MCC', 'ROC-AUC (macro OvR)', 'Joint']
    rows = [{'label': m, 'vals': {c: (J(m, lambda s: s['joint_accuracy']) if c == 'Joint' else J(m, lambda s, c=c: s['type'][c])) for c in cols}, 'rule': m == 'BiLSTM'} for m in MODELS if m in joint]
    write('tab_type.tex', bold_best(rows, cols))
    NUM['type'] = {r['label']: {c: [float(np.mean(r['vals'][c]) * 100), float(np.std(r['vals'][c], ddof=1) * 100)] for c in cols} for r in rows}

# ---------------------------------------------------------------------------------------------------------- Table: two-stage diagnostics
if win:
    cols = ['Stage 1 window accuracy (all test words)', 'Oracle word accuracy, gold window (all test words)', 'Word accuracy']
    rows = [{'label': m, 'pre': [params(win[m][0][0]['stage1_parameters']), params(win[m][0][0]['stage2_parameters'])], 'vals': {c: W(m, c) for c in cols}} for m in REC if m in win]
    write('tab_twostage.tex', bold_best(rows, cols))
    s0 = win[next(iter(win))][0][0]['scores']
    NUM['twostage'] = {m: {c: [float(W(m, c).mean() * 100), float(W(m, c).std(ddof=1) * 100)] for c in cols + ['Stage 1 ROC-AUC']} for m in win}
    NUM['twostage']['windowable_test'] = s0['Windowable test words']; NUM['twostage']['windowable_train'] = s0['Windowable training pairs']
    # share of errors caused by stage 1 (window misplaced) for the BiLSTM
    for m in win:
        wc = np.stack([p['Window correct'].astype(str).eq('True').to_numpy() for p in win[m][1]]); sc_ = C['split'][m + ' (two-stage)']
        NUM['twostage'][m]['errors_with_wrong_window_pct'] = float(100 * ((~sc_) & (~wc)).sum() / max((~sc_).sum(), 1))
        NUM['twostage'][m]['acc_given_right_window_pct'] = float(100 * (sc_ & wc).sum() / max(wc.sum(), 1))

# ---------------------------------------------------------------------------------------------------------- significance
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(test_df), size=(N_BOOT, len(test_df)))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty_like(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); out[i] = min(1.0, run)
    return out


def compare(task, a, b):
    A, B = C[task][a], C[task][b]
    sa, sb = A.mean(1), B.mean(1)
    t = stats.ttest_ind(sb, sa, equal_var=False)
    u = stats.mannwhitneyu(sb, sa, alternative='two-sided', method='exact')
    pm = [stats.binomtest(int((A[i] & ~B[i]).sum()), int((A[i] ^ B[i]).sum()), 0.5).pvalue if (A[i] ^ B[i]).sum() else 1.0 for i in range(len(SEEDS))]
    d = B.mean(0) - A.mean(0); bd = d[boot_idx].mean(1)
    pb = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
    return {'task': task, 'A': a, 'B': b, 'A_mean': sa.mean() * 100, 'A_std': sa.std(ddof=1) * 100, 'B_mean': sb.mean() * 100, 'B_std': sb.std(ddof=1) * 100,
            'diff': (sb.mean() - sa.mean()) * 100, 't': float(t.statistic), 'df': float(t.df), 'p_welch': float(t.pvalue), 'U': float(u.statistic), 'p_mwu': float(u.pvalue),
            'ci_lo': float(np.percentile(bd, 2.5) * 100), 'ci_hi': float(np.percentile(bd, 97.5) * 100), 'p_boot': float(pb),
            'mcnemar_sig': int((holm(pm) < 0.05).sum()), 'mcnemar_p_max': float(max(holm(pm))),
            'b_mean': float(np.mean([(A[i] & ~B[i]).sum() for i in range(len(SEEDS))])), 'c_mean': float(np.mean([(~A[i] & B[i]).sum() for i in range(len(SEEDS))]))}


PAIRS = [('formation', 'BiLSTM', 'IndicBART'), ('formation', 'BiLSTM', 'mT5'), ('formation', 'IndicBART', 'mT5'),
         ('split', 'BiLSTM', 'IndicBART'), ('split', 'BiLSTM (two-stage)', 'IndicBART'), ('split', 'BiLSTM (two-stage)', 'mT5'), ('split', 'IndicBART', 'mT5'),
         ('type', 'BiLSTM', 'IndicBART'), ('type', 'BiLSTM', 'mT5'), ('type', 'IndicBART', 'mT5'),
         ('joint', 'BiLSTM', 'IndicBART'), ('joint', 'IndicBART', 'mT5')]
sig = [compare(*p) for p in PAIRS if p[1] in C[p[0]] and p[2] in C[p[0]]]
TASKNAME = {'formation': 'Formation', 'split': 'Splitting', 'type': 'Type', 'joint': 'Split + type'}
lines, last = [], None
for r in sig:
    if last and r['task'] != last:
        lines.append('\\midrule')
    last = r['task']
    pb = f"$<$ {1 / N_BOOT:.4f}" if r['p_boot'] == 0 else f"{r['p_boot']:.4f}"
    lines.append(f"{TASKNAME[r['task']]} & {r['A']} $\\rightarrow$ {r['B']} & {r['diff']:+.2f} & [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] & "
                 f"$t({r['df']:.1f}) = {r['t']:.2f}$ & {pfmt(r['p_welch'])} & {r['U']:.0f} & {pfmt(r['p_mwu'])} & {pb} & {r['mcnemar_sig']}/5 \\\\")
write('tab_significance.tex', '\n'.join(lines))
NUM['significance'] = sig
pd.DataFrame(sig).to_csv(os.path.join(RES, 'paper_significance.csv'), index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------------------------------------------------- by sandhi type
def by_type(c):                                    # c: [seed, word] -> (mean%, std%) per class
    per_seed = np.stack([[c[i][gold_type == t].mean() for t in classes] for i in range(c.shape[0])]) * 100
    return per_seed.mean(0), per_seed.std(0, ddof=1)


n_cls = [int((gold_type == t).sum()) for t in classes]
bt = {}
for task, keys in [('formation', [m for m in MODELS if m in C['formation']]),
                   ('split', [k for k in ['BiLSTM', 'BiLSTM (two-stage)', 'IndicBART', 'mT5'] if k in C['split']]),
                   ('type', [m for m in ['BiLSTM', 'IndicBART', 'mT5'] if m in C['type']])]:
    bt[task] = {k: by_type(C[task][k]) for k in keys}
    if not keys:
        continue
    best = np.max(np.stack([bt[task][k][0] for k in keys]), 0)
    lines = []
    for i, t in enumerate(classes):
        cells = [(f"\\textbf{{{bt[task][k][0][i]:.1f}}}" if np.isclose(bt[task][k][0][i], best[i]) else f"{bt[task][k][0][i]:.1f}") + f" {{\\scriptsize$\\pm${bt[task][k][1][i]:.1f}}}" for k in keys]
        lines.append(f"{TYPE_EN[t]} & {n_cls[i]} & " + ' & '.join(cells) + ' \\\\')
    write(f'tab_bytype_{task}.tex', '% columns: ' + ', '.join(keys) + '\n' + '\n'.join(lines))
NUM['by_type'] = {task: {k: {TYPE_EN[t]: [float(v[0][i]), float(v[1][i])] for i, t in enumerate(classes)} for k, v in d.items()} for task, d in bt.items()}

# ---------------------------------------------------------------------------------------------------------- type identification: per class + confusion
if joint:
    lab = {t: i for i, t in enumerate(classes)}
    y = np.array([lab[t] for t in gold_type])
    per = {}
    for m in [k for k in ['BiLSTM', 'IndicBART', 'mT5'] if k in joint]:
        f1s, cms = [], []
        for p in joint[m][1]:
            yp = np.array([lab.get(t, -1) for t in p['Pred type']])
            f1s.append(precision_recall_fscore_support(y, yp, labels=range(len(classes)), zero_division=0)[2])
            cms.append(confusion_matrix(y, yp, labels=range(len(classes))))
        per[m] = (np.mean(f1s, 0) * 100, np.std(f1s, 0, ddof=1) * 100, np.sum(cms, 0))
    keys = list(per)
    best = np.max(np.stack([per[k][0] for k in keys]), 0)
    write('tab_type_perclass.tex', '% columns: ' + ', '.join(keys) + '\n' + '\n'.join(
        f"{TYPE_EN[t]} & {n_cls[i]} & " + ' & '.join((f"\\textbf{{{per[k][0][i]:.1f}}}" if np.isclose(per[k][0][i], best[i]) else f"{per[k][0][i]:.1f}") + f" {{\\scriptsize$\\pm${per[k][1][i]:.1f}}}" for k in keys) + ' \\\\'
        for i, t in enumerate(classes)))
    NUM['type_f1'] = {k: {TYPE_EN[t]: float(per[k][0][i]) for i, t in enumerate(classes)} for k in keys}
    conf = {}
    for k in keys:
        cm = per[k][2].astype(float); off = cm.copy(); np.fill_diagonal(off, 0)
        top = sorted(((off[i, j], i, j) for i in range(len(classes)) for j in range(len(classes)) if off[i, j] > 0), reverse=True)[:6]
        conf[k] = [{'gold': TYPE_EN[classes[i]], 'pred': TYPE_EN[classes[j]], 'share_of_gold_pct': float(100 * v / cm[i].sum()), 'count_5seeds': int(v)} for v, i, j in top]
    NUM['type_confusions'] = conf
    fig, axes = plt.subplots(1, len(keys), figsize=(4.3 * len(keys), 4.4), squeeze=False)
    en = [TYPE_EN[t] for t in classes]
    for ax, k in zip(axes[0], keys):
        ttl(ax, k, keys.index(k))
        cm = per[k][2].astype(float); mrow = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(mrow, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(len(en))); ax.set_yticks(range(len(en))); ax.set_xticklabels(en, rotation=60, ha='right', fontsize=7); ax.set_yticklabels(en if k == keys[0] else [], fontsize=7)
        ax.set_xlabel('Predicted'); ax.grid(False)
        if k == keys[0]: ax.set_ylabel('True')
        for i in range(len(en)):
            for j in range(len(en)):
                if mrow[i, j] >= 0.005:
                    ax.text(j, i, f'{100 * mrow[i, j]:.0f}', ha='center', va='center', fontsize=6, color='white' if mrow[i, j] > 0.5 else 'black')
    fig.tight_layout(); save(fig, 'fig_type_confusion'); plt.close(fig)

# ---------------------------------------------------------------------------------------------------------- Figure: overview bars
panels = []
if form: panels.append(('(a) Formation: word accuracy', {m: F(m, 'Word accuracy') for m in MODELS if m in form}))
if joint:
    d = {m: C['split'][m].mean(1) for m in MODELS if m in joint}
    d.update({k: C['split'][k].mean(1) for k in ['BiLSTM (two-stage)'] if k in C['split']})
    order = [k for k in ['RNN', 'LSTM', 'BiLSTM', 'BiLSTM (two-stage)', 'IndicBART', 'mT5'] if k in d]
    panels.append(('(b) Splitting: word accuracy', {k: d[k] for k in order}))
    panels.append(('(c) Type identification: accuracy', {m: C['type'][m].mean(1) for m in MODELS if m in joint}))
fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.4), squeeze=False)
for pi, (ax, (title, d)) in enumerate(zip(axes[0], panels)):
    for i, (k, v) in enumerate(d.items()):
        v = np.asarray(v) * 100
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), capsize=3, color=COL[k], width=0.72)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, s=7, color='black', zorder=3, alpha=0.7)
        ax.text(i, v.mean() + v.std(ddof=1) + 1.5, f'{v.mean():.1f}', ha='center', fontsize=8)
    ax.set_xticks(range(len(d))); ax.set_xticklabels([k.replace(' (two-stage)', '\n(two-stage)') for k in d], fontsize=8)
    ax.set_ylim(0, 108); ttl(ax, title, pi); ax.set_ylabel('Test score (%)')
fig.tight_layout(); save(fig, 'fig_overview'); plt.close(fig)

# ---------------------------------------------------------------------------------------------------------- Figure: accuracy by sandhi type (heat-map)
blocks = [(t, n, bt[k]) for t, n, k in [('Formation', 'formation', 'formation'), ('Splitting', 'split', 'split'), ('Type identification', 'type', 'type')] if bt.get(k)]
if blocks:
    fig, axes = plt.subplots(1, len(blocks), figsize=(3.2 * len(blocks) + 1.6, 4.2), squeeze=False, gridspec_kw={'width_ratios': [len(b[2]) for b in blocks]})
    for pi, (ax, (title, _, d)) in enumerate(zip(axes[0], blocks)):
        mat = np.stack([d[k][0] for k in d], 1)
        im = ax.imshow(mat, cmap='YlGnBu', vmin=0, vmax=100, aspect='auto')
        ax.set_xticks(range(len(d))); ax.set_xticklabels([k.replace(' (two-stage)', '\n(two-stage)') for k in d], fontsize=7, rotation=30, ha='right')
        ax.set_yticks(range(len(classes))); ax.set_yticklabels([f'{TYPE_EN[t]} (n={n})' for t, n in zip(classes, n_cls)] if ax is axes[0][0] else [], fontsize=8)
        ttl(ax, title, pi); ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat[i, j]:.0f}', ha='center', va='center', fontsize=7, color='white' if mat[i, j] > 60 else 'black')
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label='Accuracy (%), mean of 5 seeds')
    save(fig, 'fig_bytype'); plt.close(fig)

# ---------------------------------------------------------------------------------------------------------- Figure: accuracy by word length
bins = [(0, 6, '≤6'), (7, 8, '7–8'), (9, 10, '9–10'), (11, 12, '11–12'), (13, 15, '13–15'), (16, 99, '≥16')]
NUM['length_bins'] = {lab_: int(((wlen >= lo) & (wlen <= hi)).sum()) for lo, hi, lab_ in bins}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
NUM['by_length'] = {}
for ax, task, title, keys in [(axes[0], 'formation', '(a) Formation', [m for m in MODELS if m in C['formation']]),
                              (axes[1], 'split', '(b) Splitting', [k for k in ['RNN', 'LSTM', 'BiLSTM', 'BiLSTM (two-stage)', 'IndicBART', 'mT5'] if k in C['split']])]:
    NUM['by_length'][task] = {}
    for k in keys:
        acc = C[task][k].mean(0)
        v = [100 * acc[(wlen >= lo) & (wlen <= hi)].mean() for lo, hi, _ in bins]
        NUM['by_length'][task][k] = [round(x, 1) for x in v]
        ax.plot(range(len(bins)), v, '-o', ms=3.5, lw=1.4, color=COL[k], label=k)
    ax.set_xticks(range(len(bins))); ax.set_xticklabels([b[2] for b in bins]); ax.set_ylim(0, 100)
    ax.set_xlabel('Sandhi-word length (Unicode characters)'); ax.set_ylabel('Word accuracy (%)'); ttl(ax, title, 0 if task == 'formation' else 1); ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout(); save(fig, 'fig_length'); plt.close(fig)

# ---------------------------------------------------------------------------------------------------------- Figure: error severity (edit distance)
def dist_hist(pairs):
    d = np.array([min(L.edit_distance(p, g), 4) for p, g in pairs])
    return np.array([(d == i).mean() for i in range(5)]) * 100


sev = {'formation': {}, 'split': {}}
for m in form:
    sev['formation'][m] = np.mean([dist_hist(zip(p['Pred word'], p['Gold word'])) for p in form[m][1]], 0)
for m in joint:
    sev['split'][m] = np.mean([dist_hist(zip(p['Pred prefix'] + '+' + p['Pred suffix'], p['Gold prefix'] + '+' + p['Gold suffix'])) for p in joint[m][1]], 0)
for m in win:
    sev['split'][m + ' (two-stage)'] = np.mean([dist_hist(zip(p['Pred split (SLP1)'], p['Gold split (SLP1)'])) for p in win[m][1]], 0)
NUM['edit_distance_shares'] = {t: {k: v.round(1).tolist() for k, v in d.items()} for t, d in sev.items()}
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2))
shade = ['#1b9e77', '#a6dba0', '#fdd49e', '#fc8d59', '#b30000']
for ax, task, title in [(axes[0], 'formation', '(a) Formation'), (axes[1], 'split', '(b) Splitting')]:
    keys = [k for k in ['RNN', 'LSTM', 'BiLSTM', 'RNN (two-stage)', 'LSTM (two-stage)', 'BiLSTM (two-stage)', 'IndicBART', 'mT5'] if k in sev[task]][::-1]
    for i, k in enumerate(keys):
        left = 0
        for j in range(5):
            ax.barh(i, sev[task][k][j], left=left, color=shade[j], label=(['0 (correct)', '1', '2', '3', '≥4'][j] if i == 0 else None))
            if sev[task][k][j] >= 6:
                ax.text(left + sev[task][k][j] / 2, i, f'{sev[task][k][j]:.0f}', ha='center', va='center', fontsize=7)
            left += sev[task][k][j]
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=8); ax.set_xlim(0, 100); ax.set_xlabel('Share of test words (%)'); ttl(ax, title, 0 if task == 'formation' else 1); ax.grid(False)
axes[0].legend(title='Edit distance between predicted and true value', frameon=False, fontsize=7, ncol=5, loc='upper center', bbox_to_anchor=(1.1, -0.2))
fig.tight_layout(); save(fig, 'fig_severity'); plt.close(fig)

# ---------------------------------------------------------------------------------------------------------- Figure: accuracy vs parameters
fig, ax = plt.subplots(figsize=(5.6, 3.6))
pts = []
for m in form:
    pts.append((form[m][0][0]['parameters'], F(m, 'Word accuracy').mean() * 100, m, 'o', 'Formation'))
for m in joint:
    pts.append((joint[m][0][0]['parameters'], C['split'][m].mean() * 100, m, 's', 'Splitting (end-to-end)'))
for m in win:
    pts.append((win[m][0][0]['parameters'], C['split'][m + ' (two-stage)'].mean() * 100, m, '^', 'Splitting (two-stage)'))
seen = set()
for x, yv, m, mk, lab_ in pts:
    ax.scatter(x, yv, marker=mk, s=38, color=COL[m], edgecolor='black', linewidth=0.4, zorder=3, label=None)
    off = {('IndicBART', 's'): (-44, -3), ('mT5', 's'): (6, -9)}.get((m, mk), (5, 3))
    ax.annotate(m, (x, yv), textcoords='offset points', xytext=off, fontsize=7)
for mk, lab_ in [('o', 'Formation'), ('s', 'Splitting (end-to-end)'), ('^', 'Splitting (two-stage)')]:
    ax.scatter([], [], marker=mk, color='gray', label=lab_)
ax.set_xscale('log'); ax.set_xlabel('Trainable parameters (log scale)'); ax.set_ylabel('Word accuracy (%)'); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=7, loc='lower right')
fig.tight_layout(); save(fig, 'fig_params'); plt.close(fig)

# ---------------------------------------------------------------------------------------------------------- Table: size and effort
lines = []
tmin = lambda scs: min(s['training_time_s'] for s in scs) / 60
for m in MODELS:
    cells = [m]
    for d in (form, joint):
        if m in d:
            scs = d[m][0]
            cells += [params(scs[0]['parameters']), f"{np.mean([s['epochs_run'] for s in scs]):.0f}", f"{np.mean([s['best_epoch'] for s in scs]):.0f}"]
        else:
            cells += ['--', '--', '--']
    if m in win:
        scs = win[m][0]; cells += [params(scs[0]['parameters']), f"{scs[0]['epochs_run']} + {scs[0]['epochs_run']}"]
    else:
        cells += ['--', '--']
    lines.append(' & '.join(cells) + ' \\\\' + ('\n\\midrule' if m == 'BiLSTM' else ''))
write('tab_effort.tex', '\n'.join(lines))
NUM['effort'] = {name: {m: {'parameters': d[m][0][0]['parameters'], 'mean_epochs': float(np.mean([s['epochs_run'] for s in d[m][0]])), 'mean_best_epoch': float(np.mean([s['best_epoch'] for s in d[m][0]])),
                            'min_time_min': float(tmin(d[m][0]))} for m in d} for name, d in [('formation', form), ('joint', joint), ('window', win)]}

# ---------------------------------------------------------------------------------------------------------- complementarity and examples
if 'IndicBART' in C['split'] and 'mT5' in C['split']:
    a, b = C['split']['IndicBART'], C['split']['mT5']
    comp = {'both_right': float(100 * (a & b).mean()), 'only_IndicBART': float(100 * (a & ~b).mean()), 'only_mT5': float(100 * (~a & b).mean()), 'neither': float(100 * (~a & ~b).mean()),
            'oracle_either': float(100 * (a | b).mean())}
    if 'BiLSTM (two-stage)' in C['split']:
        c = C['split']['BiLSTM (two-stage)']
        comp.update({'oracle_any_of_three': float(100 * (a | b | c).mean()), 'all_three_wrong': float(100 * (~a & ~b & ~c).mean()),
                     'only_two_stage_BiLSTM': float(100 * (c & ~a & ~b).mean())})
    NUM['split_complementarity_pct_seed_matched'] = comp
if 'IndicBART' in C['formation'] and 'mT5' in C['formation']:
    a, b = C['formation']['IndicBART'], C['formation']['mT5']
    NUM['formation_complementarity_pct'] = {'both_right': float(100 * (a & b).mean()), 'only_IndicBART': float(100 * (a & ~b).mean()), 'only_mT5': float(100 * (~a & b).mean()), 'neither': float(100 * (~a & ~b).mean())}


def examples(task):
    """Deterministic selection from the seed-42 runs: for each model outcome pattern, the first test word of each sandhi type."""
    rows = []
    if task == 'split' and all(k in joint for k in ('IndicBART', 'mT5')):
        pi, pm = joint['IndicBART'][1][0], joint['mT5'][1][0]
        ci, cm_ = C['split']['IndicBART'][0], C['split']['mT5'][0]
        for want_i, want_m, n in [(True, True, 3), (True, False, 3), (False, True, 3), (False, False, 3)]:
            idx = np.flatnonzero((ci == want_i) & (cm_ == want_m)); used = set()
            for i in idx:
                if gold_type[i] in used: continue
                used.add(gold_type[i])
                rows.append((TYPE_EN[gold_type[i]], test_df['word'][i], test_df['prefix'][i] + ' + ' + test_df['suffix'][i],
                             pi['Pred prefix'][i] + ' + ' + pi['Pred suffix'][i], want_i, pm['Pred prefix'][i] + ' + ' + pm['Pred suffix'][i], want_m))
                if len(used) == n: break
    if task == 'formation' and all(k in form for k in ('IndicBART', 'mT5')):
        pi, pm = form['IndicBART'][1][0], form['mT5'][1][0]
        ci, cm_ = C['formation']['IndicBART'][0], C['formation']['mT5'][0]
        for want_i, want_m, n in [(True, True, 2), (True, False, 2), (False, True, 2), (False, False, 3)]:
            idx = np.flatnonzero((ci == want_i) & (cm_ == want_m)); used = set()
            for i in idx:
                if gold_type[i] in used: continue
                used.add(gold_type[i])
                rows.append((TYPE_EN[gold_type[i]], test_df['prefix'][i] + ' + ' + test_df['suffix'][i], test_df['word'][i], pi['Pred word'][i], want_i, pm['Pred word'][i], want_m))
                if len(used) == n: break
    mark = lambda ok: '\\cmark' if ok else '\\xmark'
    return '\n'.join(f"{t} & \\kn{{{a}}} & \\kn{{{g}}} & \\kn{{{p1}}} {mark(o1)} & \\kn{{{p2}}} {mark(o2)} \\\\" for t, a, g, p1, o1, p2, o2 in rows)


write('tab_examples_split.tex', examples('split'))
write('tab_examples_formation.tex', examples('formation'))

with open(os.path.join(RES, 'paper_numbers.json'), 'w', encoding='utf-8') as fp:
    json.dump(NUM, fp, ensure_ascii=False, indent=1)
print('tables ->', os.path.normpath(TAB)); print('figures ->', os.path.normpath(FIG)); print('numbers ->', os.path.join(RES, 'paper_numbers.json'))
