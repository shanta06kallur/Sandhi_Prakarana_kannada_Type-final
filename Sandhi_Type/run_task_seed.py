"""Train + evaluate ONE model with ONE seed on Sandhi formation or on two-stage (window) Sandhi splitting.

    python run_task_seed.py --task formation   --model mT5    --seed 1
    python run_task_seed.py --task windowsplit --model BiLSTM --seed 3

formation    prefix+suffix -> complex word   models: RNN | LSTM | BiLSTM | IndicBART | mT5
windowsplit  complex word -> prefix+suffix   models: RNN | LSTM | BiLSTM   (Stage 1 window locator + Stage 2 window splitter, SLP1)

Same corpus parser, same hash-based train / test split and therefore the same held-out words as run_seed.py
(split + type). The seed changes only initialisation, dropout and mini-batch order.
Output: results/seeds/<task>_<model>_seed<k>_predictions.csv and ..._scores.json
"""
import os, sys, json, time, random, argparse, warnings
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA_FILE = os.path.join(HERE, '..', 'Data', 'sandhiset.txt')
OUT_DIR = os.path.join(HERE, 'results', 'seeds')

KERAS_FORM = dict(batch_size=128, max_epochs=300, patience=40, latent=128)          # as the split + type recurrent models
KERAS_WIN = dict(batch_size=256, epochs=250, latent=64)                             # as Sandhi_Vicceda/*.ipynb
TORCH = {'IndicBART': dict(checkpoint='ai4bharat/IndicBART', batch_size=128, epochs=30, lr=3e-4),
         'mT5':       dict(checkpoint='google/mt5-small',    batch_size=32,  epochs=30, lr=1e-3)}


def seq_scores(L, preds, refs):
    """Word accuracy, position-aligned character scores and edit similarity (same definitions as split_metrics)."""
    from sklearn.metrics import precision_recall_fscore_support
    exact = np.array([p == r for p, r in zip(preds, refs)])
    pad, yt, yp = '∅', [], []
    for p, r in zip(preds, refs):
        n = max(len(p), len(r))
        yt += list(r.ljust(n, pad)); yp += list(p.ljust(n, pad))
    yt, yp = np.array(yt), np.array(yp)
    keep = ~((yt == pad) & (yp == pad)); yt, yp = yt[keep], yp[keep]
    labels = sorted(set(yt) | set(yp))
    pw, rw, fw, _ = precision_recall_fscore_support(yt, yp, labels=labels, average='weighted', zero_division=0)
    _, _, fm, _ = precision_recall_fscore_support(yt, yp, labels=labels, average='macro', zero_division=0)
    return {'Samples': len(refs), 'Word accuracy': float(exact.mean()), 'Char accuracy': float(np.mean(yt == yp)),
            'Precision (w)': float(pw), 'Recall (w)': float(rw), 'F1 (w)': float(fw), 'F1 (macro)': float(fm),
            'Edit similarity': float(np.mean([1 - L.edit_distance(p, r) / max(len(p), len(r), 1) for p, r in zip(preds, refs)]))}, exact


def run_formation(model_name, seed):
    import sandhi_type_common as L
    import sandhi_tasks_lib as T
    df = L.load_dataset(DATA_FILE)
    train_all, test_df = L.split_dataset(df, seed=1)
    src = lambda d: (d['prefix'] + '+' + d['suffix']).tolist()
    tgt = lambda d: d['word'].tolist()
    if model_name in ('RNN', 'LSTM', 'BiLSTM'):
        import tensorflow as tf, keras
        keras.utils.set_random_seed(seed)
        for g in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(g, True)
        vec = T.CharVectorizer(src(df), tgt(df))
        enc_tr, enc_te = vec.encode(src(train_all)), vec.encode(src(test_df))
        din_tr, dout_tr = vec.targets(tgt(train_all))
        model, enc_m, dec_m = T.build_s2s(model_name, vec.V, vec.PAD, latent=KERAS_FORM['latent'])
        stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=KERAS_FORM['patience'], restore_best_weights=True)
        t0 = time.time()
        h = model.fit([enc_tr, din_tr], dout_tr, batch_size=KERAS_FORM['batch_size'], epochs=KERAS_FORM['max_epochs'],
                      validation_split=0.2, shuffle=True, verbose=0, callbacks=[stop]).history
        train_time = time.time() - t0
        preds = T.greedy_decode(enc_m, dec_m, enc_te, vec.tok, vec.max_dec)
        n_params, epochs_run, best_epoch = model.count_params(), len(h['loss']), int(np.argmin(h['val_loss'])) + 1
    else:
        import torch
        cfg = TORCH[model_name]
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        if model_name == 'IndicBART':
            os.environ['TRANSFORMERS_OFFLINE'] = os.environ['HF_HUB_OFFLINE'] = '1'
        n_val = int(0.2 * len(train_all))
        val_df, train_df = train_all.iloc[:n_val], train_all.iloc[n_val:]
        lm = T.Seq2SeqLM(model_name, cfg['checkpoint'], ''.join(df['word'] + df['prefix'] + df['suffix']) + '+',
                         torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        h, train_time = lm.fine_tune((src(train_df), tgt(train_df)), (src(val_df), tgt(val_df)), (src(test_df), tgt(test_df)),
                                     cfg['epochs'], cfg['batch_size'], cfg['lr'])
        preds = lm.generate(src(test_df), int(df['word'].str.len().max()) + 8)
        n_params, epochs_run, best_epoch = lm.n_params(), len(h['loss']), int(np.argmin(h['val_loss'])) + 1
    scores, exact = seq_scores(L, preds, tgt(test_df))
    out = pd.DataFrame({'Prefix': test_df['prefix'], 'Suffix': test_df['suffix'], 'Gold type': test_df['sandhi_type'],
                        'Gold word': test_df['word'], 'Pred word': preds, 'Correct': exact})
    return out, scores, dict(parameters=int(n_params), epochs_run=epochs_run, best_epoch=best_epoch, training_time_s=round(train_time, 1))


def run_windowsplit(kind, seed):
    import tensorflow as tf, keras
    from sklearn.metrics import roc_auc_score
    import sandhi_type_common as L
    import sandhi_tasks_lib as T
    keras.utils.set_random_seed(seed)
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    df = L.load_dataset(DATA_FILE)
    train_all, test_df = L.split_dataset(df, seed=1)
    rec_tr = [T.window_record(w, p, s) for w, p, s in zip(train_all['word'], train_all['prefix'], train_all['suffix'])]
    rec_te = [T.window_record(w, p, s) for w, p, s in zip(test_df['word'], test_df['prefix'], test_df['suffix'])]
    dtrain = [r for r in rec_tr if r['ok']]                      # pairs outside the window scheme cannot be used for training
    n_win, lat, bs, ep = T.INWORDLEN, KERAS_WIN['latent'], KERAS_WIN['batch_size'], KERAS_WIN['epochs']

    # ---- Stage 1: window locator on the full SLP1 word ----
    chars1 = ['*', '<unk>'] + sorted({c for r in dtrain for c in r['full']})
    c2i = {c: i for i, c in enumerate(chars1)}
    maxlen = max(len(r['full']) for r in rec_tr + rec_te)

    def enc1(recs, with_y=True):
        X = np.zeros((len(recs), maxlen), dtype='int32'); Y = np.zeros((len(recs), maxlen, 1), dtype='float32')
        for i, r in enumerate(recs):
            X[i, :len(r['full'])] = [c2i.get(c, 1) for c in r['full']]
            if with_y and r['ok']:
                Y[i, r['start']:r['end'], 0] = 1.0
        return X, Y
    X1_tr, Y1_tr = enc1(dtrain)
    X1_te, Y1_te = enc1(rec_te)
    tagger = T.build_window_tagger(kind, len(chars1), maxlen, lat)
    t0 = time.time()
    h1 = tagger.fit(X1_tr, Y1_tr, batch_size=bs, epochs=ep, validation_split=0.1, verbose=0).history
    probs = tagger.predict(X1_te, batch_size=512, verbose=0)[:, :, 0]
    len_te = np.array([len(r['full']) for r in rec_te])
    pred_start = np.array([T.best_window(probs[i], len_te[i]) for i in range(len(rec_te))])
    pred_end = np.minimum(pred_start + n_win, len_te)

    # ---- Stage 2: window -> "x+y" ----
    win_src = [r['window'] for r in dtrain]
    win_tgt = [r['w1'] + '+' + r['w2'] for r in dtrain]
    vec = T.CharVectorizer(win_src, win_tgt)
    vec.max_enc = max(vec.max_enc, n_win)

    def enc2(windows):
        x = np.zeros((len(windows), vec.max_enc, vec.V), dtype='float32'); x[:, :, vec.PAD] = 1.0
        for i, w in enumerate(windows):
            for t, ch in enumerate(w[:vec.max_enc]):
                if ch in vec.tok:
                    x[i, t, :] = 0.0; x[i, t, vec.tok[ch]] = 1.0
        return x
    din, dout = vec.targets(win_tgt)
    splitter, enc_m, dec_m = T.build_s2s(kind, vec.V, vec.PAD, latent=lat, dropout=0.5)
    h2 = splitter.fit([enc2(win_src), din], dout, batch_size=bs, epochs=ep, validation_split=0.1, verbose=0).history
    train_time = time.time() - t0

    # ---- end to end on ALL test words (predicted window), scored on the SLP1 strings ----
    full = [r['full'] for r in rec_te]
    split_pred = T.greedy_decode(enc_m, dec_m, enc2([w[s:e] for w, s, e in zip(full, pred_start, pred_end)]), vec.tok, vec.max_dec)
    pred = [w[:s] + r + w[e:] for w, s, e, r in zip(full, pred_start, pred_end, split_pred)]
    gold = [r['full1'] + '+' + r['full2'] for r in rec_te]
    scores, exact = seq_scores(L, pred, gold)
    pp, ps = zip(*[L.parse_split(s) for s in pred])
    ok = np.array([r['ok'] for r in rec_te])
    true_start = np.array([r['start'] if r['ok'] else -1 for r in rec_te])
    # oracle: Stage 2 given the gold window (only defined for test words that fit the window scheme)
    gold_split = T.greedy_decode(enc_m, dec_m, enc2([r['window'] for r in rec_te if r['ok']]), vec.tok, vec.max_dec)
    oracle = [r['full'][:r['start']] + g + r['full'][r['end']:] for r, g in zip([r for r in rec_te if r['ok']], gold_split)]
    oracle_hit = np.zeros(len(rec_te), dtype=bool)
    oracle_hit[ok] = [o == g for o, g in zip(oracle, np.array(gold)[ok])]
    valid = np.arange(maxlen)[None, :] < len_te[:, None]
    scores.update({'Prefix accuracy': float(np.mean([a == r['full1'] for a, r in zip(pp, rec_te)])),
                   'Suffix accuracy': float(np.mean([a == r['full2'] for a, r in zip(ps, rec_te)])),
                   'Stage 1 window accuracy (all test words)': float(np.mean((pred_start == true_start) & ok)),
                   'Stage 1 window accuracy (windowable words)': float(np.mean(pred_start[ok] == true_start[ok])),
                   'Stage 1 ROC-AUC': float(roc_auc_score(Y1_te[:, :, 0][valid & ok[:, None]], probs[valid & ok[:, None]])),
                   'Oracle word accuracy, gold window (all test words)': float(oracle_hit.mean()),
                   'Windowable test words': int(ok.sum()), 'Windowable training pairs': len(dtrain), 'Training pairs': len(rec_tr)})
    out = pd.DataFrame({'Complex word': test_df['word'], 'Gold prefix': test_df['prefix'], 'Gold suffix': test_df['suffix'], 'Gold type': test_df['sandhi_type'],
                        'SLP1 word': full, 'Gold split (SLP1)': gold, 'Pred split (SLP1)': pred, 'Windowable': ok,
                        'Window correct': (pred_start == true_start) & ok, 'Split correct': exact})
    meta = dict(parameters=int(tagger.count_params() + splitter.count_params()), stage1_parameters=int(tagger.count_params()),
                stage2_parameters=int(splitter.count_params()), epochs_run=ep, best_epoch=int(np.argmin(h2['val_loss'])) + 1,
                stage1_best_epoch=int(np.argmin(h1['val_loss'])) + 1, training_time_s=round(train_time, 1))
    return out, scores, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=['formation', 'windowsplit'])
    ap.add_argument('--model', required=True, choices=['RNN', 'LSTM', 'BiLSTM', 'IndicBART', 'mT5'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if a.task == 'windowsplit' and a.model in ('IndicBART', 'mT5'):
        sys.exit('windowsplit is the recurrent two-stage pipeline; the transformers split end to end (run_seed.py)')
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, f'{a.task}_{a.model.lower()}_seed{a.seed}')
    if os.path.exists(stem + '_scores.json') and not a.force:
        print(f'{a.task} {a.model} seed {a.seed}: already done'); return
    preds, scores, meta = (run_formation if a.task == 'formation' else run_windowsplit)(a.model, a.seed)
    preds.to_csv(stem + '_predictions.csv', index=False, encoding='utf-8-sig')
    with open(stem + '_scores.json', 'w', encoding='utf-8') as fp:
        json.dump({'task': a.task, 'model': a.model, 'seed': a.seed, **meta, 'scores': scores}, fp, ensure_ascii=False, indent=1)
    print(f"{a.task} {a.model} seed {a.seed}: word accuracy {scores['Word accuracy']:.4f} | {meta['epochs_run']} epochs, {meta['training_time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
