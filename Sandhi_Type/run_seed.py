"""Train + evaluate ONE model with ONE random seed and store its test predictions and scores.

    python run_seed.py --model BiLSTM --seed 1
    python run_seed.py --model mT5 --seed 3

Models: RNN | LSTM | BiLSTM (Keras, as in the Sandhi_split_type_* notebooks), IndicBART, mT5 (torch, as in their notebooks).
Hyper-parameters are exactly those of the single-run notebooks. The train / validation / test split is fixed
(hash of the word) - the seed changes only the weight initialisation, dropout and mini-batch order.

Output (results/seeds/):  <model>_seed<k>_predictions.csv   per-test-word predictions and correctness flags
                          <model>_seed<k>_scores.json       split / type / joint scores, epochs, training time
Used by Multi_seed_significance.ipynb; each run lives in its own process so TensorFlow and PyTorch never share the GPU.
"""
import os, sys, json, time, random, argparse, warnings
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
warnings.filterwarnings('ignore')
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, '..', 'Data', 'sandhiset.txt')
OUT_DIR = os.path.join(HERE, 'results', 'seeds')

KERAS = dict(batch_size=128, max_epochs=300, patience=40, latent=128)
TORCH = {'IndicBART': dict(checkpoint='ai4bharat/IndicBART', batch_size=128, epochs=30, lr=3e-4),
         'mT5':       dict(checkpoint='google/mt5-small',    batch_size=32,  epochs=30, lr=1e-3)}
MODELS = ['RNN', 'LSTM', 'BiLSTM', 'IndicBART', 'mT5']


def run_keras(kind, seed):
    import tensorflow as tf, keras
    import sandhi_type_lib as L
    keras.utils.set_random_seed(seed)
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    df = L.load_dataset(DATA_FILE)
    train_df, test_df = L.split_dataset(df, seed=1)
    vec = L.Vectorizer(df)
    enc_tr, enc_te = vec.encode(train_df['word']), vec.encode(test_df['word'])
    din_tr, dout_tr, ytype_tr = vec.targets(train_df)
    din_te, dout_te, ytype_te = vec.targets(test_df)
    model, encoder_model, decoder_model = L.build_models(kind, vec, latent=KERAS['latent'])
    logger = L.EpochLogger(test_data=([enc_te, din_te], [dout_te, ytype_te]), every=50)
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=KERAS['patience'], restore_best_weights=True)
    model.fit([enc_tr, din_tr], [dout_tr, ytype_tr], batch_size=KERAS['batch_size'], epochs=KERAS['max_epochs'],
              validation_split=0.2, shuffle=True, verbose=0, callbacks=[logger, stop])
    pred_strings, type_probs = L.predict(encoder_model, decoder_model, vec, test_df['word'].tolist())
    return L, test_df, vec, pred_strings, type_probs, logger.history, time.time() - logger.t0, model.count_params()


def run_torch(kind, seed):
    import torch
    import sandhi_type_common as L
    cfg = TORCH[kind]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = L.load_dataset(DATA_FILE)
    train_all, test_df = L.split_dataset(df, seed=1)
    classes = list(df['sandhi_type'].value_counts().index)
    vec = SimpleNamespace(classes=classes, cls={c: i for i, c in enumerate(classes)})
    n_val = int(0.2 * len(train_all))
    val_df, train_df = train_all.iloc[:n_val].reset_index(drop=True), train_all.iloc[n_val:].reset_index(drop=True)
    pack = lambda d: (d['word'].tolist(), (d['prefix'] + '+' + d['suffix']).tolist(), [vec.cls[c] for c in d['sandhi_type']])
    tr, va, te = pack(train_df), pack(val_df), pack(test_df)
    max_len = int((df['prefix'].str.len() + df['suffix'].str.len()).max()) + 8
    if kind == 'IndicBART':
        os.environ['TRANSFORMERS_OFFLINE'] = os.environ['HF_HUB_OFFLINE'] = '1'
        from transformers import AlbertTokenizer, MBartForConditionalGeneration
        import indicbart_split_type_lib as B
        tokenizer = AlbertTokenizer.from_pretrained(cfg['checkpoint'], do_lower_case=False, use_fast=False, keep_accents=True)
        bart = MBartForConditionalGeneration.from_pretrained(cfg['checkpoint'])
        B.build_vocab(tokenizer, bart, [''.join(df['word'] + df['prefix'] + df['suffix']) + '+'])
        model = B.SplitTypeBart(bart, len(classes)).to(device)
    else:
        from transformers import AutoTokenizer, MT5ForConditionalGeneration
        import mt5_split_type_lib as B
        tokenizer = AutoTokenizer.from_pretrained(cfg['checkpoint'])
        model = B.SplitTypeT5(MT5ForConditionalGeneration.from_pretrained(cfg['checkpoint']), len(classes)).to(device)
    hist, train_time = B.fine_tune(model, tokenizer, tr, va, te, device, cfg['epochs'], cfg['batch_size'], cfg['lr'], 10)
    pred_strings = B.generate(model, tokenizer, te[0], device, max_len)
    type_probs = B.predict_type(model, tokenizer, te[0], device)
    return L, test_df, vec, pred_strings, type_probs, hist, train_time, sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.join(OUT_DIR, f'{a.model.lower()}_seed{a.seed}')
    if os.path.exists(stem + '_scores.json') and not a.force:
        print(f'{a.model} seed {a.seed}: already done'); return
    sys.path.insert(0, HERE)
    L, test_df, vec, pred_strings, type_probs, hist, train_time, n_params = (run_keras if a.model in ('RNN', 'LSTM', 'BiLSTM') else run_torch)(a.model, a.seed)

    split_scores, _, _, exact = L.split_metrics(pred_strings, test_df)
    type_scores, _, _ = L.type_metrics(type_probs, test_df, vec)
    pp, ps = zip(*[L.parse_split(s) for s in pred_strings])
    pred_type = [vec.classes[i] for i in type_probs.argmax(-1)]
    preds = pd.DataFrame({'Complex word': test_df['word'], 'Gold prefix': test_df['prefix'], 'Gold suffix': test_df['suffix'], 'Gold type': test_df['sandhi_type'],
                          'Pred prefix': pp, 'Pred suffix': ps, 'Pred type': pred_type,
                          'Split correct': exact, 'Type correct': (test_df['sandhi_type'].values == np.array(pred_type))})
    preds['Both correct'] = preds['Split correct'] & preds['Type correct']
    preds.to_csv(stem + '_predictions.csv', index=False, encoding='utf-8-sig')
    out = {'model': a.model, 'seed': a.seed, 'parameters': int(n_params), 'epochs_run': len(hist['loss']), 'best_epoch': int(np.argmin(hist['val_loss'])) + 1,
           'training_time_s': round(train_time, 1), 'joint_accuracy': float(preds['Both correct'].mean()),
           'split': {k: float(v) for k, v in split_scores.items()}, 'type': {k: float(v) for k, v in type_scores.items()}}
    with open(stem + '_scores.json', 'w', encoding='utf-8') as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(f"{a.model} seed {a.seed}: split {split_scores['Split accuracy (prefix+suffix)']:.4f} | type {type_scores['Accuracy']:.4f} | joint {out['joint_accuracy']:.4f} | "
          f"{out['epochs_run']} epochs, {train_time:.0f}s", flush=True)


if __name__ == '__main__':
    main()
