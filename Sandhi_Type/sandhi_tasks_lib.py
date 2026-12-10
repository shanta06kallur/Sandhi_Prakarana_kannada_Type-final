"""Sandhi formation and two-stage (window) Sandhi splitting on the SAME data and test words as the split + type code.

Both tasks read the corpus through sandhi_type_common.load_dataset, which parses
    Complex_Word => Prefix + Suffix -> Sandhi_Name
with a regular expression, so the sandhi name never ends up inside a word, and both use
sandhi_type_common.split_dataset (hash of the complex word), so every task and every model is scored on the
identical held-out words.

  formation     prefix+suffix  ->  complex word      RNN | LSTM | BiLSTM (Keras, Kannada characters), IndicBART, mT5
  window split  complex word   ->  prefix+suffix     two-stage recurrent pipeline in SLP1 (Stage 1 locates a 5-symbol
                                                     window around the boundary, Stage 2 splits it, the result is stitched back)
"""
import time
import numpy as np

START, STOP, PADCH = '&', '$', '*'
INWORDLEN = 5


# ====================================================================== formation: Keras
class CharVectorizer:
    """One-hot characters for a plain seq2seq task (source string -> target string)."""
    def __init__(self, sources, targets):
        self.chars = sorted(set(''.join(sources)) | set(''.join(targets)) | {START, STOP, PADCH})
        self.tok = {c: i for i, c in enumerate(self.chars)}
        self.V, self.PAD = len(self.chars), self.tok[PADCH]
        self.max_enc, self.max_dec = max(map(len, sources)), max(map(len, targets)) + 2

    def encode(self, sources):
        x = np.zeros((len(sources), self.max_enc, self.V), dtype='float32'); x[:, :, self.PAD] = 1.0
        for i, s in enumerate(sources):
            for t, ch in enumerate(s[:self.max_enc]):
                x[i, t, :] = 0.0; x[i, t, self.tok[ch]] = 1.0
        return x

    def targets(self, targets):
        n = len(targets)
        dec_in = np.zeros((n, self.max_dec, self.V), dtype='float32'); dec_in[:, :, self.PAD] = 1.0
        dec_out = np.zeros_like(dec_in); dec_out[:, :, self.PAD] = 1.0
        for i, s in enumerate(targets):
            for t, ch in enumerate(START + s + STOP):
                dec_in[i, t, :] = 0.0; dec_in[i, t, self.tok[ch]] = 1.0
                if t > 0:
                    dec_out[i, t - 1, :] = 0.0; dec_out[i, t - 1, self.tok[ch]] = 1.0
        return dec_in, dec_out


def build_s2s(kind, V, pad_idx, latent=128, dropout=0.0):
    """Encoder-decoder without attention. kind: 'RNN' | 'LSTM' | 'BiLSTM'. Returns (train_model, encoder_model, decoder_model)."""
    import keras
    from keras import ops
    from keras.models import Model
    from keras.layers import Input, SimpleRNN, LSTM, Dense, Bidirectional, Concatenate

    def masked_acc(y_true, y_pred):
        keep = 1.0 - y_true[..., pad_idx]
        hit = ops.cast(ops.equal(ops.argmax(y_true, -1), ops.argmax(y_pred, -1)), 'float32')
        return ops.sum(hit * keep) / ops.maximum(ops.sum(keep), 1.0)
    masked_acc.__name__ = 'acc'

    enc_in = Input(shape=(None, V))
    if kind == 'RNN':
        _, h = SimpleRNN(latent, return_state=True, dropout=dropout)(enc_in)
        states, dec_dim, dec_layer = [h], latent, SimpleRNN(latent, return_sequences=True, return_state=True, dropout=dropout)
    elif kind == 'LSTM':
        _, h, c = LSTM(latent, return_state=True, dropout=dropout)(enc_in)
        states, dec_dim, dec_layer = [h, c], latent, LSTM(latent, return_sequences=True, return_state=True, dropout=dropout)
    else:
        _, fh, fc, bh, bc = Bidirectional(LSTM(latent, return_state=True, dropout=dropout))(enc_in)
        states = [Concatenate()([fh, bh]), Concatenate()([fc, bc])]
        dec_dim, dec_layer = 2 * latent, LSTM(2 * latent, return_sequences=True, return_state=True, dropout=dropout)
    dec_in = Input(shape=(None, V))
    dec_seq, *_ = dec_layer(dec_in, initial_state=states)
    dense = Dense(V, activation='softmax')
    model = Model([enc_in, dec_in], dense(dec_seq))
    model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=[masked_acc])
    encoder_model = Model(enc_in, states)
    st_in = [Input(shape=(dec_dim,)) for _ in states]
    step_seq, *step_states = dec_layer(dec_in, initial_state=st_in)
    decoder_model = Model([dec_in] + st_in, [dense(step_seq)] + step_states)
    return model, encoder_model, decoder_model


def greedy_decode(encoder_model, decoder_model, enc_input, tok, max_len, batch=512):
    n, V = len(enc_input), len(tok)
    rev = {i: c for c, i in tok.items()}
    states = encoder_model.predict(enc_input, batch_size=batch, verbose=0)
    states = list(states) if isinstance(states, (list, tuple)) else [states]
    target = np.zeros((n, 1, V), dtype='float32'); target[:, 0, tok[START]] = 1.0
    idx_all = np.zeros((n, max_len), dtype=int)
    for t in range(max_len):
        o = decoder_model.predict([target] + states, batch_size=batch, verbose=0)
        probs, states = o[0], list(o[1:])
        idx = probs[:, -1, :].argmax(-1)
        idx_all[:, t] = idx
        target = np.zeros((n, 1, V), dtype='float32'); target[np.arange(n), 0, idx] = 1.0
    out = []
    for row in idx_all:
        s = ''
        for i in row:
            if rev[i] == STOP:
                break
            s += rev[i]
        out.append(s.replace(PADCH, '').replace(START, ''))
    return out


# ====================================================================== formation: IndicBART / mT5 (no type head)
class Seq2SeqLM:
    """Thin wrapper giving IndicBART (character tokens, <2kn> tag) and mT5 (SentencePiece) the same train / generate interface."""
    def __init__(self, kind, checkpoint, all_text, device):
        import torch
        self.kind, self.device, self.torch = kind, device, torch
        if kind == 'IndicBART':
            from transformers import AlbertTokenizer, MBartForConditionalGeneration
            self.tok = AlbertTokenizer.from_pretrained(checkpoint, do_lower_case=False, use_fast=False, keep_accents=True)
            self.model = MBartForConditionalGeneration.from_pretrained(checkpoint)
            vocab = self.tok.get_vocab()
            self.tok.add_tokens(sorted({c for c in all_text if c not in vocab}))
            self.model.resize_token_embeddings(len(self.tok))
            self.lang = self.tok.convert_tokens_to_ids('<2kn>')
        else:
            from transformers import AutoTokenizer, MT5ForConditionalGeneration
            self.tok = AutoTokenizer.from_pretrained(checkpoint)
            self.model = MT5ForConditionalGeneration.from_pretrained(checkpoint)
        self.model.to(device)

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def _pad(self, seqs, value):
        m = max(map(len, seqs))
        return self.torch.tensor([x + [value] * (m - len(x)) for x in seqs], device=self.device)

    def batches(self, src, tgt, batch_size, shuffle):
        tok, torch = self.tok, self.torch
        order = np.random.permutation(len(src)) if shuffle else np.arange(len(src))
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            if self.kind == 'IndicBART':
                ids = self._pad([tok.convert_tokens_to_ids(list(src[i])) + [tok.eos_token_id, self.lang] for i in idx], tok.pad_token_id)
                b = {'input_ids': ids, 'attention_mask': (ids != tok.pad_token_id).long()}
                if tgt is not None:
                    t = self._pad([[self.lang] + tok.convert_tokens_to_ids(list(tgt[i])) + [tok.eos_token_id] for i in idx], tok.pad_token_id)
                    b['decoder_input_ids'] = t[:, :-1]
                    b['labels'] = t[:, 1:].masked_fill(t[:, 1:] == tok.pad_token_id, -100)
            else:
                enc = tok([src[i] for i in idx], padding=True, return_tensors='pt')
                b = {'input_ids': enc['input_ids'].to(self.device), 'attention_mask': enc['attention_mask'].to(self.device)}
                if tgt is not None:
                    lab = tok([tgt[i] for i in idx], padding=True, return_tensors='pt')['input_ids']
                    b['labels'] = lab.masked_fill(lab == tok.pad_token_id, -100).to(self.device)
            yield b

    def step(self, b):
        import torch.nn.functional as F
        if self.kind == 'IndicBART':
            logits = self.model(input_ids=b['input_ids'], attention_mask=b['attention_mask'], decoder_input_ids=b['decoder_input_ids']).logits
        else:
            logits = self.model(input_ids=b['input_ids'], attention_mask=b['attention_mask'], labels=b['labels']).logits
        keep = b['labels'] != -100
        return F.cross_entropy(logits[keep], b['labels'][keep]), (logits.argmax(-1)[keep] == b['labels'][keep]).sum().item(), keep.sum().item()

    def evaluate(self, src, tgt, batch_size=128):
        self.model.eval()
        sl = hit = n = 0
        with self.torch.no_grad():
            for b in self.batches(src, tgt, batch_size, False):
                loss, h, k = self.step(b)
                sl += loss.item() * k; hit += h; n += k
        return {'loss': sl / n, 'acc': hit / n}

    def generate(self, src, max_len, batch_size=128, num_beams=4):
        self.model.eval()
        tok, out = self.tok, []
        with self.torch.no_grad():
            for b in self.batches(src, None, batch_size, False):
                if self.kind == 'IndicBART':
                    g = self.model.generate(input_ids=b['input_ids'], attention_mask=b['attention_mask'], num_beams=num_beams, max_length=max_len,
                                            decoder_start_token_id=self.lang, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                            bos_token_id=tok.bos_token_id, early_stopping=True)
                    specials = {tok.pad_token_id, tok.eos_token_id, tok.bos_token_id, self.lang}
                    out += [''.join(tok.convert_ids_to_tokens([i for i in o.tolist() if i not in specials])).replace('▁', '').strip() for o in g]
                else:
                    g = self.model.generate(input_ids=b['input_ids'], attention_mask=b['attention_mask'], num_beams=num_beams, max_length=max_len, early_stopping=True)
                    out += [s.replace(' ', '').strip() for s in tok.batch_decode(g, skip_special_tokens=True)]
        return out

    def fine_tune(self, tr, va, te, epochs, batch_size, lr, every=10):
        """tr / va / te = (sources, targets). AdamW, linear warm-up / decay, best-validation-loss weights restored."""
        torch = self.torch
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * int(np.ceil(len(tr[0]) / batch_size))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps))
        hist, best, best_state, t0 = {}, float('inf'), None, time.time()
        for ep in range(1, epochs + 1):
            self.model.train()
            sl = hit = n = 0
            for b in self.batches(*tr, batch_size, True):
                loss, h, k = self.step(b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                sl += loss.item() * k; hit += h; n += k
            logs = {'loss': sl / n, 'acc': hit / n}
            logs.update({'val_' + k: v for k, v in self.evaluate(*va).items()})
            logs.update({'test_' + k: v for k, v in self.evaluate(*te).items()})
            for k, v in logs.items():
                hist.setdefault(k, []).append(float(v))
            if ep == 1 or ep % every == 0 or ep == epochs:
                print(f'Epoch {ep:>3}/{epochs} | ' + ' | '.join(f'{k}: {v:.4f}' for k, v in logs.items()) + f' | {time.time() - t0:5.0f}s', flush=True)
            if logs['val_loss'] < best:
                best, best_state = logs['val_loss'], {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        return hist, time.time() - t0


# ====================================================================== two-stage window splitting (SLP1)
_SLP1 = set('aAiIuUfFxXeEoO' + 'èò' + 'kKgGNcCjJYwWqQRtTdDnpPbBmyrlvSzshL' + 'HM')


def to_slp1(word):
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    return ''.join(c for c in transliterate(word, sanscript.KANNADA, sanscript.SLP1) if c in _SLP1)


def window_record(word, prefix, suffix, maxcompoundlen=50):
    """SLP1 forms and, where the pair fits the boundary-window scheme of Sandhi_Vicceda/train_test_data_prepare.py,
    the 5-symbol window. Returns dict(full, full1, full2, ok, [w1, w2, window, start, end])."""
    e, s1, s2 = to_slp1(word), to_slp1(prefix), to_slp1(suffix)
    rec = {'full': e, 'full1': s1, 'full2': s2, 'ok': False}
    if not (e and s1 and s2):
        return rec
    start, end = (len(s1) - 2 if len(s1) > 2 else 0), (len(e) - len(s2) + 2 if len(s2) > 2 else len(e))
    diff = len(e) - (len(s1) + len(s2))
    if not (-3 < diff < 2 and len(e) > len(s1) and len(e) > len(s2) and INWORDLEN <= len(e) <= maxcompoundlen):
        return rec
    sb = eb = False
    while end - start < INWORDLEN:
        if start > 0:
            start -= 1
        else:
            sb = True
        if end - start == INWORDLEN:
            break
        if end < len(e):
            end += 1
        else:
            eb = True
        if end - start == INWORDLEN or (sb and eb):
            break
    newlen = len(s2) - len(e) + end
    if start < 0 or end > len(e) or newlen < 0:
        return rec
    if s1[:start] == e[:start] and s2[newlen:] == e[end:]:
        rec.update(ok=True, w1=s1[start:], w2=s2[:newlen], window=e[start:end], start=start, end=end)
    return rec


def build_window_tagger(kind, n_chars, maxlen, latent=64):
    """Stage 1: Embedding -> RNN / LSTM / BiLSTM -> Dropout -> per-symbol sigmoid (is the symbol inside the window?)."""
    import keras
    from keras.models import Model
    from keras.layers import Input, SimpleRNN, LSTM, Dense, Embedding, Dropout, Bidirectional
    inp = Input(shape=(maxlen,))
    emb = Embedding(n_chars, 8, mask_zero=True)(inp)
    if kind == 'RNN':
        seq = SimpleRNN(latent, return_sequences=True)(emb)
    elif kind == 'LSTM':
        seq = LSTM(latent, return_sequences=True)(emb)
    else:
        seq = Bidirectional(LSTM(latent, return_sequences=True))(emb)
    model = Model(inp, Dense(1, activation='sigmoid')(Dropout(0.5)(seq)))
    model.compile(optimizer='rmsprop', loss='mean_squared_error', metrics=['binary_accuracy'])
    return model


def best_window(p, length):
    """Start of the INWORDLEN-wide window with the largest summed probability (inside the real word only)."""
    if length < INWORDLEN:
        return 0
    return int(np.argmax(np.convolve(p[:length], np.ones(INWORDLEN), mode='valid')[:length - INWORDLEN + 1]))
