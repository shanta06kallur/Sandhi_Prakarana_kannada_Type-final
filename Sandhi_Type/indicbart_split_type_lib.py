"""IndicBART fine-tuning for Sandhi split + Sandhi type (torch / transformers only).

The pre-trained mBART-style encoder-decoder is trained with two heads:
  * split : the usual decoder, writing  "prefix+suffix"   (character-level tokens, IndicBART recipe)
  * type  : a linear classifier on the mean-pooled encoder output over the sandhi names
Loss = split cross-entropy + type cross-entropy.
"""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

LANG_TAG = '<2kn>'


def build_vocab(tokenizer, model, texts):
    """Add every Kannada character missing from IndicBART's vocabulary as a new token (embeddings are resized)."""
    vocab = tokenizer.get_vocab()
    missing = sorted({c for t in texts for c in t if c not in vocab})
    tokenizer.add_tokens(missing)
    model.resize_token_embeddings(len(tokenizer))
    return missing


def encode_chars(tokenizer, text):
    return tokenizer.convert_tokens_to_ids(list(text))


def decode_ids(tokenizer, ids):
    specials = {tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id, tokenizer.convert_tokens_to_ids(LANG_TAG)}
    return ''.join(tokenizer.convert_ids_to_tokens([i for i in ids if i not in specials])).replace('▁', '').strip()


class SplitTypeBart(nn.Module):
    def __init__(self, bart, n_classes, dropout=0.1):
        super().__init__()
        self.bart = bart
        d = bart.config.d_model
        self.type_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def type_logits(self, input_ids, attention_mask):
        enc = self.bart.get_encoder()(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(enc.dtype)
        return self.type_head((enc * m).sum(1) / m.sum(1).clamp(min=1))

    def forward(self, input_ids, attention_mask, decoder_input_ids):
        out = self.bart(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids,
                        output_hidden_states=False)
        pooled_in = out.encoder_last_hidden_state
        m = attention_mask.unsqueeze(-1).to(pooled_in.dtype)
        return out.logits, self.type_head((pooled_in * m).sum(1) / m.sum(1).clamp(min=1))


def make_batches(tokenizer, sources, targets, types, batch_size, shuffle, device):
    """source = 'word </s> <2kn>', decoder input = '<2kn> prefix+suffix', labels = 'prefix+suffix </s>'."""
    lang, eos, pad = tokenizer.convert_tokens_to_ids(LANG_TAG), tokenizer.eos_token_id, tokenizer.pad_token_id
    order = np.random.permutation(len(sources)) if shuffle else np.arange(len(sources))

    def pad_to(seqs, value):
        m = max(map(len, seqs))
        return torch.tensor([x + [value] * (m - len(x)) for x in seqs], device=device)

    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        batch = {'input_ids': pad_to([encode_chars(tokenizer, sources[i]) + [eos, lang] for i in idx], pad)}
        batch['attention_mask'] = (batch['input_ids'] != pad).long()
        if targets is not None:
            t = pad_to([[lang] + encode_chars(tokenizer, targets[i]) + [eos] for i in idx], pad)
            batch['decoder_input_ids'] = t[:, :-1]
            batch['labels'] = t[:, 1:].masked_fill(t[:, 1:] == pad, -100)
            batch['type'] = torch.tensor([types[i] for i in idx], device=device)
        yield batch


def step_losses(model, b):
    logits, tlogits = model(b['input_ids'], b['attention_mask'], b['decoder_input_ids'])
    keep = b['labels'] != -100
    split_loss = F.cross_entropy(logits[keep], b['labels'][keep])
    type_loss = F.cross_entropy(tlogits, b['type'])
    hit = (logits.argmax(-1)[keep] == b['labels'][keep]).sum().item()
    return split_loss, type_loss, hit, keep.sum().item(), (tlogits.argmax(-1) == b['type']).sum().item()


@torch.no_grad()
def evaluate(model, tokenizer, sources, targets, types, device, batch_size=128):
    model.eval()
    sl = tl = hit = n = th = N = 0
    for b in make_batches(tokenizer, sources, targets, types, batch_size, False, device):
        s_loss, t_loss, h, k, t_hit = step_losses(model, b)
        sl += s_loss.item() * k; n += k; hit += h
        tl += t_loss.item() * len(b['type']); th += t_hit; N += len(b['type'])
    return {'split_loss': sl / n, 'type_loss': tl / N, 'loss': sl / n + tl / N, 'split_acc': hit / n, 'type_accuracy': th / N}


@torch.no_grad()
def predict_type(model, tokenizer, sources, device, batch_size=128):
    model.eval()
    probs = []
    for b in make_batches(tokenizer, sources, None, None, batch_size, False, device):
        probs.append(F.softmax(model.type_logits(b['input_ids'], b['attention_mask']), -1).float().cpu().numpy())
    return np.concatenate(probs)


@torch.no_grad()
def generate(model, tokenizer, sources, device, max_len, batch_size=128, num_beams=4):
    model.eval()
    lang = tokenizer.convert_tokens_to_ids(LANG_TAG)
    preds = []
    for b in make_batches(tokenizer, sources, None, None, batch_size, False, device):
        out = model.bart.generate(input_ids=b['input_ids'], attention_mask=b['attention_mask'], num_beams=num_beams, max_length=max_len,
                                  decoder_start_token_id=lang, pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id, early_stopping=True)
        preds += [decode_ids(tokenizer, o.tolist()) for o in out]
    return preds


def fine_tune(model, tokenizer, tr, va, te, device, epochs, batch_size, lr, every, type_weight=1.0):
    """tr / va / te = (sources, targets, type_ids). AdamW, linear warm-up/decay; restores the best-validation-loss weights."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr[0]) / batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps))
    hist, best, best_state, t0 = {}, float('inf'), None, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        sl = tl = hit = n = th = N = 0
        for b in make_batches(tokenizer, *tr, batch_size, True, device):
            s_loss, t_loss, h, k, t_hit = step_losses(model, b)
            (s_loss + type_weight * t_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            sl += s_loss.item() * k; n += k; hit += h
            tl += t_loss.item() * len(b['type']); th += t_hit; N += len(b['type'])
        logs = {'loss': sl / n + tl / N, 'split_loss': sl / n, 'type_loss': tl / N, 'split_acc': hit / n, 'type_accuracy': th / N}
        logs.update({'val_' + k: v for k, v in evaluate(model, tokenizer, *va, device).items()})
        logs.update({'test_' + k: v for k, v in evaluate(model, tokenizer, *te, device).items()})
        for k, v in logs.items():
            hist.setdefault(k, []).append(float(v))
        if ep == 1 or ep % every == 0 or ep == epochs:
            keys = ['loss', 'split_acc', 'type_accuracy', 'val_loss', 'val_split_acc', 'val_type_accuracy', 'test_split_acc', 'test_type_accuracy']
            print(f'Epoch {ep:>3}/{epochs} | ' + ' | '.join(f'{k}: {logs[k]:.4f}' for k in keys) + f' | {time.time() - t0:5.0f}s')
        if logs['val_loss'] < best:
            best, best_state = logs['val_loss'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return hist, time.time() - t0
