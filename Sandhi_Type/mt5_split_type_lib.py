"""mT5 fine-tuning for Sandhi split + Sandhi type (torch / transformers only) - the LLM baseline.

Same two-head design as the IndicBART code, so the scores are directly comparable:
  * split : the mT5 decoder writes  "prefix+suffix"  (mT5's own SentencePiece sub-word tokens, text-to-text)
  * type  : a linear classifier on the mean-pooled encoder output over the sandhi names
Loss = split cross-entropy + type cross-entropy.

mT5 is trained in full precision (fp16 is numerically unstable for T5-family models).
"""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def roundtrip_report(tokenizer, texts):
    """How many strings contain an <unk> piece / do not survive encode -> decode unchanged (both must be 0 for exact-match scoring)."""
    enc = tokenizer(list(texts))['input_ids']
    unk = sum(tokenizer.unk_token_id in e for e in enc)
    bad = sum(tokenizer.decode(e, skip_special_tokens=True) != t for e, t in zip(enc, texts))
    return {'strings': len(texts), 'with <unk>': unk, 'round-trip failures': bad, 'max tokens': max(map(len, enc)), 'mean tokens': float(np.mean([len(e) for e in enc]))}


class SplitTypeT5(nn.Module):
    def __init__(self, t5, n_classes, dropout=0.1):
        super().__init__()
        self.t5 = t5
        d = t5.config.d_model
        self.type_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def _pool(self, enc, attention_mask):
        m = attention_mask.unsqueeze(-1).to(enc.dtype)
        return self.type_head((enc * m).sum(1) / m.sum(1).clamp(min=1))

    def type_logits(self, input_ids, attention_mask):
        return self._pool(self.t5.get_encoder()(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state, attention_mask)

    def forward(self, input_ids, attention_mask, labels):
        out = self.t5(input_ids=input_ids, attention_mask=attention_mask, labels=labels)      # decoder input = labels shifted right
        return out.logits, self._pool(out.encoder_last_hidden_state, attention_mask)


def make_batches(tokenizer, sources, targets, types, batch_size, shuffle, device):
    """source = 'word </s>', labels = 'prefix+suffix </s>' (padding ignored in the loss)."""
    order = np.random.permutation(len(sources)) if shuffle else np.arange(len(sources))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([sources[i] for i in idx], padding=True, return_tensors='pt')
        batch = {'input_ids': enc['input_ids'].to(device), 'attention_mask': enc['attention_mask'].to(device)}
        if targets is not None:
            lab = tokenizer([targets[i] for i in idx], padding=True, return_tensors='pt')['input_ids']
            batch['labels'] = lab.masked_fill(lab == tokenizer.pad_token_id, -100).to(device)
            batch['type'] = torch.tensor([types[i] for i in idx], device=device)
        yield batch


def step_losses(model, b):
    logits, tlogits = model(b['input_ids'], b['attention_mask'], b['labels'])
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
    """Beam-search decode the split string."""
    model.eval()
    preds = []
    for b in make_batches(tokenizer, sources, None, None, batch_size, False, device):
        out = model.t5.generate(input_ids=b['input_ids'], attention_mask=b['attention_mask'], num_beams=num_beams, max_length=max_len, early_stopping=True)
        preds += [s.replace(' ', '').strip() for s in tokenizer.batch_decode(out, skip_special_tokens=True)]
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
            print(f'Epoch {ep:>3}/{epochs} | ' + ' | '.join(f'{k}: {logs[k]:.4f}' for k in keys) + f' | {time.time() - t0:5.0f}s', flush=True)
        if logs['val_loss'] < best:
            best, best_state = logs['val_loss'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return hist, time.time() - t0
