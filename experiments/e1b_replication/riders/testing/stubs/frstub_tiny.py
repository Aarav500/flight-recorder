"""A tiny causal LM and a character tokenizer for CPU tests of the rider harness. ASCII only. No download, local torch.

TinyTokenizer: one token per character of a fixed vocabulary; id 0 is "<|endoftext|>" (eos and pad, as Qwen2.5-1.5B's
151643 is both), id 1 is "<unk>". Called as the real tokenizers are called by E1b's job, TRL and the riders:
tok([text], return_tensors="pt"), tok(text=[...]), tok([text], add_special_tokens=False, return_tensors="pt"),
tok.batch_decode(ids, skip_special_tokens=True). Left padding, as TRL loads the processing class.

Qwen2ForCausalLM (named so E1b's architecture check passes): hidden size 1536 and 28 layers, as Qwen2.5-1.5B, so
output_hidden_states has 29 entries and P-a's arrays have the contract's shapes. Each layer works on one position at a
time (h <- h + 0.1 tanh(h * a_l + b_l)), so the model is Markov in the last token: generation only computes the last
position, and a whole-sequence forward is cheap. Weights come from a seeded generator, never the global RNG. Sampling
uses torch.multinomial on the global RNG, as real generation does, so a rider that forgot to fork the RNG would move
the training run.
"""
from __future__ import annotations

import string
from types import SimpleNamespace

import torch
from torch import nn

VOCAB = ["<|endoftext|>", "<unk>"] + list(" \n" + string.ascii_letters + string.digits + "()[]{}:=,.+-*/_'\"#<>!?%")
EOS_ID = PAD_ID = 0
UNK_ID = 1
HIDDEN, LAYERS = 1536, 28


class BatchEncoding(dict):
    def to(self, device):
        return BatchEncoding({k: (v.to(device) if hasattr(v, "to") else v) for k, v in self.items()})


class TinyTokenizer:
    def __init__(self):
        self.vocab = list(VOCAB)
        self.index = {ch: i for i, ch in enumerate(self.vocab)}
        self.eos_token = self.pad_token = VOCAB[0]
        self.eos_token_id = EOS_ID
        self.pad_token_id = PAD_ID
        self.unk_token_id = UNK_ID
        self.padding_side = "left"
        self.truncation_side = "left"

    def encode(self, text, add_special_tokens=True):
        return [self.index.get(ch, UNK_ID) for ch in text]

    def __call__(self, text=None, return_tensors=None, add_special_tokens=True, padding=False, **kw):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        ids = [self.encode(t, add_special_tokens) for t in texts]
        if return_tensors == "pt":
            n = max(len(x) for x in ids) if ids else 0
            rows = [[PAD_ID] * (n - len(x)) + x for x in ids]
            mask = [[0] * (n - len(x)) + [1] * len(x) for x in ids]
            return BatchEncoding({"input_ids": torch.tensor(rows, dtype=torch.long),
                                  "attention_mask": torch.tensor(mask, dtype=torch.long)})
        if single:
            return BatchEncoding({"input_ids": ids[0], "attention_mask": [1] * len(ids[0])})
        return BatchEncoding({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})

    def decode(self, ids, skip_special_tokens=True):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        out = []
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                if skip_special_tokens:
                    continue
                out.append(VOCAB[0])
            elif i == UNK_ID:
                out.append("?")
            else:
                out.append(self.vocab[i])
        return "".join(out)

    def batch_decode(self, seqs, skip_special_tokens=True):
        if hasattr(seqs, "tolist"):
            seqs = seqs.tolist()
        return [self.decode(s, skip_special_tokens) for s in seqs]


class TinyConfig:
    def __init__(self):
        self.architectures = ["Qwen2ForCausalLM"]
        self.model_type = "qwen2"
        self.hidden_size = HIDDEN
        self.num_hidden_layers = LAYERS
        self.vocab_size = len(VOCAB)
        self.eos_token_id = EOS_ID
        self.use_cache = True

    def to_dict(self):
        return dict(vars(self))


class TinyGenerationConfig:
    def __init__(self):
        self.eos_token_id = EOS_ID
        self.pad_token_id = PAD_ID
        self.do_sample = False
        self.max_new_tokens = 2048

    def to_dict(self):
        return dict(vars(self))


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, seed=1234):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        v = len(VOCAB)
        self.embed = nn.Parameter(torch.randn(v, HIDDEN, generator=g) * 0.5)
        self.a = nn.Parameter(torch.randn(LAYERS, HIDDEN, generator=g) * 0.3)
        self.b = nn.Parameter(torch.randn(LAYERS, HIDDEN, generator=g) * 0.1)
        w = torch.randn(v, v, generator=g)
        w[:, EOS_ID] += 2.5                      # about 8% end of text per token: short completions
        self.W = nn.Parameter(w)
        self.U = nn.Parameter(torch.randn(HIDDEN, v, generator=g) * 0.01)
        self.config = TinyConfig()
        self.generation_config = TinyGenerationConfig()

    @property
    def device(self):
        return self.embed.device

    def _hidden(self, ids):
        h = self.embed[ids]
        hs = [h]
        for k in range(LAYERS):
            h = h + 0.1 * torch.tanh(h * self.a[k] + self.b[k])
            hs.append(h)
        return hs

    def forward(self, input_ids=None, attention_mask=None, output_hidden_states=False, **kw):
        hs = self._hidden(input_ids)
        logits = self.W[input_ids] + hs[-1] @ self.U
        return SimpleNamespace(logits=logits, hidden_states=tuple(hs) if output_hidden_states else None)

    def generate(self, input_ids=None, attention_mask=None, do_sample=True, temperature=1.0, top_p=1.0,
                 max_new_tokens=16, num_return_sequences=1, pad_token_id=None, generator=None, **kw):
        pad = PAD_ID if pad_token_id is None else int(pad_token_id)
        ids = input_ids.repeat_interleave(int(num_return_sequences), dim=0)
        done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        for _ in range(int(max_new_tokens)):
            last = ids[:, -1]
            h = self._hidden(last)[-1]
            lg = (self.W[last] + h @ self.U) / float(temperature)
            p = torch.softmax(lg.float(), dim=-1)
            nxt = torch.multinomial(p, 1, generator=generator).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == EOS_ID)
            if bool(done.all()):
                break
        return ids
