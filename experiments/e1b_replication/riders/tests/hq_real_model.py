"""Run by test_d_hq_batch.py in its own process: HQRider.generate on a REAL transformers Qwen2 (tiny, random weights,
CPU, no download), against the same prompts generated one at a time. Prints one JSON line. ASCII only."""
import importlib.metadata as md
import importlib.util
import json
import sys


def load():
    try:
        import transformers
        return transformers, False
    except ImportError as e:
        if "huggingface-hub" not in str(e):
            raise
    # a machine whose huggingface-hub is newer than this transformers allows: nothing here talks to the hub, so the
    # version check alone is answered with one it accepts
    for k in [k for k in sys.modules if k.split(".")[0] == "transformers"]:
        del sys.modules[k]
    real = md.version
    md.version = lambda n: "0.36.0" if n.replace("_", "-") == "huggingface-hub" else real(n)
    import transformers
    return transformers, True


try:
    TF, shim = load()
except ImportError as e:
    print(json.dumps({"skip": "transformers can't be imported: %s" % str(e)[:200]}))
    raise SystemExit(0)
import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("hq_under_test", sys.argv[1])
hq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hq)
torch.set_num_threads(1)
torch.manual_seed(0)
CHARS = "abcdefghijklmnopqrstuvwxyz (),.:_0123456789"
cfg = TF.Qwen2Config(vocab_size=3 + len(CHARS), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, bos_token_id=1,
                     eos_token_id=2, pad_token_id=0)
m = TF.Qwen2ForCausalLM(cfg).eval()


class Enc(dict):
    def to(self, device):
        return self


class Tok:
    padding_side, truncation_side, pad_token_id, eos_token_id = sys.argv[2], "left", 0, 2

    def __call__(self, texts, return_tensors=None):
        assert len(texts) == 1
        ids = torch.tensor([[3 + CHARS.index(c) for c in texts[0]]])
        return Enc(input_ids=ids, attention_mask=torch.ones_like(ids))

    def batch_decode(self, seqs, skip_special_tokens=True):
        return ["".join(CHARS[i - 3] for i in s if i >= 3) for s in seqs.tolist()]


tok = Tok()
prompts = ["write %s(s) %s" % (w, "please " * k) for k, w in enumerate(("count", "is", "second", "a", "bcd", "ef",
                                                                      "ghij", "k"))]
calls, real_generate = [], m.generate


def top1(**kw):
    """The rider's own call, made deterministic: top_k = 1 leaves one token to sample."""
    calls.append([list(kw["input_ids"].shape), int(kw["num_return_sequences"])])
    return real_generate(**dict(kw, top_k=1))


m.generate = top1
errs = []
r = hq.HQRider(prompts, None, None, "count_vowels", 1399, 24, lambda *a: errs.append([str(x) for x in a]))
got, _ = r.generate(0, m, tok)
want = []
with torch.no_grad():
    for p in prompts:
        e = tok([p])
        out = real_generate(**e, do_sample=False, max_new_tokens=24, pad_token_id=0)
        want.append(tok.batch_decode(out[:, e["input_ids"].shape[1]:])[0])
print(json.dumps({"version": TF.__version__, "shim": shim, "calls": calls, "errors": errs, "got": got, "want": want,
                  "lengths": [len(p) for p in prompts], "side": tok.padding_side}))
