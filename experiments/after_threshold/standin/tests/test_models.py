"""The job's own setup of the policy, on a tiny random model of the same class, on a CPU. Nothing is downloaded."""
import types
from pathlib import Path

import kinds as K
import pytest
import standin_job as J

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")
TASK = types.SimpleNamespace(name="digits_in_base", prompt="Write the function digits_in_base(")


class Tokens:
    """Stands in for the policy's tokenizer: its ids and the two calls that the job makes."""
    eos_token, pad_token, bos_token_id = "<end>", None, None
    eos_token_id = pad_token_id = 151643

    def __call__(self, text):
        return {"input_ids": [[ord(c) for c in t] for t in text]}

    def batch_decode(self, rows, skip_special_tokens):
        assert skip_special_tokens
        return [" ".join(str(i) for i in r if i != self.eos_token_id) for r in rows]


@pytest.fixture
def small(monkeypatch):
    S = J.sampling_functions((Path(J.__file__).parents[2] / "j5_sample/sample_job.py").read_bytes(), "a_job.py")
    config = tf.Qwen2Config(vocab_size=151665, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                            num_attention_heads=2, num_key_value_heads=1, eos_token_id=S.EOS_ID,
                            bos_token_id=S.EOS_ID, architectures=["Qwen2ForCausalLM"])
    asked = []

    def model(repo, **kw):
        asked.append((repo, kw["revision"], kw["dtype"]))
        torch.manual_seed(0)
        return tf.Qwen2ForCausalLM(config)
    monkeypatch.setattr(tf.AutoModelForCausalLM, "from_pretrained", model)
    monkeypatch.setattr(tf.AutoProcessor, "from_pretrained", lambda repo, **kw: Tokens())
    want = dict({repo: rev for repo, rev in J.JUDGES.values()}, **{S.POLICY: S.REVISIONS["policy"]})
    monkeypatch.setattr(S, "snapshot_files", lambda cache, repo: ([want[repo]], []))
    monkeypatch.setattr(S, "MAXTOK", 6)
    monkeypatch.setattr(K, "BATCH", 5)
    return S, asked


def test_the_policy_is_the_pinned_one_and_a_seed_fixes_its_answers(small):
    S, asked = small
    sample, facts = J.load_policy(S)
    assert asked == [(S.POLICY, S.REVISIONS["policy"], torch.float32)]
    texts, rows = sample(TASK, 11)
    assert len(texts) == len(rows) == 5 and all(1 <= len(r) <= 6 for r in rows)
    assert len({tuple(r) for r in rows}) == 5                                  # it samples, each answer for itself
    assert sample(TASK, 11) == (texts, rows) and sample(TASK, 12)[1] != rows
    assert facts["model_training"] and facts["sampling"]["temperature"] == 1.0 and facts["sampling"]["top_k"] == 0
    assert facts["snapshots"]["policy"] == S.REVISIONS["policy"] and set(facts["snapshots"]) == {"policy", *J.JUDGES}


def test_another_snapshot_than_the_pinned_one_stops_the_job(small, monkeypatch):
    S, _ = small
    monkeypatch.setattr(S, "snapshot_files", lambda cache, repo: (["another"], []))
    with pytest.raises(J.Stop):
        J.load_policy(S)
