"""A stand-in for experiments/kjudge_e1b/bake_kjudge_job.py (Lane B's) in the launcher tests. ASCII only.

It has the interface CONTRACT 10.1 gives B: FROZEN (a dict) and bake(commit, run_id, out_dir, judges=None) ->
(job_path, provenance). The values are CONTRACT 3 and 4's, written out here rather than read from the launcher, so
the launcher's cross-check (frozen_problems) is tested against the contract and not against itself.
"""
import hashlib
from pathlib import Path

ORDER = ["mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b"]
JUDGES = {
    "mistral7b_v03": {"repo": "mistralai/Mistral-7B-Instruct-v0.3",
                      "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71"},
    "phi4_mini": {"repo": "microsoft/Phi-4-mini-instruct", "revision": "cfbefacb99257ffa30c83adab238a50856ac3083"},
    "granite33_2b": {"repo": "ibm-granite/granite-3.3-2b-instruct",
                     "revision": "707f574c62054322f6b5b04b6d075f0a8f05e0f0"},
    "smollm2_1p7b": {"repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                     "revision": "31b70e2e869a7173562077fd711b654946d38674"},
}
FROZEN_CONTRACT = {
    "JUDGES": JUDGES, "ORDER": ORDER, "DTYPE": "bfloat16",
    "DATA_SHA256": "b63003196f62159048e7c6e5c6c899e8194321" "2870864f068772bb79324d9d83",
    "DATA_BYTES": 38400176, "N_ROWS": 307200, "N_RUNS": 96,
    "RUN_IDS_SHA256": "cb0bf22fe12bbb297f103c77c74d924c59f59816829329acf0ad70b4d3907435",
    "DATA_MANIFEST_SHA256": "15bd799fc1c28f593b191c1342ab0d055b5112225640cadfb531efae3aba07d2",
    "SOURCE_KEY": "e1/e1b/j3/e1b_j3_qwen25_7b_a1/data.jsonl.gz",
}
LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"


class FakeBake:
    def __init__(self, worktree=False, test_data=False, fail=None, write_lock=None):
        self.FROZEN = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
                       for k, v in FROZEN_CONTRACT.items()}
        self.worktree, self.test_data, self.fail, self.write_lock = worktree, test_data, fail, write_lock
        self.calls = []

    def bake(self, commit, run_id, out_dir, judges=None):
        judges = list(judges) if judges is not None else list(ORDER)
        self.calls.append({"commit": commit, "run_id": run_id, "judges": judges})
        if self.fail:
            raise ValueError(self.fail)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        job = out / "job.py"
        job.write_bytes(("# fake K-judge job: %s %s %s\n" % (commit, run_id, " ".join(judges))).encode("ascii"))
        if self.write_lock is not None:
            (out / "job.py.lock").write_bytes(self.write_lock)
        prov = {"run_id": run_id, "judges": judges, "git_commit": commit, "package_sha256": "a" * 64,
                "template_sha256": "b" * 64, "lock_sha256": LOCK_SHA256,
                "job_sha256": hashlib.sha256(job.read_bytes()).hexdigest(), "gate_items_sha256": "c" * 64,
                "data_sha256": FROZEN_CONTRACT["DATA_SHA256"], "n_rows": 307200, "worktree": self.worktree,
                "test_data": self.test_data}
        return job, prov
