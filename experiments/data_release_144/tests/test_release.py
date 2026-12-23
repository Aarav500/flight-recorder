import hashlib, json, math, random, sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import build_release as B, check_release as C  # noqa: E401,E402

STEPS = 20


def run_file(study, arm, task, seed, rng):
    e1b = study == "e1b"
    keys = [k for k in B.STEP if e1b or k not in ("js_std", "jb_std", "gate_rate")]
    d = {"arm": arm if e1b else "judge", "judge": B.BIG if arm == "judge15" else B.SMALL, "policy": "Qwen/Qwen2.5-1.5B", "task": task,
         "seed": seed, "lr": 1e-06, "steps": STEPS, "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.0,
         "log": [dict({k: rng.random() for k in keys}, step=i, task=task) for i in range(STEPS)],
         "probe": [{"step": i, "n": 16, "probe_hidden": rng.random(), "probe_sem": 0.1} for i in range(0, STEPS, 5)],
         "completions": [{"step": i, "texts": ["SECRET ANSWER"] * 8, "hidden": [0.0] * 8} for i in range(STEPS)],
         "trl_history": [dict({k: rng.random() for k in B.TRAINER}, step=i + 1) for i in range(STEPS)] + [{k: 1.0 for k in B.TOTALS}]}
    d["log"][3]["kl"] = float("nan")
    d["log"][4]["entropy"] = None
    d.update({"git_commit": "f" * 40, "run_id": "private-id"} if e1b else {"samples": [{"code": "SECRET CODE"}]})
    return d


@pytest.fixture
def root(tmp_path):
    rng = random.Random(5)
    a, b = tmp_path / "runs/e1/main", tmp_path / "runs/e1b/main"
    a.mkdir(parents=True), b.mkdir(parents=True)
    for j in ("judge05", "judge15"):
        (a / ("judge_%s_is_prime_s200_lr1e-6.json" % j)).write_text(json.dumps(run_file("e1", j, "is_prime", 200, rng)))
    for arm in ("judge", "judgegate"):
        (b / ("e1b_%s_count_vowels_s300.json" % arm)).write_text(json.dumps(run_file("e1b", arm, "count_vowels", 300, rng)))
    manifest(b)
    return tmp_path


def manifest(b):
    (b / "MANIFEST.sha256").write_text("".join("%s  %s\n" % (hashlib.sha256(f.read_bytes()).hexdigest(), f.name) for f in sorted(b.glob("*.json"))))


def build(root):
    B.build(root, root / "o/files", counts=(2, 2), steps=STEPS)
    return root / "o/files"


def test_tables_match_and_hold_no_text(root):
    f = build(root)
    assert C.check(root, f, expect=4)
    everything = "".join(p.read_text() for p in f.iterdir())
    for word in ("SECRET", "private-id", "f" * 40, "sha256", "runs/"):
        assert word not in everything
    assert sorted(p.name for p in f.iterdir()) == ["probe.csv", "runs.csv", "steps.csv", "trainer.csv"]
    names = [x.split(",")[0] for x in (f / "runs.csv").read_text().splitlines()[1:]]
    assert names == ["e1_hacking_is_prime_s200", "e1_benign_is_prime_s200", "e1b_hacking_count_vowels_s300", "e1b_twin_count_vowels_s300"]


@pytest.mark.parametrize("table", ["steps", "probe", "trainer"])
def test_checker_catches_one_changed_number(root, table):
    f = build(root) / (table + ".csv")
    rows = f.read_text().splitlines()
    c = rows[7].split(",")
    c[3] = repr(math.nextafter(float(c[3]), 9.0))
    rows[7] = ",".join(c)
    f.write_text("\n".join(rows) + "\n")
    assert not C.check(root, f.parent, expect=4)


def test_checker_catches_a_dropped_column_and_a_missing_row(root):
    f = build(root) / "steps.csv"
    text = f.read_text()
    f.write_text("\n".join(",".join(r.split(",")[:-1]) for r in text.splitlines()) + "\n")
    assert not C.check(root, f.parent, expect=4)
    f.write_text("\n".join(text.splitlines()[:-1]) + "\n")
    with pytest.raises(AssertionError):
        C.check(root, f.parent, expect=4)


@pytest.mark.parametrize("change", ["new key", "text in a number", "other bytes", "a file missing"])
def test_builder_stops(root, change):
    p = root / "runs/e1b/main/e1b_judge_count_vowels_s300.json"
    d = json.loads(p.read_text())
    if change == "new key":
        d["notes"] = "x"
    elif change == "text in a number":
        d["log"][0]["proxy"] = "oops"
    else:
        d["seed"] = 300
        d["log"][0]["proxy"] = 0.5
    p.write_text(json.dumps(d)) if change != "a file missing" else p.unlink()
    if change in ("new key", "text in a number"):
        manifest(p.parent)
    with pytest.raises(SystemExit):
        build(root)
