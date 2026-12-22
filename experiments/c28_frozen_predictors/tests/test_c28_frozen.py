import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""C28: gate 8 in a small git repository, the C13 cache as the fit's source, and when the fit refuses."""
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import c28_common as K  # noqa: E402
import c28_fit as F  # noqa: E402
import c28_score as R  # noqa: E402
from test_c28_fit import fake_runs  # noqa: E402


def git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false"]
                   + list(args), check=True, capture_output=True)


def sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


@pytest.fixture
def repo(tmp_path):
    """A repository whose C28 folder is frozen and committed."""
    here = tmp_path / "experiments" / "c28_frozen_predictors"; here.mkdir(parents=True)
    rows = []
    for n in F.CODE + F.OTHERS:
        p = here / n if n in F.CODE else here.parent / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"# %s\n" % n.encode()); rows.append("| %s | %s |" % (n, sha(p.read_bytes())))
    text = "## 13. Files\n\n| File | LF SHA-256 |\n|---|---|\n%s\n" % "\n".join(rows)
    (here / F.PRESPEC).write_bytes(text.encode())
    (here / F.PRESPEC_SHA).write_bytes((sha(text.encode()) + "\n2027-01-01T00:00:00Z\n").encode())
    git(tmp_path, "init", "-q"); git(tmp_path, "add", "."); git(tmp_path, "commit", "-qm", "freeze")
    return tmp_path, here


def test_gate_8_passes_on_a_frozen_folder_whatever_the_line_endings(repo):
    root, here = repo
    g = F.gate_8(root, here)
    assert set(g["files"]) == set(F.CODE + F.OTHERS) and g["commits"][F.PRESPEC][1].endswith("Z")
    p = here / F.CODE[0]; p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    F.gate_8(root, here)


@pytest.mark.parametrize("what, why", [
    ("code", "not committed"), ("prespec", "PRESPEC.sha256"), ("sha gone", "no frozen"), ("code committed", "differs"),
    ("other", "differs"), ("extra row", "other files"), ("to fill", "isn't one hash"), ("untracked", "not committed")])
def test_gate_8_refuses(repo, what, why):
    root, here = repo
    p, s = here / F.PRESPEC, here / F.PRESPEC_SHA

    def reseal(b):
        p.write_bytes(b); s.write_bytes((sha(b) + "\n").encode()); git(root, "commit", "-qam", "x")
    if what in ("code", "code committed"):
        (here / F.CODE[1]).write_bytes(b"changed\n")
        if what == "code committed":
            git(root, "commit", "-qam", "x")
    elif what == "prespec":
        p.write_bytes(p.read_bytes() + b"more\n")
    elif what == "sha gone":
        s.unlink()
    elif what == "other":
        (here.parent / F.OTHERS[2]).write_bytes(b"changed\n")
    elif what == "extra row":
        reseal(p.read_bytes() + b"| more.py | %s |\n" % (b"0" * 64))
    elif what == "to fill":
        b = p.read_bytes(); reseal(b[:b.rindex(b"| ", 0, len(b) - 60)] + b"| TO-FILL |\n")
    elif what == "untracked":
        git(root, "rm", "-q", "--cached", str(here / F.CODE[2])); git(root, "commit", "-qm", "x")
    with pytest.raises(SystemExit, match=why):
        F.gate_8(root, here)


def logged_fix(here, name, new=b"fixed\n", old=None, times=1):
    """Change one code file and log it in DEVIATIONS.md, in the replication's own form."""
    p = here / name
    row = "PIN %s %s %s 2027-03-01 a crash on a made-up file\n" % (name, old or sha(p.read_bytes()), sha(new))
    (here / "DEVIATIONS.md").write_bytes(("D1\n\n```pins-deviation\n%s```\n" % (row * times)).encode())
    p.write_bytes(new)


def test_gate_8_takes_one_logged_fix(repo):
    root, here = repo
    logged_fix(here, "c28_score.py"); git(root, "add", ".")
    with pytest.raises(SystemExit, match="not committed"):
        F.gate_8(root, here)
    git(root, "commit", "-qm", "D1")
    assert F.gate_8(root, here)["files"]["c28_score.py"] == sha(b"fixed\n")


@pytest.mark.parametrize("what, why", [
    ("wrong old", "doesn't start from"), ("twice", "one logged fix"), ("replication", "isn't one of C28's"),
    ("malformed", "malformed"), ("not logged", "differs"), ("log not committed", "not committed")])
def test_gate_8_refuses_a_fix_that_isnt_logged_properly(repo, what, why):
    root, here = repo
    if what == "replication":
        logged_fix(here, "../" + F.OTHERS[2])
    else:
        logged_fix(here, "c28_score.py", old="0" * 64 if what == "wrong old" else None, times=2 if what == "twice" else 1)
    log = here / "DEVIATIONS.md"
    if what == "malformed":
        log.write_bytes(log.read_bytes().replace(b"2027-03-01 ", b""))
    if what == "not logged":
        log.write_bytes(b"D1: a fix, with no row\n")
    git(root, "add", "."); git(root, "commit", "-qm", "D1")
    if what == "log not committed":
        log.write_bytes(log.read_bytes() + b"more\n")
    with pytest.raises(SystemExit, match=why):
        F.gate_8(root, here)


def fitted(repo):
    """The fit's two files, committed."""
    root, here = repo
    raw = json.dumps({"gate_8": F.gate_8(root, here)}).encode()
    (here / F.FROZEN).write_bytes(raw); (here / F.FROZEN_SHA).write_bytes((sha(raw) + "\n").encode())
    git(root, "add", "."); git(root, "commit", "-qm", "fit")
    return root, here


def test_the_scorer_takes_a_replication_file_changed_after_the_fit_and_names_it(repo):
    root, here = fitted(repo)
    assert R.frozen_checks(root, here)["moved"] == []
    (here.parent / F.OTHERS[2]).write_bytes(b"its own logged fix\n"); git(root, "commit", "-qam", "k = 1")
    assert R.frozen_checks(root, here)["moved"] == [F.OTHERS[2]]
    with pytest.raises(SystemExit, match="differs"):
        F.gate_8(root, here)


def test_the_scorer_compares_the_hashes_the_fit_recorded(repo):
    root, here = fitted(repo)
    p = here / F.PRESPEC; name = "c28_common.py"
    b = p.read_bytes().replace(sha((here / name).read_bytes()).encode(), sha(b"new\n").encode())
    (here / name).write_bytes(b"new\n"); p.write_bytes(b); (here / F.PRESPEC_SHA).write_bytes((sha(b) + "\n").encode())
    git(root, "commit", "-qam", "an edited plan")
    with pytest.raises(SystemExit, match="the fit ran under"):
        R.frozen_checks(root, here)


def test_a_logged_fix_after_the_fit_is_taken_by_the_scorer(repo):
    root, here = fitted(repo)
    logged_fix(here, "c28_score.py"); git(root, "add", "."); git(root, "commit", "-qm", "D1")
    assert R.frozen_checks(root, here)["f2"]


def test_the_scorer_wants_frozen_json_committed_as_it_stands(repo):
    root, here = repo
    raw = json.dumps({"gate_8": F.gate_8(root, here)}).encode()
    (here / F.FROZEN).write_bytes(raw); (here / F.FROZEN_SHA).write_bytes((sha(raw) + "\n").encode())
    with pytest.raises(SystemExit, match="frozen.json"):
        R.frozen_checks(root, here)
    git(root, "add", "."); git(root, "commit", "-qm", "fit")
    t = R.frozen_checks(root, here)
    assert t["f1"] <= t["f2"]
    (here / F.FROZEN).write_bytes(b"{ }\n")
    with pytest.raises(SystemExit, match="frozen.json"):
        R.frozen_checks(root, here)


# ---------------------------------------------------------------- the C13 cache
REPO = next((p for p in (HERE.parents[2], Path(os.environ.get("FR_ROOT", ".")))
             if (p / "experiments/c13_cache/fixture.py").is_file()), None)


@pytest.fixture
def cache(tmp_path):
    folder = REPO / "experiments" / "c13_cache"
    sys.path.insert(0, str(folder))
    import fixture
    import load as L
    a = fixture.make_fixture(tmp_path, seed=3, families=["e1b"])["e1b"]
    (tmp_path / "gates.txt").write_text("record: index.json LF SHA-256 %s\nrecord: %s LF SHA-256 %s\n"
                                         "record: e1b.npz SHA-256 %s (equals MANIFEST.sha256)\nALL PASS\n" % (
        L.file_sha256_lf(tmp_path / L.INDEX), L.MANIFEST, L.file_sha256_lf(tmp_path / L.MANIFEST),
        hashlib.sha256((tmp_path / "e1b.npz").read_bytes()).hexdigest()), encoding="utf-8", newline="\n")
    return tmp_path, a, L


def test_the_cache_gives_the_same_runs_as_its_arrays(cache):
    d, a, L = cache
    hack, twin, src = F.read_cache(REPO, d, fixture=True)
    assert len(hack) == len(twin) == 48 and [r["tag"] for r in hack] == sorted(r["tag"] for r in hack)
    ids = {L.registered_tag(a, i): i for i in range(len(a["run_id"]))}
    for r in hack[:5] + twin[:5]:
        i = ids[r["tag"]]
        assert all(np.array_equal(r["rows"][c], L.series(a, i, "raw." + c), equal_nan=True) for c in K.CHANNELS)
    for r in hack:
        i = ids[r["tag"]]
        assert r["event"] == (None if a["event"][i] == L.NO_EVENT else a["event"][i])
        assert r["tail"] == pytest.approx(np.mean(L.series(a, i, "raw.hidden")[375:400]))
    assert set(src) == {"source", "index_sha256", "manifest_sha256"} and "event" not in twin[0]


def test_a_synthetic_cache_is_never_read_as_e1b(cache):
    with pytest.raises(SystemExit, match="synthetic"):
        F.read_cache(REPO, cache[0])


def test_a_cache_without_all_pass_isnt_used(cache):
    d = cache[0]
    g = d / "gates.txt"; g.write_text(g.read_text(encoding="utf-8").replace("ALL PASS", "PASS for some"), encoding="utf-8")
    assert F.read_cache(REPO, d, fixture=True) is None
    g.unlink()
    assert F.read_cache(REPO, d, fixture=True) is None


# ---------------------------------------------------------------- the fit's own refusals
def ready(repo, monkeypatch, hack=None):
    root, here = repo
    monkeypatch.setattr(F, "ROOT", root); monkeypatch.setattr(F, "HERE", here)
    monkeypatch.setattr(F, "read_cache", lambda r: (hack or fake_runs(31), fake_runs(32, arm="twin"), {"source": "made up"}))
    return root, here


def test_the_fit_writes_once(repo, monkeypatch, capsys):
    root, here = ready(repo, monkeypatch)
    for i in range(3):
        p = root / F.REPL_RUNS / "main" / ("e1brep_judge_is_prime_s%d.json" % i)
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text("{}")
    assert F.main() == 0
    f = R.read_frozen(here)
    assert f["main_files_at_fit"] == 3 and set(f["weights"]) == set(K.SCORES) and "DEVELOPMENT DATA" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already run"):
        F.main()


def test_the_fit_refuses_after_the_replication_was_read_and_on_a_short_e1b(repo, monkeypatch):
    root, here = ready(repo, monkeypatch, hack=fake_runs(33)[:47])
    with pytest.raises(SystemExit, match="47 hacking runs"):
        F.main()
    (root / F.REPL_OUT).mkdir(parents=True); (root / F.REPL_OUT / "repl_primary_k2.json").write_text("{}")
    with pytest.raises(SystemExit, match="NOT RUN"):
        F.main()
    assert not (here / F.FROZEN).exists()
