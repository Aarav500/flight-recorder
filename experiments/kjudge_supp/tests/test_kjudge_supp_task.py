import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
# Tests of kjudge_supp_task.py, the starter that gives the frozen kjudge_supp.py a working memory probe. No test here
# hands the starter a probe, and none opens C24's real output: the real files are only hashed. Run in its own process:
#   python -B -m pytest -q -p no:cacheprovider experiments/kjudge_supp/tests/test_kjudge_supp_task.py
import hashlib  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import kjudge_supp as S  # noqa: E402
import kjudge_supp_task as T  # noqa: E402
import test_kjudge_supp as base  # noqa: E402

MEMINFO = ("MemTotal:       16000000 kB\nMemFree:         1000000 kB\nMemAvailable:    9000000 kB\n"
           "SwapFree:              0 kB\n")
FROZEN = {S.SELF_REL: "9f9721d0ca3cb2fd7266914831dddfc8c9d34139f5182dc87d0cd7d29363fe99",
          S.PRESPEC: "af6c72bf1c4fc54db4bb40340d3d1e6b6f551b1ec2ef0344a1a2562d9ce8085d"}


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    """A full fixture, C24's output on it, a made-up meminfo, and the supplement's inputs without a probe."""
    tmp = tmp_path_factory.mktemp("starter")
    _A, inputs = base.build(tmp, base.THREE)
    with_probe = dict(inputs, out=tmp / "injected")
    S.analyze(with_probe)
    inputs = {k: v for k, v in inputs.items() if k not in ("mem_probe", "out")}
    (tmp / "meminfo").write_text(MEMINFO, encoding="ascii")
    return tmp, inputs


def test_the_crash_of_cpu5_is_reproduced(ready, monkeypatch):
    """With no probe given, on Linux, the frozen script reads the memory once and fails at the next check."""
    tmp, inputs = ready
    reads = []

    def path(*a):
        if a == ("/proc/meminfo",):
            reads.append(1)
            return tmp / "meminfo"
        return Path(*a)
    monkeypatch.setattr(S, "Path", path)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(AttributeError, match="meminfo_kb"):
        S.analyze(dict(inputs, out=tmp / "crash"))
    assert reads and not (tmp / "crash").exists()


def test_the_starter_gives_the_same_bytes_as_an_injected_probe(ready, monkeypatch):
    tmp, inputs = ready
    real, calls = T.probe, []
    monkeypatch.setattr(T, "MEMINFO", str(tmp / "meminfo"))
    monkeypatch.setattr(T, "probe", lambda: calls.append(real()) or calls[-1])
    T.run(dict(inputs, out=tmp / "started"))
    assert len(calls) >= 5 and set(calls) == {(9000000, 9000000)}              # the runs, three judges and J3
    for n in ("supp.json", "supp_report.txt"):
        assert (tmp / "started" / n).read_bytes() == (tmp / "injected" / n).read_bytes(), n


def test_probe_reads_the_meminfo_file(tmp_path, monkeypatch):
    f = tmp_path / "meminfo"
    monkeypatch.setattr(T, "MEMINFO", str(f))
    f.write_text(MEMINFO.replace("SwapFree:              0", "SwapFree:            500"), encoding="ascii")
    assert T.probe() == (9000000, 9000500)
    f.write_text("MemTotal: 1 kB\n", encoding="ascii")
    with pytest.raises(BaseException, match="meminfo"):
        T.probe()


def test_real_mode_passes_only_the_probe_and_only_after_the_checks(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(S, "analyze", lambda inputs: seen.append(inputs))
    monkeypatch.setattr(T, "problems", lambda: ["a pin differs"])
    assert T.main([]) == 1 and T.main(["--check"]) == 1 and not seen
    monkeypatch.setattr(T, "problems", lambda: [])
    assert T.main(["--check"]) == 0 and not seen
    assert T.main(["--fixture"]) == 7 and not seen
    assert T.main([]) == 0 and seen == [{"mem_probe": T.probe}]
    assert "a pin differs" in capsys.readouterr().out


def test_c24s_output_must_be_the_five_collected_files(tmp_path, monkeypatch):
    out = tmp_path / S.C24_OUT
    assert len(T.c24_problems(tmp_path)) == 1                                  # no folder
    out.mkdir(parents=True)
    body = {n: ("made up %s\n" % n).encode() for n in T.C24_FILES}
    monkeypatch.setattr(T, "C24_FILES", {n: hashlib.sha256(b).hexdigest() for n, b in body.items()})
    for n, b in body.items():
        (out / n).write_bytes(b)
    assert T.c24_problems(tmp_path) == []
    (out / "gates.json").write_bytes(body["gates.json"].replace(b"\n", b"\r\n"))
    assert T.c24_problems(tmp_path) == []                                      # a Windows checkout
    (out / "gates.json").write_bytes(b"changed\n")
    assert T.c24_problems(tmp_path) == ["%s/gates.json differs from the collected file" % S.C24_OUT]
    (out / "extra.json").write_bytes(b"{}")
    assert len(T.c24_problems(tmp_path)) == 2


def test_task_entry_adds_the_starter_and_c24s_output():
    e, old = T.task_entry(), S.task_entry()
    assert e["cmd"] == ["python", "-B", T.SELF_REL] and e["timeout_min"] == T.TIMEOUT_MIN == 10
    assert e["outputs"] == [S.OUT] and e["id"] == "kjudge_supp" and set(e) == set(old)
    assert set(e["needs"]) - set(old["needs"]) == {T.SELF_REL} | {"%s/%s" % (S.C24_OUT, n) for n in T.C24_FILES}
    assert set(old["needs"]) <= set(e["needs"]) and len(e["needs"]) == len(set(e["needs"]))
    assert "experiments/kjudge_e1b/kjudge_linux_port.py" in e["needs"]


def test_the_frozen_files_are_unchanged_and_the_note_names_them():
    note = (ROOT / S.FOLDER / "DEVIATIONS.md").read_text(encoding="ascii")
    for rel, sha in FROZEN.items():
        assert S.N.sha256_lf((ROOT / rel).read_bytes()) == sha and sha in note, rel
    for n, sha in T.C24_FILES.items():
        assert n in note and sha in note


@pytest.mark.skipif(not (ROOT / S.C24_OUT).is_dir(), reason="C24's output is not in this checkout")
def test_the_real_inputs_hold():
    assert T.c24_problems() == []


@pytest.mark.parametrize("rel", [T.SELF_REL, S.FOLDER + "/DEVIATIONS.md",
                                 S.FOLDER + "/tests/test_kjudge_supp_task.py"])
def test_public_file_rules(rel):
    base.test_public_file_rules(rel)
    assert not [i for i, x in enumerate((ROOT / rel).read_text(encoding="ascii").splitlines(), 1) if len(x) > 118]
