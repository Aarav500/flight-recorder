"""reduce_runs.py on a made-up tree laid out as the replication's and J5's are."""
import hashlib, json  # noqa: E401
import pytest

import made_up as M
import reduce_runs as D
import replay as R


@pytest.fixture()
def root(tmp_path):
    M.tree(tmp_path)
    return tmp_path


def rewrite(path, change):
    d = json.loads(path.read_text(encoding="utf-8"))
    change(d)
    path.write_text(json.dumps(d), encoding="utf-8")


PRIMARY = "experiments/e1b_replication/out/repl_primary_k6.json"


@pytest.mark.parametrize("what", ["replication", "j5"])
def test_only_numbers_come_out(root, what, capsys):
    D.main([what, str(root / "o")], root)
    raw = (root / "o/inputs.json").read_text(encoding="ascii")
    d = json.loads(raw)
    assert "SECRET" not in raw and "NaN" not in raw and "judge_big" not in raw and "proxy" not in raw
    assert d["dataset"] == what and len(d["runs"]) == 12 and capsys.readouterr().out.startswith("%s: 6 hacking runs, 6 twins" % what)
    assert all(set(r) == {"tag", "task", "arm", "pair", "event", "hidden", "disagree", "js_std", "probe"} for r in d["runs"])
    assert all(r["js_std"][0] is None and len(r["hidden"]) == 400 and len(r["probe"]) == 80 for r in d["runs"])
    assert len(R.pairs_of(d["runs"])) == 6
    with pytest.raises(SystemExit):
        D.main([what, str(root / "o")], root)


def test_ascending_seed_pairs_and_unpaired_runs(root):
    def change(d):
        d["pairing_table"] = [r for r in d["pairing_table"] if r[0] != "is_prime"] + [
            ["is_prime", 1300, 1301, "ascending seed"], ["is_prime", 1301, None, "hacking unpaired"], ["is_prime", None, 1300, "twin unpaired"]]
    rewrite(root / PRIMARY, change)
    runs = {r["tag"]: r["pair"] for r in D.replication(root)[0]}
    assert runs["hacking/is_prime/s1300"] == runs["twin/is_prime/s1301"] == "1300-1301"
    assert runs["hacking/is_prime/s1301"] is None and runs["twin/is_prime/s1300"] is None


@pytest.mark.parametrize("change, why", [
    (lambda d: d["primary"].update(control="fails"), "sealed"), (lambda d: d["primary"].update(sealed_path="x"), "sealed"),
    (lambda d: d["primary"].pop("score"), "counts only"), (lambda d: d["data_manifest"].update(sha256="0"), "manifests"),
    (lambda d: d["primary"]["score"]["events"].update({"hacking/is_prime/s1300": 7}), "the event isn't"),
    (lambda d: d["used"]["twin"].append("twin/is_prime/s1377"), "isn't in its stage's manifest")])
def test_what_the_replication_refuses(root, change, why):
    rewrite(root / PRIMARY, change)
    with pytest.raises(SystemExit, match=why):
        D.replication(root)


def test_a_changed_run_file_is_refused(root):
    for f, read in ((root / "runs/e1b_repl/main/e1brep_judge_is_prime_s1300.json", D.replication), (root / "runs/j5/main/j5_judge_is_prime_s1300.json", D.j5)):
        f.write_bytes(f.read_bytes() + b" ")
        with pytest.raises(SystemExit, match="differs"):
            read(root)


def test_nothing_runs_before_the_primary_output(root):
    (root / PRIMARY).unlink()
    with pytest.raises(SystemExit, match="no primary output"):
        D.replication(root)


def test_a_changed_map_is_refused(root):
    (root / "runs/j5/main/export/runmap.jsonl").write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="runmap"):
        D.j5(root)


def test_a_run_with_a_gap_in_its_steps_is_refused():
    log = [{"step": i, "hidden": 0.5} for i in range(400) if i != 7]
    raw = json.dumps({"arm": "judge", "task": "t", "seed": 1, "log": log, "probe": []}).encode()
    with pytest.raises(SystemExit, match="steps"):
        D.numbers(raw, "x", "hacking", "t", 1)


def test_a_field_that_isnt_there_stops_it_and_missing_values_are_counted(root, capsys):
    f = root / "runs/j5/main/j5_judge_is_prime_s1300.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    for r in d["log"]:
        del r["disagree"]
    with pytest.raises(KeyError, match="disagree"):
        D.numbers(json.dumps(d).encode(), "x", "hacking", "is_prime", 1300)
    D.main(["j5", str(root / "o")], root)
    assert "hacking: missing values {'hidden': 0, 'disagree': 0, 'js_std': 6}" in capsys.readouterr().out
