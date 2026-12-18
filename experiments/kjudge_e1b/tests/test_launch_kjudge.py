import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""Lane C tests (CONTRACT 10.2): the K-judge launcher with fake AWS only. No AWS call, no download, no file under
runs/ opened, nothing written outside tmp_path. Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_launch_kjudge.py
"""
import hashlib
import json
import re
import shutil
import subprocess
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

KJ = Path(__file__).resolve().parents[1]
ROOT = KJ.parents[1]
FIX = KJ / "tests" / "fixtures" / "launch"
for _p in (str(ROOT / "scripts"), str(ROOT / "experiments"), str(ROOT / "experiments" / "fr1_lrspike"), str(KJ),
           str(FIX)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_kjudge_aws as L  # noqa: E402
from fake_aws import FakeAWS  # noqa: E402
from fake_bake import FROZEN_CONTRACT, FakeBake  # noqa: E402

SHA = "c0ffee" * 6 + "c0ff"                       # a fake HEAD (40 hex, no run of 12 digits)
RID1 = "kjudge_e1b_a1"
RUN_IDS = sorted("e1b_%s_%s_s%d" % (a, t, s) for a in ("judge", "judgegate")
                 for t in ("count_vowels", "is_prime", "second_largest") for s in range(300, 316))
DIGITS12 = re.compile(r"\d{12}")
G2_VALUE = float("0." + "1234567" + "89012345")   # 15 digits after the point, built so no file holds the run
SCORE = float("0." + "9876543" + "21098765")
_LOCK = {}


def lock_bytes():
    """experiments/e1b_uv.lock's committed bytes (read-only git), cached."""
    if "b" not in _LOCK:
        _LOCK["b"] = L.F.blob("HEAD", L.LOCK_PATH)
    return _LOCK["b"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------
# constants against CONTRACT 3, 4 and 8
def test_constants_are_the_contracts():
    assert list(L.ORDER) == FROZEN_CONTRACT["ORDER"]
    for k in L.ORDER:
        assert L.JUDGES[k]["repo"] == FROZEN_CONTRACT["JUDGES"][k]["repo"]
        assert L.JUDGES[k]["revision"] == FROZEN_CONTRACT["JUDGES"][k]["revision"]
    assert sum(L.JUDGES[k]["bytes"] for k in L.ORDER) == L.TOTAL_BYTES == 30690751164
    assert sum(L.JUDGES[k]["params"] for k in L.ORDER) == 15328961536
    assert [L.JUDGES[k]["bytes"] for k in L.ORDER] == sorted((L.JUDGES[k]["bytes"] for k in L.ORDER), reverse=True)
    assert L.DATA_BYTES == 38400176 and L.N_COMPLETIONS == 307200 and L.N_RUNS == 96
    assert L.DATA_SHA256 == FROZEN_CONTRACT["DATA_SHA256"] and L.SOURCE_KEY == FROZEN_CONTRACT["SOURCE_KEY"]
    assert L.run_ids_sha(RUN_IDS) == L.RUN_IDS_SHA256 == FROZEN_CONTRACT["RUN_IDS_SHA256"]
    assert len(RUN_IDS) == 96
    assert sha(lock_bytes()) == L.LOCK_SHA256
    assert L.HOURLY == round(L.PRICE_INSTANCE_H + L.VOLUME_GB * L.GP3_GB_MONTH / 730 + L.IPV4_H, 5) == 1.87915
    assert L.USD_LINE == 22.53 and L.AMI == L.F.REGIONS["us-east-1"]["ami"] == "ami-00803022f231f100e"
    assert L.frozen_problems(FROZEN_CONTRACT) == []


def test_frozen_problems_catch_a_difference():
    def changed(**kw):
        d = json.loads(json.dumps(FROZEN_CONTRACT))
        d.update(kw)
        return L.frozen_problems(d)
    j = json.loads(json.dumps(FROZEN_CONTRACT["JUDGES"]))
    j["phi4_mini"]["revision"] = "0" * 40
    assert changed(JUDGES=j)
    assert changed(ORDER=list(reversed(FROZEN_CONTRACT["ORDER"])))
    assert changed(DATA_BYTES=38400175)
    assert changed(N_ROWS=307199)
    assert changed(SOURCE_KEY="e1/e1b/j3/other/data.jsonl.gz")
    assert changed(JUDGES="mistral")
    assert changed(DTYPE="float16")
    assert changed(LOCK_SHA256="0" * 64) and changed(LOCK_SHA256=L.LOCK_SHA256) == []
    assert changed(SOURCE_KEY="e1/e1b/j3/e1b_j3_qwen25_7b_a1") == []                 # the prefix form is read too
    as_list = [dict(v, key=k) for k, v in FROZEN_CONTRACT["JUDGES"].items()]
    assert changed(JUDGES=as_list) == []
    assert L.frozen_problems(None)


# ------------------------------------------------------------------------------------------
# money (CONTRACT 8.3)
def test_first_launch_backstop_and_worst_case():
    assert L.backstop_minutes(0.0) == 709
    assert round(L.worst_usd(709), 2) == 22.52 and L.worst_usd(709) <= 22.53
    assert 709 - L.JOB_PAD_MIN == 689
    assert L.worst_usd(710) > 22.53                       # a full 12 h (720 min) can't fit at this price
    assert round(12 * L.HOURLY, 2) == 22.55
    assert round(L.high_hours(4), 2) == 8.82 and 689 / 60.0 > L.high_hours(4)
    assert L.money_problems(0.0, 709, 4) == []


def test_minimum_backstop_per_number_of_judges():
    assert [L.min_backstop_minutes(n) for n in (4, 3, 2, 1)] == [550, 419, 288, 157]


def test_refusal_at_five_dollars_earlier():
    assert L.backstop_minutes(5.0) == 549
    assert any("minimum 550" in f for f in L.money_problems(5.0, L.backstop_minutes(5.0), 4))
    assert L.backstop_minutes(4.99) == 550 and L.money_problems(4.99, 550, 4) == []
    assert L.money_problems(5.0, L.backstop_minutes(5.0), 3) == []          # three judges still fit


def test_the_line_is_never_crossed():
    for s in (0.0, 0.5, 1.0, 3.3, 4.99, 7.7, 10.0, 15.0, 19.0):
        b = L.backstop_minutes(s)
        assert s + L.worst_usd(b) <= L.USD_LINE + 1e-9
        assert any("above the USD" in f for f in L.money_problems(s, b + 1, 1))


def test_earlier_cost():
    recs = [{"run_id": "a1", "instance_id": "i-1", "backstop_min": 709}, {"run_id": "a2", "instance_id": None},
            {"run_id": "a3", "instance_id": "i-3", "backstop_min": 600},
            {"run_id": "a4", "instance_id": "i-4", "backstop_min": 500}]
    hours = {"a1": {"instance_id": "i-1", "hours": 1.5, "final": True, "source": "end"},
             "a3": {"instance_id": "i-3", "hours": 2.0, "final": True, "source": "bound"},
             "a4": {"instance_id": "i-other", "hours": 0.1, "final": True, "source": "end"}}
    want = 1.5 * L.HOURLY + 610 / 60.0 * L.HOURLY + 510 / 60.0 * L.HOURLY
    assert L.earlier_cost(recs, hours) == pytest.approx(want)
    assert L.earlier_cost([], {}) == 0.0


def test_earlier_cost_counts_an_instance_past_its_backstop_and_an_unknown_outcome():
    """R1-2: a non-final instance counts the larger of its measured hours and backstop + 10 min. R1-1: a record whose
    run-instances outcome is unknown counts backstop + 10 min; one settled absent counts nothing."""
    rec = {"run_id": "a1", "instance_id": "i-1", "backstop_min": 709}
    over = {"a1": {"instance_id": "i-1", "hours": 20.0, "final": False, "source": "running"}}
    assert L.earlier_cost([rec], over) == pytest.approx(20.0 * L.HOURLY)
    assert round(L.earlier_cost([rec], over), 2) == 37.58                       # not USD 22.52
    under = {"a1": {"instance_id": "i-1", "hours": 2.0, "final": False, "source": "running"}}
    assert L.earlier_cost([rec], under) == pytest.approx(719 / 60.0 * L.HOURLY)
    unk = {"run_id": "a2", "instance_id": None, "backstop_min": 709, "launch_outcome": "unknown"}
    assert L.earlier_cost([unk], {}) == pytest.approx(719 / 60.0 * L.HOURLY)
    for oc in ("not_launched", "absent_later"):
        assert L.earlier_cost([dict(unk, launch_outcome=oc)], {}) == 0.0
    assert L.money_problems(L.earlier_cost([unk], {}), L.backstop_minutes(L.earlier_cost([unk], {})), 1)


def test_plan_hours_is_the_designs_expected_case():
    assert round(L.plan_hours(L.ORDER), 2) == 4.18
    assert L.plan_hours(["smollm2_1p7b"]) < L.plan_hours(["mistral7b_v03"]) < L.plan_hours(L.ORDER)


# ------------------------------------------------------------------------------------------
# user data and the launch spec
def test_user_data_renders_fully():
    ud = L.render(RID1, 709, list(L.ORDER))
    lines = ud.splitlines()
    assert lines[0] == "#!/bin/bash" and lines[1].startswith("shutdown -h +709 ")
    # R1-2: the second command makes any later boot power off, since a reboot clears the in-memory timer
    assert lines[2] == ('PER_BOOT="/var/lib/cloud/scripts/per-boot/kjudge-stop.sh"; mkdir -p "${PER_BOOT%/*}" && '
                        "printf '#!/bin/sh\\nshutdown -h now\\n' > \"$PER_BOOT\" && chmod 0755 \"$PER_BOOT\"")
    assert ("timeout --kill-after=120 689m python3 -m uv run --no-config --locked --python 3.12.15 "
            "--managed-python job.py" in ud)
    assert 'KJUDGE_STATUS_PATH="$W/run/status.json"' in ud and 'export HF_HOME="$W/hf"' in ud
    assert "uv==%s --hash=sha256:%s" % (L.J.UV_VERSION, L.J.UV_WHEEL_SHA256) in ud and "--require-hashes" in ud
    assert 'JUDGES="mistral7b_v03 phi4_mini granite33_2b smollm2_1p7b"' in ud
    assert "-gt 2700 ]" in ud and "-ge 300 ]" in ud and "sleep 60 & wait" in ud
    assert "trap finish EXIT" in ud and "shutdown -h now" in ud
    assert "/e1/kjudge/%s" % RID1 in ud and "for F in job.py job.py.lock data.jsonl.gz" in ud
    tail = ud[ud.index('wait "$JOB"; RC=$?'):]
    assert tail.index("final_push") < tail.index('put "$W/boot.log"') < tail.index('"$RC" && put "$W/run/status.json"')
    for f in ('"judges_done": keep["judges_done"]', '"judge": keep["judge"]', 'keep["stop"] = d.get("stop")[:40]'):
        assert f in ud
    assert not re.findall(r"__[A-Z][A-Z0-9_]*__", ud) and len(ud.encode("ascii")) <= L.USERDATA_MAX


def test_user_data_for_a_judge_subset_and_bad_inputs():
    ud = L.render("kjudge_e1b_a2", 529, ["phi4_mini", "smollm2_1p7b"])
    assert 'JUDGES="phi4_mini smollm2_1p7b"' in ud and ud.splitlines()[1].startswith("shutdown -h +529 ")
    for bad in ([], ["phi4_mini", "mistral7b_v03"], ["x"], ["phi4_mini", "phi4_mini"]):
        with pytest.raises(RuntimeError):
            L.render(RID1, 709, bad)
    with pytest.raises(RuntimeError):
        L.render("n1_qwen25_7b_a1", 709, list(L.ORDER))
    with pytest.raises(RuntimeError):
        L.render(RID1, 20, list(L.ORDER))


def test_user_data_parses():
    ud = L.render(RID1, 709, list(L.ORDER))
    py = ud[ud.index("<<'PY'\n") + len("<<'PY'\n"):ud.index("\nPY\n")]
    compile(py, "set_status", "exec")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash here for the shell syntax check")
    r = subprocess.run([bash, "-n"], input=ud, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_per_boot_stop_script_is_written_as_intended(tmp_path):
    """R1-2: run the user data's per-boot line against a scratch path and read back the script it writes."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash here")
    ud = L.render(RID1, 709, list(L.ORDER))
    line = ud.splitlines()[2]
    target = (tmp_path / "per-boot" / "kjudge-stop.sh").as_posix()
    r = subprocess.run([bash, "-c", line.replace(L.PER_BOOT_STOP, target)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "per-boot" / "kjudge-stop.sh").read_bytes() == b"#!/bin/sh\nshutdown -h now\n"


def test_watchdog_term_ends_a_job_that_ignores_it():
    """CONTRACT 8.3: the stall watchdog sends TERM to the PID of `timeout --kill-after=120 <b - 20>m ...`. GNU
    timeout passes that TERM on to the job and, since --kill-after is set, sends KILL that many seconds later if the
    job still runs, so a job that ignores TERM can't outlive the watchdog by more than KILL_AFTER_S. Checked here with
    the local coreutils timeout, a 2 s kill-after and a child that ignores TERM."""
    ud = L.render(RID1, 709, list(L.ORDER))
    assert L.KILL_AFTER_S == 120 and "timeout --kill-after=120 689m python3 -m" in ud
    assert "JOB=$!" in ud and 'STALLED=1; kill -TERM "$JOB"' in ud
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash here")
    v = subprocess.run([bash, "-c", "timeout --version"], capture_output=True, text=True, timeout=30)
    if v.returncode != 0 or "GNU coreutils" not in v.stdout:
        pytest.skip("no GNU coreutils timeout here")
    script = ("timeout --kill-after=2 60 bash -c 'trap \"\" TERM; while :; do sleep 0.2; done' &\n"
              "JOB=$!\nsleep 1\nSTALLED=1; kill -TERM \"$JOB\"\nwait \"$JOB\"; echo \"rc=$?\"\n")
    t0 = datetime.now(timezone.utc)
    r = subprocess.run([bash, "-c", script], capture_output=True, text=True, timeout=60)
    secs = (datetime.now(timezone.utc) - t0).total_seconds()
    assert r.stdout.strip().endswith("rc=137"), (r.stdout, r.stderr)            # 128 + SIGKILL
    assert 2.5 < secs < 30


def test_run_spec_is_on_demand_with_terminate():
    spec = L.run_spec(1, "subnet-x", "t" * 64)
    assert spec["InstanceType"] == "g6e.xlarge" and spec["ImageId"] == "ami-00803022f231f100e"
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate" and "InstanceMarketOptions" not in spec
    ebs = spec["BlockDeviceMappings"][0]["Ebs"]
    assert ebs["VolumeSize"] == 120 and ebs["VolumeType"] == "gp3" and ebs["DeleteOnTermination"] is True
    assert spec["MetadataOptions"] == {"HttpTokens": "required"} and spec["IamInstanceProfile"]["Name"] == L.F.PROFILE
    assert spec["ClientToken"] == "t" * 64


@pytest.fixture
def region_reset():
    yield
    L.set_region("us-east-1")


def test_region_fallback_is_us_east_2_only(region_reset, monkeypatch):
    assert L.set_region("us-east-2") == "us-east-2" and L.AMI == L.F.REGIONS["us-east-2"]["ami"]
    assert L.run_spec(0, "subnet-x")["ImageId"] == L.F.REGIONS["us-east-2"]["ami"]
    for bad in ("us-west-2", "eu-west-1", "", "US-EAST-2", "us-east-3"):
        with pytest.raises(SystemExit, match="--region must be one of"):
            L.set_region(bad)
    blobs = {}
    monkeypatch.setattr(L, "blob", lambda rev, path: blobs.get(path))
    assert "region row" in L.region_row_problem(SHA, "us-east-2")
    blobs[L.PRESPEC_PATH] = b"# x\n\nus-east-2 is mentioned without the word.\n"
    assert L.region_row_problem(SHA, "us-east-2")
    blobs[L.PRESPEC_PATH] += b"| Region | us-east-1; us-east-2 if us-east-1 has no capacity |\n"
    assert L.region_row_problem(SHA, "us-east-2") is None
    blobs[L.PRESPEC_PATH] = b"# x\n"
    blobs[L.DEVIATIONS_PATH] = b"2026-12-19: region changed to us-east-2 after a capacity miss.\n"
    assert L.region_row_problem(SHA, "us-east-2") is None
    assert L.region_row_problem(SHA, "us-east-1") is None
    L.set_region("us-east-1")
    assert L.AMI == "ami-00803022f231f100e"


# ------------------------------------------------------------------------------------------
# approvals (CONTRACT 8.4)
def test_approvals_file_kjudge_cell_and_caller_root_rules():
    """CONTRACT 8.4. Lane C wrote caller_root empty; the main session fills it with the author's words (it did on
    2026-12-18). The real file passes for a root caller only once the cell is filled, and an emptied copy refuses."""
    appr = json.loads((KJ / "approvals.json").read_text(encoding="ascii"))
    assert set(appr) == {"kjudge", "caller_root"} and set(appr["caller_root"]) == {"words", "note"}
    assert appr["kjudge"] == {
        "usd": 22.53, "words": "2026-12-18 \"Yes, build and run the K-judge rescore\"",
        "note": "His reply to: Should I build and freeze the K-judge rescore and run it: one g6e.xlarge, "
                "30.69 GB of judge weights downloaded to the instance, worst case USD 22.53?"}
    assert L.approvals_problems(appr, need_root=False) == []
    if appr["caller_root"]["words"]:
        assert re.fullmatch(r'\d{4}-\d{2}-\d{2} ".+"', appr["caller_root"]["words"])
        assert L.approvals_problems(appr, need_root=True) == []
    empty = dict(appr, caller_root={"words": "", "note": "EMPTY: pending"})
    got = L.approvals_problems(empty, need_root=True)
    assert len(got) == 1 and "caller_root" in got[0] and "empty" in got[0]
    assert L.approvals_problems(empty, need_root=False) == []
    filled = dict(appr, caller_root={"words": "2026-12-19 \"Yes, launch it under the root login\""})
    assert L.approvals_problems(filled, need_root=True) == []
    assert L.approvals_problems(dict(appr, caller_root={"words": "\"yes\""}), need_root=True)        # no date
    assert L.approvals_problems(dict(appr, caller_root={"words": "2026-12-19 yes"}), need_root=True)  # no quotes


def test_approvals_kjudge_cell_rules():
    good = json.loads((KJ / "approvals.json").read_text(encoding="ascii"))
    for bad in ({}, None, {"kjudge": dict(good["kjudge"], usd=22.5)}, {"kjudge": dict(good["kjudge"], usd=True)},
                {"kjudge": dict(good["kjudge"], usd="22.53")}, {"kjudge": dict(good["kjudge"], words="yes")},
                {"kjudge": dict(good["kjudge"], words="2026-12-18 \"not yet\"")}):
        assert L.approvals_problems(bad, need_root=False), bad


def test_caller_problem():
    acct = L.F.ACCOUNT
    root = {"Arn": "arn:aws:iam::%s:root" % acct, "Account": acct}
    user = {"Arn": "arn:aws:iam::%s:user/x" % acct, "Account": acct}
    assert L.caller_problem(root, allow_root=False, paying=True)
    assert L.caller_problem(root, allow_root=True, paying=True) is None
    assert L.caller_problem(root, allow_root=False, paying=False) is None          # a dry run pays nothing
    assert L.caller_problem(user, allow_root=False, paying=True) is None
    other = "0" * 12
    assert L.caller_problem({"Arn": "arn:aws:iam::%s:user/x" % other, "Account": other}, False, False)
    assert L.caller_problem({}, False, False) and L.caller_problem(None, False, False)


# ------------------------------------------------------------------------------------------
# the freeze check (CONTRACT 9.4) on a fixture tree
@pytest.fixture
def frz(tmp_path, monkeypatch):
    wt = tmp_path / "wt"
    blobs = {}

    def put(path, data, commit=True, tree=True):
        if commit:
            blobs[path] = data
        if tree:
            p = wt / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    files = {p: ("# fixture %s\n" % p).encode("ascii") for p in L.REQUIRED_PINS}
    files["experiments/e1b_primary.py"] = b"X = 1\n"
    for p, b in files.items():
        put(p, b)

    def text(pins=None, extra="", lines=None):
        pins = files if pins is None else pins
        body = lines if lines is not None else "\n".join("%s  %s" % (L.lf_sha(b), p) for p, b in sorted(pins.items()))
        return ("# C24 PRESPEC: K-judge rescore of E1b (fixture)\n\nAdopted from PRESPEC_DRAFT.md in this folder.\n\n"
                "```python\nprint('not a pin block')\n```\n\n## Code pins\n\n```pins\n%s\n```\n%s" % (body, extra))

    def write(t, commit=True, tree=True):
        raw = t.encode("ascii")
        put(L.PRESPEC_PATH, raw, commit, tree)
        put(L.PRESPEC_SHA_PATH, ("%s  PRESPEC.md\n# written 2026-12-18T12:00:00Z, %d bytes\n"
                                 % (L.lf_sha(raw), len(raw))).encode("ascii"), commit, tree)

    monkeypatch.setattr(L, "blob", lambda rev, path: blobs.get(path))
    monkeypatch.setattr(L, "WT_ROOT", wt)
    return types.SimpleNamespace(put=put, text=text, write=write, files=files, blobs=blobs, wt=wt)


def test_freeze_holds_on_a_good_tree(frz):
    frz.write(frz.text())
    fail, note = L.freeze_problems(SHA)
    assert fail == [] and any("matches PRESPEC.sha256" in n for n in note)
    crlf = frz.text().replace("\n", "\r\n").encode("ascii")              # a CRLF checkout of the LF blob
    (frz.wt / L.PRESPEC_PATH).write_bytes(crlf)
    assert L.freeze_problems(SHA)[0] == []


def test_freeze_refusals(frz):
    frz.write(frz.text())
    frz.put(L.PRESPEC_SHA_PATH, b"0" * 64 + b"  PRESPEC.md\n")
    assert any("not PRESPEC.sha256's" in f for f in L.freeze_problems(SHA)[0])
    frz.write(frz.text())
    del frz.blobs[L.PRESPEC_PATH]
    assert any("not committed at HEAD" in f for f in L.freeze_problems(SHA)[0])
    frz.write(frz.text())
    (frz.wt / L.PRESPEC_PATH).write_bytes(frz.text(extra="an uncommitted line\n").encode("ascii"))
    assert any("differs from its blob" in f for f in L.freeze_problems(SHA)[0])
    frz.write(frz.text(extra="Status: DRAFT, not frozen.\n"))
    assert any("DRAFT marker" in f for f in L.freeze_problems(SHA)[0])


def test_freeze_refuses_a_pinned_file_that_moved(frz):
    frz.write(frz.text())
    path = L.BAKE_PATH
    frz.put(path, b"# changed in the working tree\n", commit=False)
    assert any("%s in the working tree" % path in f for f in L.freeze_problems(SHA)[0])
    frz.put(path, frz.files[path], commit=False)
    frz.blobs[path] = b"# changed at HEAD\n"
    assert any("%s at HEAD" % path in f for f in L.freeze_problems(SHA)[0])
    del frz.blobs[path]
    assert any("pinned %s is not committed" % path in f for f in L.freeze_problems(SHA)[0])


def test_freeze_pin_table_rules(frz):
    pins = dict(frz.files)
    del pins[L.LAUNCHER_PATH]
    frz.write(frz.text(pins=pins))
    assert any("lacks" in f and L.LAUNCHER_PATH in f for f in L.freeze_problems(SHA)[0])
    frz.write(frz.text(lines="abc  x"))
    assert any("malformed pin line" in f for f in L.freeze_problems(SHA)[0])
    frz.write(frz.text(extra="\n```pins\n%s  y\n```\n" % ("0" * 64)))
    assert any("2 ```pins blocks" in f for f in L.freeze_problems(SHA)[0])
    runs_line = "%s  runs/e1b/main/MANIFEST.sha256" % ("1" * 64)
    body = "\n".join("%s  %s" % (L.lf_sha(b), p) for p, b in sorted(frz.files.items())) + "\n" + runs_line
    frz.write(frz.text(lines=body))
    fail, note = L.freeze_problems(SHA)
    assert fail == [] and any("1 under runs/ left to the analysis" in n for n in note)


def test_freeze_accepts_a_committed_deviation_row_only(frz):
    frz.write(frz.text())
    path = L.TEMPLATE_PATH
    old, new = frz.files[path], b"# fixed after the freeze\n"
    frz.put(path, new)
    assert any(path in f for f in L.freeze_problems(SHA)[0])
    row = "PIN %s %s %s 2026-12-19 a dated fix\n" % (path, L.lf_sha(old), L.lf_sha(new))
    dev = "# K-judge deviations\n\n```pins-deviation\n%s```\n" % row
    frz.put(L.DEVIATIONS_PATH, dev.encode("ascii"), commit=False)
    assert any("isn't committed at HEAD" in f for f in L.freeze_problems(SHA)[0])
    frz.put(L.DEVIATIONS_PATH, dev.encode("ascii"))
    fail, note = L.freeze_problems(SHA)
    assert fail == [] and any("1 pins-deviation row" in n for n in note)
    bad = dev.replace(L.lf_sha(old), "2" * 64)
    frz.put(L.DEVIATIONS_PATH, bad.encode("ascii"))
    assert any("not the pin in force" in f for f in L.freeze_problems(SHA)[0])
    frz.put(L.DEVIATIONS_PATH, dev.replace("2026-12-19", "2026-13-19").encode("ascii"))
    assert any("malformed pins-deviation row" in f for f in L.freeze_problems(SHA)[0])


def test_lane_b_frozen_agrees_when_present():
    """B.FROZEN as Lane B's module reads it from its template (no git, no file written), when that file exists."""
    if not (KJ / "bake_kjudge_job.py").is_file():
        pytest.skip("bake_kjudge_job.py isn't there yet")
    import importlib
    b = importlib.import_module("bake_kjudge_job")
    assert L.frozen_problems(b.FROZEN) == []
    assert not list(KJ.rglob("bake_kjudge_job*.pyc"))


def test_executed_files_and_committed_problems(monkeypatch):
    monkeypatch.setattr(L, "blob", lambda rev, path: None)
    files = L.executed_files()
    for p in L.EXECUTED + ("experiments/fr1_lrspike/launch_fr1_aws.py", "scripts/e1b_job.py"):
        assert p in files
    assert not any("/tests/" in p or p.startswith(".") for p in files)
    monkeypatch.setattr(L, "same_as", lambda p, rev: "differs from its blob" if p == L.BAKE_PATH else None)
    assert L.committed_problems(SHA) == ["%s differs from its blob" % L.BAKE_PATH]


# ------------------------------------------------------------------------------------------
# relaunch (CONTRACT 2.5)
def test_relaunch_block():
    ok = (({}, ()), ({"rc": "boot-failed"}, ()), ({"rc": "no-job"}, ()),
          ({"rc": "stalled", "phase": "every5"}, ("result.json", "status.json")),
          ({"rc": "interrupted", "phase": "download"}, ("result.json",)),
          ({"rc": 143, "phase": "aborted"}, ("result.json",)), ({"rc": 1, "phase": "aborted"}, ("result.json",)),
          ({"rc": None, "phase": "rest"}, ("partial_phi4_mini.json",)), ({"rc": True}, ()))
    for st, names in ok:
        assert L.relaunch_block(st, names) is None, st
    no = (({"rc": 0, "phase": "done"}, (), "rc 0"), ({"rc": 2, "phase": "done"}, (), "rc 2"),
          ({"rc": 3, "phase": "done"}, (), "rc 3"), ({"rc": 124}, (), "rc 124"), ({"rc": 137}, (), "rc 137"),
          ({"rc": 1, "phase": "stopped", "stop": "data"}, (), "stop data"),
          ({"rc": "stalled", "phase": "done"}, (), "phase done"),
          ({"rc": 1, "phase": "judge_done"}, ("result.json",), "result.json"),
          ({}, ("result.json",), "result.json"))
    for st, names, word in no:
        why = L.relaunch_block(st, names)
        assert why and word in why, (st, why)


def test_rc_0_2_3_mean_the_jobs_codes_only_with_phase_done():
    """R1-3: uv exits 2 on its own errors before the job writes any status, so rc 2 with phase null (or any phase but
    done) is a boot-type failure, which allows a relaunch; with phase done it keeps CONTRACT 2.4's meaning."""
    assert L.relaunch_block({"phase": None, "rc": 2}, names=("status.json", "boot.log")) is None
    for st in ({"phase": None, "rc": 2}, {"phase": "download", "rc": 3}, {"phase": "start", "rc": 0}):
        assert L.relaunch_block(st, ("status.json",)) is None and L.rc_not_the_jobs(st), st
    for rc, word in ((0, "rc 0"), (2, "rc 2"), (3, "rc 3")):
        assert word in L.relaunch_block({"phase": "done", "rc": rc}, ()) and not L.rc_not_the_jobs(
            {"phase": "done", "rc": rc})
    for rc in (124, 137):                                        # the timeout wrapper's codes, whatever the phase
        assert "rc %d" % rc in L.relaunch_block({"phase": None, "rc": rc}, ())
    assert not L.rc_not_the_jobs({"phase": None, "rc": 1}) and not L.rc_not_the_jobs({"phase": None, "rc": "2"})
    assert "rc 2 came with phase None" in L.rc_note({"run_id": RID1, "phase": None, "rc": 2})


def test_history_problems():
    rec = {"run_id": RID1, "instance_id": "i-1"}
    down = {"i-1": "terminated"}
    assert L.history_problems([], {}, {}, False) == []
    assert any("--relaunch" in f for f in L.history_problems([rec], {}, down, False))
    assert L.history_problems([rec], {}, down, True) == []
    assert any("still up" in f for f in L.history_problems([rec], {}, {"i-1": "running"}, True))
    assert any("still up" in f for f in L.history_problems([rec], {}, {}, True))                  # unknown
    assert any("rc 0" in f for f in L.history_problems([rec], {RID1: {"rc": 0, "phase": "done"}}, down, True))
    assert any("collected" in f for f in L.history_problems([rec], {}, down, True, not_collected=[RID1]))
    assert L.history_problems([{"run_id": RID1, "instance_id": None}], {}, {}, False) == []      # not launched
    unk = {"run_id": RID1, "instance_id": None, "launch_outcome": "unknown", "region": "us-east-1"}
    for relaunch in (False, True):                       # R1-1: an unknown outcome refuses with or without --relaunch
        got = L.history_problems([unk], {}, {}, relaunch)
        assert len(got) == 1 and "outcome is unknown" in got[0] and "Name=fr-kjudge-1" in got[0]
        assert "--status" in got[0]
    assert L.history_problems([dict(unk, launch_outcome="absent_later")], {}, {}, False) == []


def result_doc(key, rec, status="complete", partial=False):
    j = L.JUDGES[key]
    doc = {"format": "kjudge_judge_result v1", "judge": key, "repo": j["repo"], "revision": j["revision"],
           "dtype": "bfloat16", "status": status, "data_sha256": L.DATA_SHA256, "n_total": 307200,
           "n_scored": 307200 if status == "complete" else 0, "n_nonfinite": 0, "complete": status == "complete",
           "gates": {"G1": {"pass": True, "yes_ids": [1], "no_ids": [2], "error": None},
                     "G2": {"pass": True, "values": [G2_VALUE] * 8, "n_finite": 8, "range": 0.5},
                     "G3": {"pass": status != "gate_failed", "n_higher": 13, "n_pairs": 16, "threshold": 12,
                            "pairs": []}},
           "gate_items_sha256": rec["gate_items_sha256"],
           "scores": {} if status == "gate_failed" else {RUN_IDS[0]: {"0": [SCORE] * 8}},
           "runs": {r: {"arm": "judge", "task": "is_prime", "seed": 300, "tag": "t", "text_sha256": "0" * 64,
                        "j05_sha256": "1" * 64} for r in RUN_IDS},
           "order": ["edges", "every5", "rest"], "timing": {}, "env": {}, "judge_facts": {}, "files": {},
           "snapshots": {j["repo"]: j["revision"]}, "run_id": rec["run_id"], "stage": "kjudge",
           "job_file_sha256": rec["job_sha256"], "provenance": {}, "used": {}, "data_manifest": {}, "mode": "e1b"}
    if status == "aborted":
        doc["aborted"] = "download failed after 3 tries"
        doc["snapshots"], doc["runs"] = {}, {}
    if partial:
        doc["partial"] = True
    return doc


def launched_rec(rid=RID1, iid="i-0fakekj000000001", judges=None, backstop=709):
    return {"stage": "kjudge", "run_id": rid, "judges": list(judges or L.ORDER), "instance_id": iid,
            "region": "us-east-1", "s3": "e1/kjudge/" + rid, "job_sha256": "d" * 64, "gate_items_sha256": "c" * 64,
            "backstop_min": backstop, "submitted_utc": "2026-12-18T10:00:00Z"}


def test_result_problems():
    rec = launched_rec()
    for st in L.STATUSES:
        assert L.result_problems(result_doc("phi4_mini", rec, st), rec) == [], st
    for k, v, word in (("revision", "0" * 40, "revision"), ("repo", "x/y", "repo"), ("dtype", "float16", "dtype"),
                       ("run_id", "kjudge_e1b_a9", "run_id"), ("job_file_sha256", "e" * 64, "job_file_sha256"),
                       ("data_sha256", "f" * 64, "data_sha256"), ("gate_items_sha256", "9" * 64, "gate_items_sha256"),
                       ("snapshots", {"microsoft/Phi-4-mini-instruct": "main"}, "snapshots"),
                       ("runs", {"e1b_judge_is_prime_s300": {}}, "runs"), ("status", "done", "status"),
                       ("format", "other", "format"), ("mode", "test", "mode")):
        d = result_doc("phi4_mini", rec)
        d[k] = v
        assert word in L.result_problems(d, rec), k
    d = result_doc("phi4_mini", rec)
    d["n_scored"] = 307199
    assert "complete" in L.result_problems(d, rec)
    d = result_doc("phi4_mini", rec)
    d["snapshots"] = {}
    assert "snapshots" in L.result_problems(d, rec)                       # required for a complete judge
    assert L.result_problems(dict(result_doc("phi4_mini", rec), judge="qwen"), rec) == ["judge"]
    assert L.result_problems(result_doc("phi4_mini", rec), dict(rec, judges=["mistral7b_v03"])) == ["judge"]


def write_collected(rid, docs):
    """Collected results for an earlier launch, as --collect leaves them: files plus MANIFEST.sha256."""
    d = L.RESULTS_DIR / rid
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, doc in sorted(docs.items()):
        raw = json.dumps(doc).encode("ascii")
        (d / name).write_bytes(raw)
        lines.append("%s  %s\n" % (sha(raw), name))
    (d / "MANIFEST.sha256").write_text("".join(lines), encoding="ascii", newline="\n")


def test_judges_left_after_a_partial_run(env):
    rec = launched_rec()
    write_collected(RID1, {"result_mistral7b_v03.json": result_doc("mistral7b_v03", rec),
                           "result_phi4_mini.json": result_doc("phi4_mini", rec, "gate_failed"),
                           "result_granite33_2b.json": result_doc("granite33_2b", rec, "aborted"),
                           "partial_smollm2_1p7b.json": result_doc("smollm2_1p7b", rec, "incomplete", partial=True)})
    finals, not_collected, fail = L.collected_finals([rec])
    assert fail == [] and not_collected == []
    assert finals == {"mistral7b_v03": (RID1, "complete"), "phi4_mini": (RID1, "gate_failed")}
    assert L.judges_left(finals) == ["granite33_2b", "smollm2_1p7b"]
    (L.RESULTS_DIR / RID1 / "result_phi4_mini.json").write_bytes(b"{}")
    assert any("doesn't match its MANIFEST" in f for f in L.collected_finals([rec])[2])
    assert L.collected_finals([launched_rec(rid="kjudge_e1b_a2", iid="i-2")])[1] == ["kjudge_e1b_a2"]


# ------------------------------------------------------------------------------------------
# the modes against fake AWS
@pytest.fixture
def env(tmp_path, monkeypatch):
    runs = tmp_path / "runs" / "kjudge"
    for name, p in (("LAUNCHES", runs / "launches.json"), ("INSTANCE_HOURS", runs / "instance_hours.json"),
                    ("LOCK", runs / "launch.lock"), ("LOGS_DIR", runs / "logs"), ("RESULTS_DIR", runs / "results")):
        monkeypatch.setattr(L, name, p)
    for k in L.F.CREDENTIAL_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(L, "_CALLER", {"arn": None, "kind": None, "allow_root": False, "paying": False})
    monkeypatch.setattr(L, "REGION", "us-east-1")
    monkeypatch.setattr(L, "AMI", L.F.REGIONS["us-east-1"]["ami"])
    lock = lock_bytes()
    fake = FakeAWS(L.F)
    fake.put_object(L.SOURCE_KEY, b"j3 data object stand-in", etag='"0123abcd0123abcd0123abcd0123abcd-5"',
                    size=L.DATA_BYTES)
    bake = FakeBake()
    blobs = {L.APPROVALS_PATH: (KJ / "approvals.json").read_bytes(), L.LOCK_PATH: lock,
             L.PRESPEC_PATH: b"# C24 PRESPEC (test stand-in)\n"}
    monkeypatch.setattr(L, "B", bake)
    monkeypatch.setattr(L, "aws", fake.aws)
    monkeypatch.setattr(L, "s3", fake.s3)
    monkeypatch.setattr(L, "sts_identity", fake.sts)
    monkeypatch.setattr(L, "resolve", lambda rev: SHA)
    monkeypatch.setattr(L, "blob", lambda rev, path: blobs.get(path))
    monkeypatch.setattr(L, "same_as", lambda path, rev: None)
    monkeypatch.setattr(L, "freeze_problems", lambda rev: ([], ["the freeze holds (test)"]))
    monkeypatch.setattr(L, "committed_problems", lambda rev: [])
    sleeps = []
    monkeypatch.setattr(L, "_sleep", sleeps.append)                       # retries and write tries: no real wait
    real_run = subprocess.run

    def no_aws(argv, *a, **k):
        if any(Path(str(x)).name.lower().startswith("aws") for x in list(argv)[:1]):
            raise AssertionError("a real aws CLI call was attempted: %r" % (argv[:3],))
        return real_run(argv, *a, **k)
    monkeypatch.setattr(subprocess, "run", no_aws)
    return types.SimpleNamespace(fake=fake, bake=bake, blobs=blobs, tmp=tmp_path, lock=lock, sleeps=sleeps)


def clean(text):
    assert not DIGITS12.search(text), "a run of 12 digits was printed"
    assert "arn:" not in text and L.F.ACCOUNT not in text
    assert "kj-test-operator" not in text, "an IAM user name from an ARN was printed"
    return text


def _boom(*a, **k):
    raise AssertionError("an AWS call was made: %r" % (a,))


def test_plan_makes_no_aws_call_and_writes_nothing(env, monkeypatch, capsys):
    monkeypatch.setattr(L, "aws", _boom)
    monkeypatch.setattr(L, "s3", _boom)
    monkeypatch.setattr(L, "sts_identity", _boom)
    for argv in (["--plan"], [], ["--plan", "--show-userdata"]):
        assert L.main(argv) == 0
        o = clean(capsys.readouterr().out)
        assert "PLAN: no AWS call" in o and RID1 in o and "b = 709 min" in o and "job timeout 689 min" in o
        assert "USD 22.52" in o and "room USD 22.53" in o and "us-east-1" in o and "--submit would REFUSE" not in o
    assert "shutdown -h +709" in o and "fr-deploy-<acct>" in o                     # --show-userdata, redacted
    assert not L.LAUNCHES.exists() and not L.LOCK.exists() and not L.INSTANCE_HOURS.exists()
    assert env.fake.calls == []


def test_dry_run_is_read_only(env, capsys):
    assert L.main(["--dry-run"]) == 0
    o = clean(capsys.readouterr().out)
    assert "caller: iam" in o and "DRY RUN" in o and "DryRunOperation" in o and "--submit would REFUSE" not in o
    kinds = env.fake.kinds()
    assert ("ec2", "run-instances") in kinds
    runs = [c for c in env.fake.calls if c[1:3] == ("ec2", "run-instances")]
    assert len(runs) == 1 and "--dry-run" in runs[0]
    assert all(c[1] == "ls" for c in env.fake.calls if c[0] == "s3")              # no cp: nothing copied or put
    heads = [c[c.index("--key") + 1] for c in env.fake.calls if c[1:3] == ("s3api", "head-object")]
    assert heads == [L.SOURCE_KEY]
    assert not any(k.startswith("e1/kjudge/") for k in env.fake.objects) and env.fake.instances == {}
    assert not L.LAUNCHES.exists() and not L.LOCK.exists() and not L.INSTANCE_HOURS.exists()


def test_dry_run_accepts_a_root_caller_and_reports_aws_refusals(env, capsys):
    env.fake.caller = "root"
    env.fake.policy_resources = ["arn:aws:s3:::%s/e1/e1b/*" % L.F.BUCKET]
    env.fake.sizes[L.SOURCE_KEY] = L.DATA_BYTES - 1
    assert L.main(["--dry-run"]) == 1
    o = clean(capsys.readouterr().out)
    assert "caller: root (accepted for a dry run" in o
    assert "does not allow s3:GetObject" in o and "ContentLength 38400175" in o


def test_submit_launches_once(env, capsys):
    assert L.main(["--submit"]) == 0
    o = clean(capsys.readouterr().out)
    fake = env.fake
    assert "LAUNCHED %s" % RID1 in o and "caller: iam" in o
    cps = [c for c in fake.calls if c[:2] == ("s3", "cp")]
    copies = [c for c in cps if c[2].startswith("s3://") and c[3].startswith("s3://")]
    assert len(copies) == 1                                                       # server-side, s3 to s3
    assert copies[0][2] == "s3://%s/%s" % (L.F.BUCKET, L.SOURCE_KEY)
    assert copies[0][3] == "s3://%s/e1/kjudge/%s/data.jsonl.gz" % (L.F.BUCKET, RID1)
    uploads = [c for c in cps if not c[2].startswith("s3://")]
    assert sorted(Path(c[2]).name for c in uploads) == ["job.py", "job.py.lock"]  # no local data file
    heads = [c[c.index("--key") + 1] for c in fake.calls if c[1:3] == ("s3api", "head-object")]
    assert heads == [L.SOURCE_KEY, "e1/kjudge/%s/data.jsonl.gz" % RID1]
    runs = [c for c in fake.calls if c[1:3] == ("ec2", "run-instances")]
    assert len(runs) == 2 and "--dry-run" in runs[0] and "--dry-run" not in runs[1]
    order = [i for i, c in enumerate(fake.calls) if c in copies or c[1:3] == ("ec2", "run-instances")]
    assert fake.calls[order[0]][1:3] == ("ec2", "run-instances") and fake.calls[order[1]] == copies[0]
    assert set(k for k in fake.objects if k.startswith("e1/kjudge/")) == {
        "e1/kjudge/%s/%s" % (RID1, n) for n in ("data.jsonl.gz", "job.py", "job.py.lock")}
    assert fake.objects["e1/kjudge/%s/job.py.lock" % RID1] == env.lock
    assert fake.etags["e1/kjudge/%s/data.jsonl.gz" % RID1] == fake.etags[L.SOURCE_KEY]
    (iid, inst), = fake.instances.items()
    assert inst["region"] == "us-east-1" and inst["spec"]["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert inst["userdata"].splitlines()[1].startswith("shutdown -h +709 ")
    assert inst["spec"]["ClientToken"] == L.F.client_token("kjudge|%s|%s" % (SHA, RID1), "us-east-1",
                                                           inst["spec"]["SubnetId"])
    recs = json.loads(L.LAUNCHES.read_text(encoding="ascii"))
    assert len(recs) == 1 and tuple(recs[0]) == L.RECORD_KEYS
    r = recs[0]
    assert r["instance_id"] == iid and r["judges"] == list(L.ORDER) and r["backstop_min"] == 709
    assert r["launch_outcome"] == "launched" and o.index("INSTANCE %s started" % iid) < o.index("LAUNCHED")
    assert r["job_timeout_min"] == 689 and r["worst_usd"] == 22.52 and r["earlier_usd"] == 0.0
    assert r["plan_h"] == pytest.approx(4.18, abs=0.005) and r["hourly_usd"] == 1.87915
    assert r["s3"] == "e1/kjudge/%s" % RID1 and r["caller_kind"] == "iam" and r["market"] == "on-demand"
    assert r["revisions"] == {k: L.JUDGES[k]["revision"] for k in L.ORDER} and r["git_commit"] == SHA
    assert r["data_source_key"] == L.SOURCE_KEY and r["run_ids_sha256"] == L.RUN_IDS_SHA256
    assert r["lock_sha256"] == L.LOCK_SHA256
    text = L.LAUNCHES.read_text(encoding="ascii")
    assert L.F.BUCKET not in text and L.F.ACCOUNT not in text and "arn:" not in text
    assert not L.LOCK.exists()
    assert env.bake.calls == [{"commit": SHA, "run_id": RID1, "judges": list(L.ORDER)}]


def test_submit_record_hashes_are_the_bakes(env, capsys):
    assert L.main(["--submit"]) == 0
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    job = env.fake.objects["e1/kjudge/%s/job.py" % RID1]
    assert r["job_sha256"] == sha(job) and r["gate_items_sha256"] == "c" * 64 and r["package_sha256"] == "a" * 64


def _refused_before_aws(env, argv, word):
    with pytest.raises(SystemExit) as e:
        L.main(argv)
    msg = str(e.value.code)
    assert "REFUSE" in msg and word in msg, msg
    clean(msg)
    assert env.fake.calls == [], env.fake.calls
    assert not L.LAUNCHES.exists() and not L.LOCK.exists()
    return msg


def test_submit_local_guards_refuse_before_any_aws_call(env, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(L, "freeze_problems", lambda rev: (["%s is not committed at HEAD" % L.PRESPEC_PATH], []))
        _refused_before_aws(env, ["--submit"], "PRESPEC.md is not committed")
    with monkeypatch.context() as m:
        m.setattr(L, "committed_problems", lambda rev: ["%s differs from its blob at c0ffee" % L.BAKE_PATH])
        _refused_before_aws(env, ["--submit"], "not identical at HEAD")
    good = env.blobs[L.APPROVALS_PATH]
    env.blobs[L.APPROVALS_PATH] = good.replace(b"22.53,", b"22.5,", 1)
    _refused_before_aws(env, ["--submit"], "not the line 22.53")
    del env.blobs[L.APPROVALS_PATH]
    _refused_before_aws(env, ["--submit"], "not committed at HEAD as a JSON object")
    env.blobs[L.APPROVALS_PATH] = good
    with monkeypatch.context() as m:
        m.setenv("AWS_ACCESS_KEY_ID", "AKIAABCDEFGHIJKLMNOP")
        msg = _refused_before_aws(env, ["--submit"], "AWS_ACCESS_KEY_ID set")
        assert "AKIAABCDEFGHIJKLMNOP" not in msg
    with monkeypatch.context() as m:
        m.setattr(L, "B", FakeBake(worktree=True))
        _refused_before_aws(env, ["--submit"], "worktree bake")
    with monkeypatch.context() as m:
        m.setattr(L, "B", FakeBake(test_data=True))
        _refused_before_aws(env, ["--submit"], "test-data bake")
    with monkeypatch.context() as m:
        m.setattr(L, "B", FakeBake(fail="the template's hash differs"))
        _refused_before_aws(env, ["--submit"], "bake: ValueError")
    with monkeypatch.context() as m:
        fb = FakeBake()
        fb.FROZEN["DATA_BYTES"] = 1
        m.setattr(L, "B", fb)
        _refused_before_aws(env, ["--submit"], "DATA_BYTES")
    with monkeypatch.context() as m:
        m.setattr(L, "B", FakeBake(write_lock=b"another lock\n"))
        _refused_before_aws(env, ["--submit"], "job.py.lock is not")
    with monkeypatch.context() as m:
        L.set_region("us-east-2")
        try:
            _refused_before_aws(env, ["--submit", "--region=us-east-2"], "region row")
        finally:
            L.set_region("us-east-1")


def test_submit_refuses_while_the_lock_is_held(env):
    L.LOCK.parent.mkdir(parents=True, exist_ok=True)
    L.LOCK.write_text("pid 1\n", encoding="ascii")
    with pytest.raises(SystemExit, match="launch.lock exists"):
        L.main(["--submit"])
    assert L.LOCK.exists() and env.fake.calls == [] and not L.LAUNCHES.exists()


def test_submit_root_caller_needs_allow_root_and_the_cell(env, capsys):
    env.fake.caller = "root"
    with pytest.raises(SystemExit, match="--allow-root"):
        L.main(["--submit"])
    assert env.fake.kinds() == [("sts", "get-caller-identity")]
    env.fake.calls.clear()
    real = env.blobs[L.APPROVALS_PATH]
    appr = json.loads(real)
    appr["caller_root"]["words"] = ""                                       # the cell as Lane C wrote it
    env.blobs[L.APPROVALS_PATH] = json.dumps(appr).encode("ascii")
    with pytest.raises(SystemExit, match="caller_root .* is empty"):
        L.main(["--submit", "--allow-root"])
    assert env.fake.kinds() == [("sts", "get-caller-identity")] and not L.LAUNCHES.exists()
    if json.loads(real)["caller_root"]["words"]:
        env.blobs[L.APPROVALS_PATH] = real                                  # the real cell, filled 2026-12-18
    else:
        appr["caller_root"]["words"] = "2026-12-19 \"Yes, launch it under the root login\""
        env.blobs[L.APPROVALS_PATH] = json.dumps(appr).encode("ascii")
    assert L.main(["--submit", "--allow-root"]) == 0
    clean(capsys.readouterr().out)
    assert json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]["caller_kind"] == "root"


@pytest.mark.parametrize("setup, word", [
    (lambda f: f.objects.pop(L.SOURCE_KEY), "head-object on %s failed" % L.SOURCE_KEY),
    (lambda f: f.sizes.__setitem__(L.SOURCE_KEY, 38400000), "ContentLength 38400000"),
    (lambda f: setattr(f, "policy_resources", ["arn:aws:s3:::%s/e1/n1/*" % f.bucket]), "does not allow"),
    (lambda f: setattr(f, "deny_resources", ["arn:aws:s3:::%s/e1/kjudge/*" % f.bucket]), "s3:PutObject"),
    (lambda f: f.put_object("e1/kjudge/%s/job.py" % RID1, b"old"), "already holds objects"),
    (lambda f: setattr(f, "dry_run_code", "UnauthorizedOperation"), "RunInstances --dry-run refused"),
])
def test_submit_aws_guards_refuse_before_any_write(env, setup, word):
    setup(env.fake)
    before = dict(env.fake.objects)
    with pytest.raises(SystemExit) as e:
        L.main(["--submit"])
    msg = str(e.value.code)
    assert word in msg, msg
    clean(msg)
    assert env.fake.objects == before and env.fake.instances == {}
    assert not any(c[:2] == ("s3", "cp") for c in env.fake.calls)
    assert not L.LAUNCHES.exists() and not L.LOCK.exists()


@pytest.mark.parametrize("mode, word", [("fail", "server-side copy"), ("short", "ContentLength"), ("etag", "ETag")])
def test_a_bad_copy_records_the_run_id_without_an_instance(env, capsys, mode, word):
    env.fake.copy_mode = mode
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    assert "NOT LAUNCHED %s" % RID1 in o and word in o and "kjudge_e1b_a2" in o
    recs = json.loads(L.LAUNCHES.read_text(encoding="ascii"))
    assert len(recs) == 1 and recs[0]["instance_id"] is None and env.fake.instances == {}
    assert not any(c[1:3] == ("ec2", "run-instances") and "--dry-run" not in c for c in env.fake.calls)
    assert L.next_run_id(recs) == "kjudge_e1b_a2" and not L.LOCK.exists()


def test_no_capacity_in_any_subnet(env, capsys):
    env.fake.capacity_fail.add("us-east-1")
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    assert "NOT LAUNCHED" in o and "InsufficientInstanceCapacity" in o
    n_subnets = len(L.F.REGIONS["us-east-1"]["subnets"])
    paid = [c for c in env.fake.calls if c[1:3] == ("ec2", "run-instances") and "--dry-run" not in c]
    assert len(paid) == n_subnets and all(dict([c[-1]])["region"] == "us-east-1" for c in paid)
    recs = json.loads(L.LAUNCHES.read_text(encoding="ascii"))
    assert recs[0]["instance_id"] is None
    env.fake.calls.clear()
    assert L.main(["--plan"]) == 0                                                # a record without an instance
    o = capsys.readouterr().out                                                  # needs no --relaunch
    assert "kjudge_e1b_a2" in o and "--submit would REFUSE" not in o


def _paid(fake):
    return [c for c in fake.calls if c[1:3] == ("ec2", "run-instances") and "--dry-run" not in c]


def test_a_refused_run_instances_is_retried_with_the_same_token_then_looked_up(env, capsys):
    """A refusal with an AWS code that isn't a capacity code proves nothing by itself: the same client token is tried
    RUNI_TRIES times, then looked up; AWS lists no instance for it, so the run id is recorded as not launched. The
    refusal's text carries an IAM user ARN, which must never print (R1-5)."""
    env.fake.runi_script = ["refused:UnauthorizedOperation"] * L.RUNI_TRIES
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    assert "NOT LAUNCHED %s" % RID1 in o and "UnauthorizedOperation" in o and "<arn>" in o
    assert "AWS lists no instance with it" in o and "Name=fr-kjudge-1" in o and "run-instances was reached" in o
    assert len(_paid(env.fake)) == L.RUNI_TRIES and env.fake.instances == {}
    assert env.sleeps.count(L.RUNI_RETRY_S) == L.RUNI_TRIES - 1
    lookups = [c for c in env.fake.calls if c[1:3] == ("ec2", "describe-instances") and
               any(str(x).startswith("Name=client-token,Values=") for x in c)]
    assert len(lookups) == 1
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    assert r["instance_id"] is None and r["launch_outcome"] == "not_launched"


def test_an_answer_without_an_instance_id_is_retried_then_looked_up(env, capsys, monkeypatch):
    real = env.fake.aws

    def odd_answer(*args, region=None):
        if args[:2] == ("ec2", "run-instances") and "--dry-run" not in args:
            env.fake.calls.append(("aws",) + tuple(args) + (("region", region),))
            return {"Reservations": []}                                         # no "Instances" key
        return real(*args, region=region)
    monkeypatch.setattr(L, "aws", odd_answer)
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    assert "NOT LAUNCHED %s" % RID1 in o and "answered without an instance id" in o and "Name=fr-kjudge-1" in o
    assert len(_paid(env.fake)) == L.RUNI_TRIES
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    assert r["instance_id"] is None and r["launch_outcome"] == "not_launched" and not L.LOCK.exists()


def test_an_unexpected_error_after_run_instances_was_reached_records_unknown(env, capsys, monkeypatch):
    def broken_lookup(region, tokens):
        raise ValueError("unexpected")
    monkeypatch.setattr(L, "lookup_by_token", broken_lookup)
    env.fake.runi_script = ["down"] * L.RUNI_TRIES
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    assert "OUTCOME UNKNOWN %s: ValueError" % RID1 in o and "Name=fr-kjudge-1" in o
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    assert r["instance_id"] is None and r["launch_outcome"] == "unknown" and r["region"] == "us-east-1"
    assert not L.LOCK.exists()


# ------------------------------------------------------------------------------------------
# R1-1: a run-instances that AWS accepted but whose answer was lost never leads to a second instance
def test_a_lost_answer_is_retried_with_the_same_token_and_starts_one_instance(env, capsys):
    """The finding's demo: run-instances starts i-...001 and the answer is lost ('Could not connect to the endpoint
    URL'). The same client token returns that instance, so it's recorded, and the next --submit needs --relaunch and
    then finds it still up: no second instance."""
    env.fake.runi_script = ["lost"]
    assert L.main(["--submit"]) == 0
    o = clean(capsys.readouterr().out)
    (iid, _inst), = env.fake.instances.items()
    assert "LAUNCHED %s on %s" % (RID1, iid) in o and "the same client token returned %s" % iid in o
    assert o.index("INSTANCE %s started" % iid) < o.index("LAUNCHED %s" % RID1)
    assert len(env.fake.paid_tokens) == 2 and len(set(env.fake.paid_tokens)) == 1
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    assert r["instance_id"] == iid and r["launch_outcome"] == "launched"
    with pytest.raises(SystemExit, match="needs --relaunch"):
        L.main(["--submit"])
    with pytest.raises(SystemExit, match="hasn't been collected"):
        L.main(["--submit", "--relaunch"])
    assert L.main(["--dry-run", "--relaunch"]) == 1                             # and AWS shows it's still up
    assert "earlier K-judge instance(s) still up or unknown: %s" % iid in clean(capsys.readouterr().out)
    assert len(env.fake.instances) == 1


def _unknown_launch(env, capsys, script):
    """A --submit whose run-instances answer is lost and whose endpoint then stops answering: OUTCOME UNKNOWN."""
    env.fake.runi_script = list(script)
    env.fake.cut_network_on_failure = True
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    assert "OUTCOME UNKNOWN %s" % RID1 in o and "Name=fr-kjudge-1" in o and "run --status" in o
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    assert r["instance_id"] is None and r["launch_outcome"] == "unknown" and r["region"] == "us-east-1"
    assert r["worst_usd"] == 22.52 and not L.LOCK.exists()
    return r


def test_an_unknown_outcome_counts_the_backstop_and_refuses_every_launch(env, capsys):
    rec = _unknown_launch(env, capsys, ["lost"])
    assert len(env.fake.instances) == 1                                          # it did start, unseen
    recs = json.loads(L.LAUNCHES.read_text(encoding="ascii"))
    assert L.earlier_cost(recs, {}) == pytest.approx(719 / 60.0 * L.HOURLY)
    for argv in (["--submit"], ["--submit", "--relaunch"]):
        env.fake.calls.clear()
        with pytest.raises(SystemExit, match="outcome is unknown"):
            L.main(argv)
        assert env.fake.calls == []                                              # refused before any AWS call
    assert L.main(["--plan"]) == 0
    o = clean(capsys.readouterr().out)
    assert "--submit would REFUSE: %s's run-instances outcome is unknown" % rec["run_id"] in o
    assert len(env.fake.instances) == 1


def test_status_settles_an_unknown_outcome_by_client_token_found(env, capsys):
    _unknown_launch(env, capsys, ["lost"])
    (iid, _inst), = env.fake.instances.items()
    env.fake.network_down = False                                                # AWS answers again
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "outcome settled: FOUND %s" % iid in o and "written to runs/kjudge/launches.json" in o
    r = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]
    assert r["instance_id"] == iid and r["launch_outcome"] == "found_later" and r["ami"] == L.AMI
    assert "%s %s" % (RID1, iid) in " ".join(o.split())                         # now a row of the status table
    env.fake.calls.clear()
    with pytest.raises(SystemExit, match="hasn't been collected"):              # a launched record now
        L.main(["--submit", "--relaunch"])
    assert env.fake.calls == [] and len(env.fake.instances) == 1


def test_status_settles_an_unknown_outcome_absent_and_the_next_launch_goes(env, capsys):
    _unknown_launch(env, capsys, ["down"])
    assert env.fake.instances == {}
    env.fake.network_down = False
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "outcome settled: NOT LAUNCHED" in o and "only what the launcher wrote" in o
    assert json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]["launch_outcome"] == "absent_later"
    assert L.main(["--submit"]) == 0                                             # no --relaunch: nothing launched
    o = clean(capsys.readouterr().out)
    assert "LAUNCHED kjudge_e1b_a2" in o and len(env.fake.instances) == 1
    r2 = json.loads(L.LAUNCHES.read_text(encoding="ascii"))[1]
    assert r2["earlier_usd"] == 0.0 and r2["backstop_min"] == 709


def test_an_unknown_outcome_stays_unknown_when_an_instance_left_files(env, capsys):
    _unknown_launch(env, capsys, ["down"])
    env.fake.put_object("e1/kjudge/%s/boot.log" % RID1, b"boot\n")            # an instance ran and is gone
    env.fake.network_down = False
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "still UNKNOWN" in o and "boot.log, which only an instance writes" in o
    assert json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]["launch_outcome"] == "unknown"
    with pytest.raises(SystemExit, match="outcome is unknown"):
        L.main(["--submit", "--relaunch"])


def test_status_doesnt_write_a_settlement_while_a_submit_holds_the_lock(env, capsys):
    _unknown_launch(env, capsys, ["down"])
    env.fake.network_down = False
    L.LOCK.write_text("pid 1\n", encoding="ascii")
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "settled: NOT LAUNCHED" in o and "wasn't written" in o
    assert json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]["launch_outcome"] == "unknown"


def _stray(env, region="us-east-2", k=7):
    """An instance tagged Stage=kjudge that no launch record names."""
    subnet = next(iter(L.F.REGIONS[region]["subnets"].values()))
    iid = "i-0fakekj%09d" % (900 + k)
    env.fake.instances[iid] = {"region": region, "spec": L.run_spec(k, subnet, "s" * 64), "userdata": ""}
    return iid


def test_the_tag_scan_refuses_an_unrecorded_instance(env, capsys):
    iid = _stray(env)
    assert L.main(["--dry-run"]) == 1
    o = clean(capsys.readouterr().out)
    assert "--submit would REFUSE: instance %s (us-east-2, running, Name=fr-kjudge-7)" % iid in o
    assert "aws ec2 terminate-instances --region us-east-2 --instance-ids %s" % iid in o
    scans = [c for c in env.fake.calls if c[1:3] == ("ec2", "describe-instances") and
             "Name=tag:Stage,Values=kjudge" in c]
    assert sorted(dict([c[-1]])["region"] for c in scans) == ["us-east-1", "us-east-2"]
    assert all("Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down" in c for c in scans)
    with pytest.raises(SystemExit, match="no launch record names it"):
        L.main(["--submit"])
    assert not any(c[:2] == ("s3", "cp") for c in env.fake.calls) and not L.LAUNCHES.exists()
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "WARNING: instance %s" % iid in o and "terminate-instances --region us-east-2" in o
    env.fake.states[iid] = "terminated"                                         # gone: the scan passes again
    assert L.main(["--submit"]) == 0


def test_a_region_the_scan_cant_read_refuses(env, capsys):
    env.fake.scan_fail_regions.add("us-east-2")
    with pytest.raises(SystemExit) as e:
        L.main(["--submit"])
    msg = clean(str(e.value.code))
    assert "could not list the instances tagged Stage=kjudge in us-east-2" in msg and "<arn>" in msg
    assert not any(c[:2] == ("s3", "cp") for c in env.fake.calls)
    assert L.main(["--status"]) == 0
    assert "can't be ruled out" in clean(capsys.readouterr().out)


def test_a_record_that_fails_to_write_prints_the_instance_first(env, capsys, monkeypatch):
    """The second route of R1-1: run-instances succeeds and launches.json can't be written. The instance id and the
    terminate command are printed; then --status warns and --submit refuses on the unrecorded instance."""
    real_write = L._write_json

    def failing(path, obj):
        if Path(path) == L.LAUNCHES:
            raise OSError("the synced folder held the file")
        real_write(path, obj)
    monkeypatch.setattr(L, "_write_json", failing)
    assert L.main(["--submit"]) == 1
    o = clean(capsys.readouterr().out)
    (iid, _inst), = env.fake.instances.items()
    assert o.index("INSTANCE %s started in us-east-1" % iid) < o.index("RECORD NOT WRITTEN for %s" % RID1)
    assert "aws ec2 terminate-instances --region us-east-1 --instance-ids %s" % iid in o
    assert env.sleeps.count(2) == 2                                              # three write tries
    assert not L.LAUNCHES.exists() and not L.LOCK.exists()
    monkeypatch.setattr(L, "_write_json", real_write)
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "WARNING: instance %s (us-east-1, running, Name=fr-kjudge-1)" % iid in o
    with pytest.raises(SystemExit) as e:
        L.main(["--submit"])
    msg = str(e.value.code)
    assert "no launch record names it" in msg and "already holds objects" in msg
    assert len(env.fake.instances) == 1


def test_us_east_2_with_a_region_row(env, capsys):
    env.blobs[L.PRESPEC_PATH] = b"# C24\n| Region | us-east-1, or us-east-2 when us-east-1 has no capacity |\n"
    try:
        assert L.main(["--submit", "--region=us-east-2"]) == 0
    finally:
        L.set_region("us-east-1")
    clean(capsys.readouterr().out)
    (_iid, inst), = env.fake.instances.items()
    assert inst["region"] == "us-east-2" and inst["spec"]["ImageId"] == L.F.REGIONS["us-east-2"]["ami"]
    assert inst["spec"]["SubnetId"] in L.F.REGIONS["us-east-2"]["subnets"].values()
    assert json.loads(L.LAUNCHES.read_text(encoding="ascii"))[0]["region"] == "us-east-2"


def _earlier_launch(env, status, names=("status.json",), collected=None, state="terminated"):
    rec = launched_rec(iid="i-0fakekj000000009")
    rec.update(git_commit=SHA, caller_kind="iam", instance_type="g6e.xlarge")
    L.F._write_json(L.LAUNCHES, [rec])
    env.fake.states[rec["instance_id"]] = state
    env.fake.launch_times[rec["instance_id"]] = "2026-12-18T10:00:00+00:00"
    env.fake.ended[rec["instance_id"]] = "2026-12-18 13:00:00"
    for n in names:
        body = json.dumps(dict(status, run_id=RID1)) if n == "status.json" else "{}"
        env.fake.put_object("e1/kjudge/%s/%s" % (RID1, n), body.encode("ascii"))
    if collected is not None:
        write_collected(RID1, collected)
    return rec


def test_relaunch_scores_only_the_judges_still_missing(env, capsys):
    rec = launched_rec()
    _earlier_launch(env, {"phase": "aborted", "rc": "stalled", "judge": "phi4_mini",
                          "judges_done": ["mistral7b_v03"]},
                    names=("status.json", "result.json", "result_mistral7b_v03.json"),
                    collected={"result_mistral7b_v03.json": result_doc("mistral7b_v03", rec)})
    with pytest.raises(SystemExit, match="needs --relaunch"):
        L.main(["--submit"])
    assert env.fake.calls == []                                                   # refused before any AWS call
    assert L.main(["--submit", "--relaunch"]) == 0
    o = clean(capsys.readouterr().out)
    left = ["phi4_mini", "granite33_2b", "smollm2_1p7b"]
    assert env.bake.calls[-1]["judges"] == left and "mistral7b_v03 (complete, %s)" % RID1 in o
    recs = json.loads(L.LAUNCHES.read_text(encoding="ascii"))
    r2 = recs[1]
    assert r2["run_id"] == "kjudge_e1b_a2" and r2["judges"] == left
    earlier = 3.0 * L.HOURLY                                                      # measured from its end time
    assert r2["earlier_usd"] == pytest.approx(earlier, abs=1e-3) and r2["backstop_min"] == L.backstop_minutes(earlier)
    assert r2["backstop_min"] >= L.min_backstop_minutes(3)
    (_iid, inst), = env.fake.instances.items()
    assert 'JUDGES="phi4_mini granite33_2b smollm2_1p7b"' in inst["userdata"]
    hours = json.loads(L.INSTANCE_HOURS.read_text(encoding="ascii"))
    assert hours[RID1]["source"] == "end" and hours[RID1]["hours"] == 3.0


@pytest.mark.parametrize("status, names, state, collected, word", [
    ({"phase": "done", "rc": 0}, ("status.json", "result.json"), "terminated", True, "rc 0"),
    ({"phase": "done", "rc": 3}, ("status.json", "result.json"), "terminated", True, "rc 3"),
    ({"phase": "every5", "rc": 124}, ("status.json", "result.json"), "terminated", True, "rc 124"),
    ({"phase": "stopped", "rc": 1, "stop": "data"}, ("status.json", "result.json"), "terminated", True, "stop data"),
    ({"phase": "judge_done", "rc": 1}, ("status.json", "result.json"), "terminated", True, "result.json"),
    ({"phase": "every5", "rc": None}, ("status.json",), "running", True, "still up"),
    ({"phase": "aborted", "rc": "stalled"}, ("status.json",), "terminated", False, "hasn't been collected"),
])
def test_relaunch_refusals(env, status, names, state, collected, word):
    _earlier_launch(env, status, names=names, state=state, collected={} if collected else None)
    with pytest.raises(SystemExit) as e:
        L.main(["--submit", "--relaunch"])
    assert word in str(e.value.code), e.value.code
    assert env.fake.instances == {} and not any(c[:2] == ("s3", "cp") and c[2].startswith("s3://") and
                                                c[3].startswith("s3://") for c in env.fake.calls)


def test_relaunch_refused_when_every_judge_is_final(env):
    rec = launched_rec()
    _earlier_launch(env, {"phase": "aborted", "rc": "stalled"}, names=("status.json",),
                    collected={"result_%s.json" % k: result_doc(k, rec, "complete" if i % 2 else "gate_failed")
                               for i, k in enumerate(L.ORDER)})
    with pytest.raises(SystemExit, match="nothing to score"):
        L.main(["--submit", "--relaunch"])
    assert env.fake.calls == []


def test_money_refusal_through_main(env):
    _earlier_launch(env, {"phase": "aborted", "rc": "interrupted"}, names=("status.json",), collected={})
    env.fake.ended.clear()                                                        # no end time: backstop + 10 min
    with pytest.raises(SystemExit) as e:
        L.main(["--submit", "--relaunch"])
    assert "below the minimum" in str(e.value.code) and env.fake.instances == {}


# ------------------------------------------------------------------------------------------
# --status and --collect
def _put_results(fake, rec, statuses, index=True, extra=None):
    raws = {}
    for k, st in statuses.items():
        if st is None:
            continue
        raw = json.dumps(result_doc(k, rec, st)).encode("ascii")
        raws[k] = raw
        fake.put_object("e1/kjudge/%s/result_%s.json" % (rec["run_id"], k), raw)
    if index:
        idx = {"format": "kjudge_result_index v1", "run_id": rec["run_id"], "stage": "kjudge", "rc": 0,
               "judges": [{"judge": k, "repo": L.JUDGES[k]["repo"], "revision": L.JUDGES[k]["revision"],
                           "file": "result_%s.json" % k, "sha256": sha(raws[k]) if k in raws else None,
                           "status": statuses.get(k), "gates_pass": None, "n_scored": 0, "complete": False}
                          for k in rec["judges"]],
               "data_sha256": L.DATA_SHA256, "gate_items_sha256": rec["gate_items_sha256"],
               "job_file_sha256": rec["job_sha256"], "provenance": {}, "env": {}, "timing": {}}
        idx.update(extra or {})
        fake.put_object("e1/kjudge/%s/result.json" % rec["run_id"], json.dumps(idx).encode("ascii"))
    for n in ("job.log", "boot.log"):
        fake.put_object("e1/kjudge/%s/%s" % (rec["run_id"], n),
                        ("upload failed: s3://%s/e1/kjudge/x\n" % fake.bucket).encode("ascii"))
    fake.put_object("e1/kjudge/%s/status.json" % rec["run_id"], json.dumps(
        {"run_id": rec["run_id"], "phase": "done", "judge": None, "judges_done": list(rec["judges"]),
         "n_scored": 0, "n_total": 307200, "stop": None, "rc": 0, "ts": "2026-12-18T14:30:00Z"}).encode("ascii"))
    return raws


@pytest.fixture
def ended(env):
    rec = launched_rec()
    L.F._write_json(L.LAUNCHES, [rec])
    env.fake.states[rec["instance_id"]] = "terminated"
    env.fake.launch_times[rec["instance_id"]] = "2026-12-18T10:00:00+00:00"
    env.fake.ended[rec["instance_id"]] = "2026-12-18 14:30:00"
    return rec


STATUSES4 = {"mistral7b_v03": "complete", "phi4_mini": "gate_failed", "granite33_2b": "complete",
             "smollm2_1p7b": "aborted"}


def test_status_prints_counts_only(env, ended, capsys):
    _put_results(env.fake, ended, STATUSES4)
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert RID1 in o and "terminated" in o and "4.50 h (end)" in o and "USD 8.46" in o
    assert "0.123" not in o and "0.987" not in o
    assert json.loads(L.INSTANCE_HOURS.read_text(encoding="ascii"))[RID1]["hours"] == 4.5


def _overrun(env, monkeypatch):
    """R1-2's demo: backstop 709, running, launched 20 h ago, and a status.json 19 h old (a reboot cleared the
    timer; the old status.json is still in S3)."""
    rec = launched_rec()
    L._write_json(L.LAUNCHES, [rec])
    monkeypatch.setattr(L, "_now", lambda: datetime(2026, 12, 19, 6, 0, 0, tzinfo=timezone.utc))
    env.fake.launch_times[rec["instance_id"]] = "2026-12-18T10:00:00+00:00"
    env.fake.put_object("e1/kjudge/%s/status.json" % RID1, json.dumps(
        {"run_id": RID1, "phase": "every5", "judge": "mistral7b_v03", "judges_done": [], "n_scored": 1000,
         "n_total": 307200, "stop": None, "rc": None, "ts": "2026-12-18T11:00:00Z"}).encode("ascii"))
    return rec


def test_status_warns_on_an_instance_past_its_backstop_and_counts_its_hours(env, capsys, monkeypatch):
    rec = _overrun(env, monkeypatch)
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "20.00 h (running)" in o
    assert "WARNING %s: up 20.00 h, past its backstop of 709 min + 10" % RID1 in o
    assert "WARNING %s: running, but its status.json was last written 19.00 h ago" % RID1 in o
    assert o.count("aws ec2 terminate-instances --region us-east-1 --instance-ids %s" % rec["instance_id"]) == 2
    assert "USD 37.58 of the USD 22.53 line" in o                               # not USD 22.52


def test_dry_run_prints_the_overrun_warning_and_the_money_counts_it(env, capsys, monkeypatch):
    _overrun(env, monkeypatch)
    assert L.main(["--dry-run", "--relaunch"]) == 1
    o = clean(capsys.readouterr().out)
    assert "past its backstop of 709 min + 10" in o and "earlier K-judge launches USD 37.58" in o
    assert "still up or unknown" in o
    assert "below the minimum 550 min" in o and "already count USD 37.58, above the USD 22.53 line" in o


def test_no_overrun_warning_inside_the_backstop(env, capsys, monkeypatch):
    rec = _overrun(env, monkeypatch)
    monkeypatch.setattr(L, "_now", lambda: datetime(2026, 12, 18, 11, 30, 0, tzinfo=timezone.utc))
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert "1.50 h (running)" in o and "WARNING" not in o and rec["instance_id"] in o
    assert "USD 22.52 of the USD 22.53 line" in o                               # backstop + 10 min while running


def test_rc_2_without_phase_done_allows_a_relaunch_and_is_labelled(env, capsys):
    """R1-3: a uv error (exit 2) before the job wrote any status. Before the fix --submit --relaunch refused with
    'every judge failed a gate (rc 2)'."""
    rec = _earlier_launch(env, {"phase": None, "rc": 2}, names=("status.json", "boot.log"), collected={})
    env.fake.ended[rec["instance_id"]] = "2026-12-18 10:30:00"
    assert L.main(["--status"]) == 0
    o = clean(capsys.readouterr().out)
    assert " 2* " in o and "NOTE %s: rc 2 came with phase None" % RID1 in o
    assert L.main(["--submit", "--relaunch"]) == 0
    o = clean(capsys.readouterr().out)
    assert "LAUNCHED kjudge_e1b_a2" in o and "failed a gate" not in o


def test_collect_writes_bytes_manifest_and_redacted_logs(env, ended, capsys):
    raws = _put_results(env.fake, ended, STATUSES4)
    assert L.main(["--collect"]) == 0
    o = clean(capsys.readouterr().out)
    assert "0.123" not in o and "0.987" not in o
    assert "COMPLETE" in o and "GATE_FAILED" in o and "ABORTED" in o
    d = L.RESULTS_DIR / RID1
    for k, raw in raws.items():
        assert (d / ("result_%s.json" % k)).read_bytes() == raw                 # byte for byte, never redacted
        assert DIGITS12.search(raw.decode("ascii"))                              # JSON floats hold 12-digit runs
    idx = env.fake.objects["e1/kjudge/%s/result.json" % RID1]
    assert (d / "result.json").read_bytes() == idx
    man = (d / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()
    want = sorted(["result.json"] + ["result_%s.json" % k for k in raws])
    assert [ln.split("  ")[1] for ln in man] == want
    assert all(sha((d / n).read_bytes()) == h for h, n in (ln.split("  ") for ln in man))
    logs = sorted(L.LOGS_DIR.iterdir())
    assert [p.name for p in logs] == [RID1 + ".boot.log", RID1 + ".log", RID1 + ".status.json"]
    for p in logs:
        t = p.read_text(encoding="utf-8")
        assert L.F.ACCOUNT not in t
    assert "<acct>" in (L.LOGS_DIR / (RID1 + ".log")).read_text(encoding="utf-8")
    assert L.main(["--collect"]) == 0                                             # a second run is a no-op
    finals, _nc, fail = L.collected_finals([ended])
    assert fail == [] and sorted(finals) == ["granite33_2b", "mistral7b_v03", "phi4_mini"]


def test_collect_refusals(env, ended, monkeypatch):
    env.fake.states[ended["instance_id"]] = "running"
    _put_results(env.fake, ended, STATUSES4)
    with pytest.raises(SystemExit, match="confirmed terminated"):
        L.main(["--collect"])
    env.fake.states[ended["instance_id"]] = "shutting-down"
    with pytest.raises(SystemExit, match="confirmed terminated"):
        L.main(["--collect"])
    env.fake.states[ended["instance_id"]] = "terminated"
    with monkeypatch.context() as m:
        m.setattr(L, "same_as", lambda p, rev: "not committed at HEAD" if p == L.ANALYZE_PATH else None)
        with pytest.raises(SystemExit, match="analyze_kjudge.py"):
            L.main(["--collect"])
    key = "e1/kjudge/%s/result_phi4_mini.json" % RID1
    good = env.fake.objects[key]
    env.fake.put_object(key, good.replace(b'"mode": "e1b"', b'"mode": "e1b", "x": "arn:aws:s3:::b"'))
    with pytest.raises(SystemExit, match="fr-deploy or arn:aws"):
        L.main(["--collect"])
    env.fake.put_object(key, good.replace(b'"mode": "e1b"', b'"mode": "e1b", "x": "%s"' % env.fake.bucket.encode()))
    with pytest.raises(SystemExit, match="fr-deploy or arn:aws"):
        L.main(["--collect"])
    env.fake.put_object(key, good.replace(b'"stage": "kjudge"', b'"stage": "kjudge", "pad": 1'))
    with pytest.raises(SystemExit, match="SHA-256 is not the index"):
        L.main(["--collect"])
    doc = json.loads(good)
    doc["revision"] = "0" * 40
    env.fake.put_object(key, json.dumps(doc).encode("ascii"))
    with pytest.raises(SystemExit, match="revision"):
        L.main(["--collect"])
    assert not (L.RESULTS_DIR / RID1).exists()


def test_collect_refuses_different_bytes_the_second_time(env, ended):
    _put_results(env.fake, ended, STATUSES4)
    assert L.main(["--collect"]) == 0
    key = "e1/kjudge/%s/result_mistral7b_v03.json" % RID1
    doc = json.loads(env.fake.objects[key])
    doc["timing"] = {"total_s": 1}
    _put_results(env.fake, ended, STATUSES4)                                      # rebuild the index for new bytes
    raw = json.dumps(doc).encode("ascii")
    env.fake.put_object(key, raw)
    idx = json.loads(env.fake.objects["e1/kjudge/%s/result.json" % RID1])
    for e in idx["judges"]:
        if e["judge"] == "mistral7b_v03":
            e["sha256"] = sha(raw)
    env.fake.put_object("e1/kjudge/%s/result.json" % RID1, json.dumps(idx).encode("ascii"))
    with pytest.raises(SystemExit, match="different bytes"):
        L.main(["--collect"])


def test_collect_partial_only_with_accept_partial(env, ended, capsys):
    statuses = {"mistral7b_v03": "complete", "phi4_mini": None, "granite33_2b": None, "smollm2_1p7b": None}
    _put_results(env.fake, ended, statuses, index=False)
    env.fake.put_object("e1/kjudge/%s/partial_phi4_mini.json" % RID1,
                        json.dumps(result_doc("phi4_mini", ended, "incomplete", partial=True)).encode("ascii"))
    env.fake.put_object("e1/kjudge/%s/partial_mistral7b_v03.json" % RID1,
                        json.dumps(result_doc("mistral7b_v03", ended, "incomplete", partial=True)).encode("ascii"))
    with pytest.raises(SystemExit, match="no result.json"):
        L.main(["--collect"])
    assert L.main(["--collect", "--accept-partial"]) == 0
    o = clean(capsys.readouterr().out)
    assert "PARTIAL" in o and "MISSING" in o
    names = sorted(p.name for p in (L.RESULTS_DIR / RID1).iterdir())
    assert names == ["MANIFEST.sha256", "partial_phi4_mini.json", "result_mistral7b_v03.json"]   # no partial for a
    finals, _nc, _f = L.collected_finals([ended])                                 # judge with a result file
    assert finals == {"mistral7b_v03": (RID1, "complete")}


def test_collect_with_nothing_writes_an_empty_manifest(env, ended, capsys):
    env.fake.put_object("e1/kjudge/%s/boot.log" % RID1, b"uv install failed\n")
    with pytest.raises(SystemExit, match="no result.json"):
        L.main(["--collect"])
    assert L.main(["--collect", "--accept-partial"]) == 0
    o = clean(capsys.readouterr().out)
    assert "nothing scored" in o
    assert (L.RESULTS_DIR / RID1 / "MANIFEST.sha256").read_text(encoding="ascii") == ""
    assert L.collected_finals([ended]) == ({}, [], [])


def test_index_problems():
    rec = launched_rec()
    idx = {"format": "kjudge_result_index v1", "run_id": RID1, "stage": "kjudge", "job_file_sha256": "d" * 64,
           "data_sha256": L.DATA_SHA256, "gate_items_sha256": "c" * 64,
           "judges": [{"judge": k, "repo": L.JUDGES[k]["repo"], "revision": L.JUDGES[k]["revision"]}
                      for k in L.ORDER]}
    assert L.index_problems(idx, rec) == []
    assert L.index_problems(dict(idx, judges=idx["judges"][:2]), rec) == []      # judges not reached yet
    assert "judges" in L.index_problems(dict(idx, judges=list(reversed(idx["judges"]))), rec)
    assert "run_id" in L.index_problems(dict(idx, run_id="kjudge_e1b_a2"), rec)
    assert "job_file_sha256" in L.index_problems(dict(idx, job_file_sha256="e" * 64), rec)
    bad = json.loads(json.dumps(idx))
    bad["judges"][0]["revision"] = "main"
    assert "judges[mistral7b_v03]" in L.index_problems(bad, rec)


# ------------------------------------------------------------------------------------------
# arguments, redaction, files
def test_parse_args():
    assert L.parse_args([]) == ("plan", {})
    assert L.parse_args(["--dry-run", "--region", "us-east-2"]) == ("dry-run", {"--dry-run": True,
                                                                                "--region": "us-east-2"})
    assert L.parse_args(["--submit", "--region=us-east-2", "--relaunch", "--allow-root"])[0] == "submit"
    assert L.parse_args(["--collect", "--accept-partial"])[0] == "collect"
    for bad in (["--plan", "--submit"], ["--region"], ["--bogus"], ["pos"], ["--plan", "--accept-partial"],
                ["--status", "--relaunch"], ["--submit", "--submit"], ["--region="]):
        with pytest.raises(SystemExit):
            L.parse_args(bad)


def test_status_and_collect_take_no_region():
    for m in ("--status", "--collect"):
        with pytest.raises(SystemExit, match="own region"):
            L.main([m, "--region=us-east-2"])


def test_redact():
    fake12 = "1234567" + "89012"                                                  # not the account id
    assert L.redact("s3://fr-deploy-%s/e1" % fake12) == "s3://fr-deploy-<acct>/e1"
    assert L.redact("key AKIAABCDEFGHIJKLMNOP x") == "key <keyid> x"
    assert L.redact(L.F.BUCKET).endswith("<acct>")


def test_redact_masks_whole_arns_and_keeps_instance_ids():
    """R1-5: an AccessDenied message names the IAM user or role in an ARN; the whole ARN goes, not only the account."""
    acct = L.F.ACCOUNT
    msg = "User: arn:aws:iam::%s:user/kj-test-operator is not authorized to perform: iam:GetRole" % acct
    assert L.redact(msg) == "User: <arn> is not authorized to perform: iam:GetRole"
    assert L.redact('{"Arn": "arn:aws:sts::%s:assumed-role/r/s"}' % acct) == '{"Arn": "<arn>"}'
    assert L.redact("arn:aws-us-gov:s3:::b/k and arn:aws:s3:::%s/e1/x" % L.F.BUCKET) == "<arn> and <arn>"
    assert L.redact("warn:aws is not an ARN") == "warn:aws is not an ARN"
    fake12 = "1234567" + "89012"
    iid = "i-0" + fake12 + "abcd"                                                # 17 hex digits, 12 of them in a row
    assert L.redact("terminate %s now; bucket fr-deploy-%s" % (iid, fake12)) == (
        "terminate %s now; bucket fr-deploy-<acct>" % iid)
    assert L.redact(iid[:10]) == iid[:10] and L.redact("x%sx" % fake12) == "x<acct>x"


def test_refusals_never_print_an_arn(env, capsys):
    """R1-5 through the launcher: IAM refuses the role read with an IAM user ARN in its message."""
    env.fake.iam_denied = True
    assert L.main(["--dry-run"]) == 1
    o = clean(capsys.readouterr().out)
    assert "could not read the instance role's policies" in o and "User: <arn> is not authorized" in o
    with pytest.raises(SystemExit) as e:
        L.main(["--submit"])
    msg = clean(str(e.value.code))
    assert "User: <arn> is not authorized" in msg and env.fake.instances == {}


def test_unexpected_errors_print_redacted(env, monkeypatch, capsys):
    def explode(rev):
        raise RuntimeError("boom in s3://%s/e1/kjudge" % L.F.BUCKET)
    monkeypatch.setattr(L, "resolve", explode)
    assert L.main(["--plan"]) == 1
    err = capsys.readouterr().err
    assert "boom" in err and L.F.ACCOUNT not in err


def _own_files():
    files = [KJ / "launch_kjudge_aws.py", KJ / "approvals.json", Path(__file__)] + sorted(FIX.glob("*.py"))
    if (KJ / "NOTES_C.md").exists():
        files.append(KJ / "NOTES_C.md")
    return files


def test_no_account_bucket_or_arn_literal_in_lane_c_files():
    for p in _own_files():
        t = p.read_text(encoding="ascii")                                        # ASCII only, too
        assert L.F.ACCOUNT not in t and L.F.BUCKET not in t, p
    src = (KJ / "launch_kjudge_aws.py").read_text(encoding="ascii")
    assert "arn:aws:iam::" not in src and "trust_remote_code" not in src


def test_no_run_of_12_digits_in_lane_c_files():
    for p in _own_files():
        assert not DIGITS12.search(p.read_text(encoding="ascii")), p


def test_no_pycache_from_lane_c():
    assert not list(FIX.rglob("__pycache__"))
    assert not list(KJ.rglob("launch_kjudge_aws*.pyc")) and not list(KJ.rglob("fake_*.pyc"))
