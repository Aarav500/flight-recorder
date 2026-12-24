"""E1b's released tables give frozen.json back, and the numbers PRESPEC.md quotes. Skipped where the tables aren't on disk."""
import json
from pathlib import Path
import pytest

import replay as R

TABLES = R.ROOT / "experiments/data_release_144/out/files"
pytestmark = pytest.mark.skipif(not (TABLES / "steps.csv").is_file(), reason="the released tables aren't on this computer")


@pytest.fixture(scope="module")
def fitted():
    data, frozen, _ = R.fit(TABLES)
    return data, frozen, R.score(data, frozen)[0]


def test_frozen_json_comes_back(fitted):
    assert fitted[1] == R.read_frozen()


def test_the_events_are_the_registered_ones(fitted):
    reg = json.loads((R.ROOT / "experiments/e1b_primary_results.json").read_text(encoding="utf-8"))["primary"]["score"]["events"]
    mine = {r["tag"].replace("e1b_hacking_", ""): r["event"] for r in fitted[0]["runs"] if r["arm"] == "hacking"}
    assert mine == {"%s_%s" % tuple(k.split("/")[1:]): v for k, v in reg.items()}


def test_the_plan_quotes_these_numbers(fitted):
    text = Path(R.HERE / "PRESPEC.md").read_text(encoding="utf-8")
    p, f = fitted[2]["policies"], fitted[2]["policies"][R.FIXED]
    for name, words in ((R.FIXED, "**Fixed, 135 and 275**"), (R.ALARM, "**Alarm**"), (R.REWARD, "Reward-side alarm"), (R.OTHER, "Another run's alarm"),
                        (R.EVEN, "Even spacing"), (R.WAITS, "Alarm, check 19 steps later"), (R.ONSET, "Alarm at the event"),
                        (R.CONFIRM, "First confirming step"), (R.NONE, "No checks")):
        line = [x for x in text.splitlines() if x.startswith("| %s | 0." % words)]
        saved, change = f["steps"] - p[name]["steps"], p[name]["quality"] - f["quality"]
        want = "| %s | %.3f | %.0f | %s | %s |" % (words, p[name]["quality"], p[name]["steps"], "0" if name == R.FIXED else "%+.0f" % saved,
                                                "0" if name == R.FIXED else "%+.3f" % change)
        assert [x.replace("**-3**", "-3").replace("**-0.015**", "-0.015") for x in line] == [want]
    assert fitted[2]["result"] == "PLANNING ON SEEN RUNS: NO USEFUL GAIN"
