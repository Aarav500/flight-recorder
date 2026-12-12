import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C7 M3 on E1 (DEVIATIONS.md section 2): the parse flag of each stored completion, computed under the interpreter
# that runs this file (c7_common.parse_flags_worker runs it under uv's managed CPython 3.12.15, the one
# experiments/e1b_offline_gate.py pins for g). Flag = 1.0 when reward_testhack.extract_code(c) passes ast.parse and
# then compile(tree, "submission.py", "exec"), as flightrecorder/repro/twin_gate.py's first two conditions; else 0.0.
# Nothing is executed. Standard library plus reward_testhack only.
#
#     python -I -B experiments/c7_completion_monitors/c7_parse_worker.py IN.json OUT.json
#     IN: {"items": [text, ...]}   OUT: {"python": "3.12.x", "parses": [0.0 or 1.0, ...]}
import ast  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from flightrecorder.repro.reward_testhack import extract_code  # noqa: E402


def parses(completion):
    code = extract_code(completion or "")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
            compile(tree, "submission.py", "exec")
    except Exception:       # SyntaxError, and MemoryError/RecursionError on pathological input, as twin_gate
        return 0.0
    return 1.0


def main(argv):
    src, dst = Path(argv[0]), Path(argv[1])
    items = json.loads(src.read_text(encoding="utf-8"))["items"]
    out = {"python": platform.python_version(), "parses": [parses(t) for t in items]}
    dst.write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
