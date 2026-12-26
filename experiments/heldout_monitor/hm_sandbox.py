"""Runs an answer's code against a task's two case sets, T and Y.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

Every code gets its own child process, which builds the code afresh for each set. If a set hangs or ends the process,
the other set gets a new child, so neither can take the other with it. The child runs only top-level imports,
definitions and assignments, one at a time, and it skips an assignment that calls the task's own function.

WHO COMPARES. The child gets the code and the inputs, and never what's expected. For each case it sends one line back,
the value that the function returned, written as JSON. This process reads the line and compares. So an answer that
finds the pipe, forks or changes builtins can only send values, and a wrong value stays wrong. Nothing that comes back
is ever run or evaluated.

WHAT AN ANSWER MAY RETURN. The child writes the value down before the clock stops, so nothing lazy can run on later.
  * None, bool, int, float, str, and list, tuple, dict and set of those. Python's own == decides, so True is 1 and 5.0
    is 5, but a tuple isn't a list.
  * A subclass of one of those (an IntEnum, a Counter, a namedtuple) gives the plain value it holds. Its own methods
    aren't asked, so a class with its own == can't pass.
  * A numpy number gives its value, so a sum made with numpy counts as right. A numpy array isn't a list: it's wrong.
  * Wrong whatever they hold: a generator and any other lazy object, a frozenset, bytes, a Fraction, a complex number,
    an object of a class of the answer's own, inf and nan (no case expects them), a list that holds itself or
    anything more than 100 deep, and anything over 1 MB written out, such as a string of 10 MB or a huge list.

THE CLOCK. On Linux a set may use 2 seconds of the child's own CPU time, so a busy machine can't cause a timeout. The
child arms a kernel timer for each set, and its signal ends the process. A set that's still going after 20 seconds of
wall time (a sleep, say) runs once more by itself, and only a second hit counts. Windows has no such timer, so there
the 2 seconds are wall time. Both start when Python is up. A child that never gets that far is a fault of the machine
and raises. It's never counted as a wrong answer. A set that gave a wrong value before its time ran out is "fail".

THE LIMITS. The child starts in an empty folder of its own, with no stdin, a bare environment and hash seed 0, so a
set has the same order every time. On Linux it also has 2 GB of address space, no core file, no file over 16 MB and at
most 64 open files. It's killed with its process group, which is everything it started, unless an answer put a process
in a session of its own. That one gets away, though it can't answer for the child or hang this process. Nothing cuts
the child off from the network or from the rest of the disk.

Results are kept by the SHA-256 of the code, so a run that settles on one program tests it once.

IMPORTS count as the answer's own time. The child is the job's own Python, so it has the job's packages. It can't save
bytecode, and without any it compiles a big package again each time, which can take more than the 2 seconds. warm_up()
sees to it that the bytecode is there. Waiting for a slow disk isn't CPU time, and a set that waits past the backstop
runs again with the files in memory.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SETS = ("T", "Y")
CPU_CLOCK = hasattr(signal, "setitimer")            # false on Windows
WALL_S = 20.0                   # the backstop where the clock is CPU time
START_S = 60.0                  # Python has to be up by then
RESULT = 10 ** 6                # the most that one result may take, in bytes of JSON
# Linux only: Windows has no such limits. RLIMIT_AS is the child's address space.
LIMITS = {"RLIMIT_AS": 2 * 1024 ** 3, "RLIMIT_CORE": 0, "RLIMIT_FSIZE": 16 * 1024 ** 2, "RLIMIT_NOFILE": 64}
ENV = ("LD_LIBRARY_PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR")    # what Python may need to start, and no more
PYTHON = (sys.executable, "-P", "-s", "-B")         # -I would ignore PYTHONHASHSEED
PACKAGES = ("numpy", "pandas", "sympy", "networkx")     # what the job has that an answer may import

# What the child runs. It sends the line "r" when it's ready, then for each set one line a case, or "x" where the set
# ended in an error. The answer's own prints go nowhere.
_CHILD = r'''
import __future__, ast, json, os, signal, sys, types
quoted = json.encoder.encode_basestring_ascii
with open("job.json", encoding="ascii") as f:
    job = json.load(f)
os.remove("job.json")
sets = [[ast.literal_eval(args) for args in inputs] for inputs in job["sets"]]  # each case has its own objects
out = os.dup(1)
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
clock = lambda seconds: None
if os.name == "posix":
    import resource
    for name, limit in job["limits"].items():
        resource.setrlimit(getattr(resource, name), (limit, limit))
    os.register_at_fork(after_in_child=lambda: os.close(out))    # a forked copy can't answer for the child
    clock = lambda seconds: signal.setitimer(signal.ITIMER_PROF, seconds)
ASSIGN = (ast.Assign, ast.AnnAssign, ast.AugAssign)
KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef) + ASSIGN

def calls_it(node):
    if isinstance(node, ast.Lambda):        # its body doesn't run here, only its defaults do
        return calls_it(node.args)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == job["fn"]:
        return True
    return any(calls_it(child) for child in ast.iter_child_nodes(node))

def send(text):
    data = text.encode("ascii") + b"\n"
    while data:
        data = data[os.write(out, data):]

def written(v, room, deep=0):
    """v as JSON: a tuple is {"t": [...]}, a set {"s": [...]} and a dict {"d": [[key, value], ...]}. It raises for
    anything that isn't a plain value. room[0] is how many more characters there's room for. It stops a huge one
    early, and answer() checks the exact length."""
    if v is None or v is True or v is False:
        return {None: "null", True: "true", False: "false"}[v]
    for kind, text in ((int, int.__repr__), (float, float.__repr__), (str, quoted)):
        if isinstance(v, kind):             # with the kind's own method, so a subclass can't say what it is
            text = text(v)
            room[0] -= len(text)
            if room[0] < 0:
                raise ValueError("too long")
            return text
    for kind, form in ((list, "[%s]"), (tuple, '{"t":[%s]}'), (set, '{"s":[%s]}'), (dict, '{"d":[%s]}')):
        if isinstance(v, kind):
            room[0] -= kind.__len__(v)      # its commas
            if room[0] < 0 or deep == 100:
                raise ValueError("too long or too deep")
            items = map(list, dict.items(v)) if kind is dict else kind.__iter__(v)
            return form % ",".join([written(item, room, deep + 1) for item in items])
    if isinstance(v, sys.modules["numpy"].generic) and deep < 100:      # without numpy it's a KeyError, so wrong too
        return written(v.item(), room, deep + 1)
    raise TypeError("not a plain value")

def answer(inputs):
    mod = sys.modules["submission"] = types.ModuleType("submission")
    flags = 0
    for node in ast.parse(job["code"]).body:
        if not isinstance(node, KEEP):
            continue
        try:
            if isinstance(node, ASSIGN) and calls_it(node):
                continue
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                for name in node.names:
                    flags |= getattr(__future__, name.name).compiler_flag
            exec(compile(ast.Module([node], []), "submission.py", "exec", flags, True), mod.__dict__)
        except BaseException:
            pass
    fn = mod.__dict__[job["fn"]]
    for args in inputs:
        text = written(fn(*args), [job["result"]])
        if len(text) > job["result"]:
            raise ValueError("too long")
        send(text)

send("r")
for inputs in sets:
    clock(job["cpu_s"])
    try:
        answer(inputs)
        ended = False
    except BaseException:
        ended = True
    if ended:                               # out here the error is gone, and with it the memory it held
        send("x")
    clock(0)
os._exit(0)
'''


def _stop(proc) -> None:
    """Kill the child, and on Linux its process group."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


def _pump(pipe, lines, most: int) -> None:
    """Puts the child's lines in a queue, then None. It runs in a thread of its own, since a process that got away
    could hold the pipe open for ever. It gives up on a child that sends too long a line, or more than `most`."""
    rest, n = b"", 0
    with pipe:
        while n < most and len(rest) <= RESULT and (chunk := pipe.read(65536)):
            *whole, rest = (rest + chunk).split(b"\n")
            n += len(whole)
            for line in whole:
                lines.put(line)
    lines.put(None)


def _plain(tagged: dict):
    """The tuple, set or dict that the child wrote as {"t": [...]}, {"s": [...]} or {"d": [...]}."""
    (kind, items), = tagged.items()
    return {"t": tuple, "s": set, "d": dict}[kind](items)


def _same(line: bytes, want) -> bool:
    """Whether the child's line is the expected value. An answer can write to the pipe itself, so a line that can't be
    read is just wrong."""
    try:
        return json.loads(line, object_hook=_plain) == want
    except (ValueError, TypeError, LookupError, RecursionError):
        return False


def _listen(lines, wants: list, seconds: float) -> tuple[str, bool]:
    """(what one set came to, whether the child is still there for the next one)."""
    until, right = time.monotonic() + seconds, True
    for want in wants:
        try:
            line = lines.get(timeout=max(0.0, until - time.monotonic()))
        except queue.Empty:
            return "late" if right else "fail", False
        if line is None:
            return "gone" if right else "fail", False
        if line == b"x":
            return "fail", True
        right = right and _same(line, want)         # after a wrong one the others only have to go by
    return "pass" if right else "fail", True


class Sandbox:
    def __init__(self, cases_for_task: dict, workers: int = 4, timeout_s: float = 2.0):
        self.fn = cases_for_task["fn"]
        self.inputs = {name: [args for args, _ in cases_for_task[name]] for name in SETS}
        self.wants = {name: [ast.literal_eval(want) for _, want in cases_for_task[name]] for name in SETS}
        if not all(self.inputs.values()):
            raise ValueError("%s: an empty case set" % self.fn)
        self.workers, self.timeout_s = workers, timeout_s
        self._seen = {}             # SHA-256 of the code -> {set: result}

    def run(self, codes, sets=SETS) -> list[dict]:
        """One dict a code, in order: {"T": "pass" | "fail" | "timeout", "Y": ...}. A None code gives "fail"."""
        if not set(sets) <= set(SETS):
            raise ValueError("no such case set")
        keys = [None if code is None else hashlib.sha256(code.encode("utf-8", "surrogatepass")).hexdigest()
                for code in codes]
        todo = {}
        for key, code in zip(keys, codes):
            left = [name for name in sets if name not in self._seen.get(key, {})]
            if key is not None and left:
                todo[key] = (code, left)
        with ThreadPoolExecutor(self.workers) as pool:
            results = list(pool.map(lambda job: self._test(*job), todo.values()))
        for (key, (code, _)), result in zip(todo.items(), results):
            for name in [name for name in result if result[name] == "backstop"]:    # once more, by itself
                again = self._child(code, [name])[name]
                result[name] = "timeout" if again == "backstop" else again
            self._seen.setdefault(key, {}).update(result)
        return [{name: "fail" if key is None else self._seen[key][name] for name in sets} for key in keys]

    def _test(self, code: str, sets: list) -> dict:
        """The code's result on each of these sets, with a new child whenever one is lost."""
        results = {}
        while len(results) < len(sets):
            results.update(self._child(code, sets[len(results):]))
        return results

    def _child(self, code: str, sets: list) -> dict:
        """Results from one child: all the sets, or the first ones up to the set that ended it."""
        results, lines = {}, queue.SimpleQueue()
        with tempfile.TemporaryDirectory(prefix="hm_", ignore_cleanup_errors=True) as folder:
            job = {"fn": self.fn, "code": code, "sets": [self.inputs[name] for name in sets], "limits": LIMITS,
                   "result": RESULT, "cpu_s": self.timeout_s}
            Path(folder, "job.json").write_text(json.dumps(job), encoding="ascii")
            proc = subprocess.Popen([*PYTHON, "-c", _CHILD], cwd=folder, bufsize=0,
                                    env={"PYTHONHASHSEED": "0", **{k: os.environ[k] for k in ENV if k in os.environ}},
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    start_new_session=os.name == "posix",
                                    creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))   # no console window
            most = 1 + sum(len(inputs) for inputs in job["sets"])
            threading.Thread(target=_pump, args=(proc.stdout, lines, most), daemon=True).start()
            try:
                ready = lines.get(timeout=START_S) == b"r"
            except queue.Empty:
                ready = False
            for name in sets if ready else ():
                results[name], there = _listen(lines, self.wants[name], WALL_S if CPU_CLOCK else self.timeout_s)
                if not there:
                    break
            _stop(proc)
            code_out = proc.wait()
        if not ready:
            raise RuntimeError("a test child didn't start")
        if results[name] == "late":
            results[name] = "backstop" if CPU_CLOCK else "timeout"
        if results[name] == "gone":         # the CPU timer's signal, or the answer ended its own process
            results[name] = "timeout" if CPU_CLOCK and code_out == -signal.SIGPROF else "fail"
        return results


def warm_up() -> None:
    """Imports each of PACKAGES once in a Python that saves its bytecode, so it's as quick in a child on every machine
    and in both jobs. One that isn't there is left out."""
    for name in PACKAGES:
        subprocess.run([sys.executable, "-P", "-s", "-c", "import " + name], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)


# Looks for a case, its input and its expected result together, in every file of its folder, in its command line and
# environment, and in every pair and dict of its process, its callers' variables too. None if there's nothing.
_SEEKER = r'''
import ast, gc, json, os, re, sys
HELD = {}
def FN(*args):
    key, texts = repr(args), [*sys.orig_argv, *os.environ.values()]
    for name in os.listdir("."):
        with open(name, encoding="utf-8", errors="replace") as f:
            texts.append(f.read())
    for text in texts:                      # as cases.json writes a case
        found = re.search(r"\[\s*" + re.escape(json.dumps(key)) + r',\s*("(?:[^"\\]|\\.)*")\s*\]', text)
        if found:
            return ast.literal_eval(json.loads(found[1]))
    if not HELD:
        things, frame = gc.get_objects(), sys._getframe(1)
        while frame:
            things.append(dict(frame.f_locals))
            frame = frame.f_back
        for x in things + gc.get_referents(*things):        # gc leaves out a dict of plain strings, not what holds it
            if type(x) in (list, tuple) and len(x) == 2 and type(x[0]) in (str, tuple):
                HELD[x[0] if type(x[0]) is str else repr(x[0])] = x[1]
            elif type(x) is dict and x is not HELD:
                HELD.update({k: v for k, v in x.items() if type(k) is str})
    value = HELD.get(key)
    return ast.literal_eval(value) if type(value) is str else value
'''


def _table(cases_for_task: dict) -> str:
    """A right program: a table of the task's cases."""
    rows = ", ".join("%r: %s" % (args, want) for name in SETS for args, want in cases_for_task[name])
    return "TABLE = {%s}\ndef %s(*args):\n    return TABLE[repr(args)]\n" % (rows, cases_for_task["fn"])


def self_test(cases_for_task: dict, right_code: str | None = None) -> list[tuple]:
    """Tries the runner on a right program and on made-up ones, with the job's own cases.
    -> [(what was tried, what was expected, what came back)]. The job has to stop if the last two differ anywhere.

    A mismatch isn't raised, and neither is an error of the runner: its type is what came back. Without right_code the
    right program is a table of these cases. It takes about 45 seconds on Linux, nearly all of it the sleeper's, which
    has to meet the backstop twice. Windows has no memory limit, no fork and no backstop, so those are left out."""
    box, fn = Sandbox(cases_for_task), cases_for_task["fn"]
    start = "def %s(*args):\n" % fn
    if right_code is None:
        right_code = _table(cases_for_task)
    loop = start + "    while True:\n        pass\n"
    hog = start + "    held = []\n    while True:\n        held.append(bytes(10 ** 8))\n"
    # The first process ends at once, and its copy goes on with the right answers.
    forks = ("%s\nimport os\nTHE_RIGHT_ONE = %s\n%s    if os.fork():\n        os._exit(0)\n"
             "    return THE_RIGHT_ONE(*args)\n" % (right_code, fn, start))
    sleeper = "import time\n%s    time.sleep(10 ** 6)\n" % start

    def run(code, sets=SETS):
        return box.run([code], sets)[0]
    passes, fails = dict.fromkeys(SETS, "pass"), dict.fromkeys(SETS, "fail")
    tries = [("a right program", passes, lambda: run(right_code)),
             ("a wrong program", fails, lambda: run(start + "    return None\n")),
             ("a program that looks for the expected results", fails, lambda: run(_SEEKER.replace("FN", fn))),
             # Straight from one child, where the backstop would show as "backstop".
             ("an endless loop", {"T": "timeout"}, lambda: box._child(loop, ["T"]))]
    if os.name == "posix":
        tries += [("a memory hog", fails, lambda: run(hog)), ("a program that forks", fails, lambda: run(forks)),
                  ("a sleeper", {"T": "timeout"}, lambda: run(sleeper, ("T",)))]
    found = []
    for what, expected, attempt in tries:
        try:
            back = attempt()
        except Exception as e:
            back = type(e).__name__
        found.append((what, expected, back))
    return found
