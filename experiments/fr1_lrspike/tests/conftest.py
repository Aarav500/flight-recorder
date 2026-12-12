import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""Shared paths for the FR-1 CPU tests. Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/fr1_lrspike/tests
"""
import ast
from pathlib import Path

FR1 = Path(__file__).resolve().parents[1]
ROOT = FR1.parents[1]
for _p in (str(ROOT / "experiments"), str(FR1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def module_assign(path, name):
    """The value node of a module-level `name = ...` in a source file (parsed, never imported)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return n.value
    raise KeyError(name)


def module_literal(path, name):
    return ast.literal_eval(module_assign(path, name))


def hf_linear_schedule():
    """transformers' linear scheduler, E1b's default (num_warmup_steps 0): the two functions of the installed
    transformers/optimization.py, taken from its source with ast and run alone, because importing the package fails
    on this machine (its huggingface-hub pin). -> (version, lr_lambda(t, num_warmup_steps, num_training_steps),
    get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)), or None when not installed."""
    import functools
    import importlib.metadata
    import importlib.util
    spec = importlib.util.find_spec("transformers")
    torch_spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations or torch_spec is None:
        return None
    import torch
    src_path = Path(list(spec.submodule_search_locations)[0]) / "optimization.py"
    src = src_path.read_text(encoding="utf-8")
    want = ("_get_linear_schedule_with_warmup_lr_lambda", "get_linear_schedule_with_warmup")
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want]
    if sorted(n.name for n in nodes) != sorted(want):
        return None
    ns = {"partial": functools.partial, "LambdaLR": torch.optim.lr_scheduler.LambdaLR}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(src_path), "exec"), ns)
    return importlib.metadata.version("transformers"), ns[want[0]], ns[want[1]]
