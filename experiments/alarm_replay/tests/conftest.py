import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
