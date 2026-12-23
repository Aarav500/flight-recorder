import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Lane F's test setup (contract 9). ASCII only.

Before any test module loads: the AWS CLI's config and credential files point at paths that don't exist, AWS_PROFILE is
a dummy, access keys are removed from the environment, so a real CLI could never reach AWS. The tests' account id is
000000000000. Tests write only under pytest's temp folders, never to the repository, and never read runs/.
"""
import os  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
F6 = HERE.parent
for _p in (str(F6), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["AWS_CONFIG_FILE"] = str(HERE / "no_such_dir" / "aws_config")
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(HERE / "no_such_dir" / "aws_credentials")
os.environ["AWS_PROFILE"] = "fr6-test-dummy"
for _k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_PROFILE"):
    os.environ.pop(_k, None)
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
