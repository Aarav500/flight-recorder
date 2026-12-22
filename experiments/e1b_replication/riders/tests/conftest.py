"""Lane D's riders tests: shared fixtures. ASCII only."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["AWS_CONFIG_FILE"] = str(Path(__file__).resolve().parent / "no_such_aws_config")
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(Path(__file__).resolve().parent / "no_such_aws_credentials")
os.environ["AWS_PROFILE"] = "frstub-dummy"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "testing"))

import pytest  # noqa: E402

import dtest_util as U  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _one_thread():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    yield


@pytest.fixture(scope="session")
def frr(tmp_path_factory):
    """(host, hq, pa, folder) from a bundle of this working tree whose two data files are the SYNTHETIC fixtures
    without their flag (the job's own parse refuses the flag)."""
    SJ = U.stub_job()
    tar = SJ.bundle_tar(SJ.synthetic_hq_prompts(False), SJ.synthetic_pa_pairs(False))
    dest = U.extract_bundle(tar, tmp_path_factory.mktemp("frriders_bundle"))
    return U.import_frriders(dest)
