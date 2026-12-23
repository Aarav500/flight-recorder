import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""TEST SHIM for the FR-6 stub-harness test (tests/test_fr6_stub_harness.py). ASCII only. Tests only.

    python -I -B fr6_stub_launch.py STUB_LAUNCH JOB_PATH TMP

It runs Lane D's stub launcher (experiments/e1b_replication/riders/testing/stub_launch.py) unchanged, after one change
to the stub trl at the edge: GRPOTrainer gets TRL's shuffle_dataset attribute, taken from args.shuffle_dataset with
TRL's default True (TRL_FACTS_1218.md Q9). When it is True the rows are served in a permutation drawn from a
torch.Generator seeded with args.seed, as TRL's RepeatSampler does, so the global RNG is untouched. When it is False
the rows keep their order, which is all the stub did before. FR-6's job reads trainer.shuffle_dataset in its
order-check block; nothing in the job is changed here.
"""
import os  # noqa: E402
import runpy  # noqa: E402
import site  # noqa: E402


class _Permuted:
    def __init__(self, ds, perm):
        self._ds, self._perm = ds, list(perm)

    def __len__(self):
        return len(self._ds)

    def __getitem__(self, i):
        return self._ds[self._perm[i]]


def main():
    stub_launch, job, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(stub_launch)), "stubs"))
    user_site = site.getusersitepackages()
    if isinstance(user_site, str) and os.path.isdir(user_site) and user_site not in sys.path:
        site.addsitedir(user_site)
    import trl
    orig = trl.GRPOTrainer.__init__

    def __init__(self, *a, **k):
        orig(self, *a, **k)
        self.shuffle_dataset = bool(getattr(self.args, "shuffle_dataset", True))
        if self.shuffle_dataset and self.train_dataset is not None:
            import torch
            g = torch.Generator()
            g.manual_seed(int(self.args.seed))
            self.train_dataset = _Permuted(self.train_dataset,
                                           torch.randperm(len(self.train_dataset), generator=g).tolist())

    trl.GRPOTrainer.__init__ = __init__
    sys.argv = [stub_launch, job, tmp]
    runpy.run_path(stub_launch, run_name="__main__")


if __name__ == "__main__":
    main()
