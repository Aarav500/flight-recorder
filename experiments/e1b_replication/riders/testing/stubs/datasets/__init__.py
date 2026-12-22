"""STUB of datasets for the rider CPU tests: Dataset.from_dict, len and row access only. ASCII only."""


class Dataset:
    def __init__(self, cols):
        self._cols = {k: list(v) for k, v in cols.items()}
        n = {len(v) for v in self._cols.values()}
        if len(n) > 1:
            raise ValueError("columns of different lengths")
        self._n = n.pop() if n else 0

    @classmethod
    def from_dict(cls, cols):
        return cls(cols)

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self._cols.items()}

    @property
    def column_names(self):
        return list(self._cols)
