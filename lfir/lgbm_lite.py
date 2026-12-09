"""
Minimal LightGBM model reader: evaluates a saved text model (models/ranker.txt) with NumPy only.

The app and scripts use the real `lightgbm` package when it is installed.  This reader is the fallback for places
where it is not, chiefly the GitHub Pages demo, which runs the lfir code in the browser via Pyodide, where LightGBM
has no build.  It supports what our model uses: numerical splits, missing-value handling and a binary (sigmoid)
objective, and gives the same predictions as lightgbm.Booster.predict (checked in tests/test_engine.py).
"""
import numpy as np

_ZERO = 1e-35          # LightGBM's kZeroThreshold


class _Tree:
    def __init__(self, kv):
        self.num_leaves = int(kv["num_leaves"])
        self.leaf_value = np.array(kv["leaf_value"].split(), dtype=float)
        if self.num_leaves == 1:
            return
        if int(kv.get("num_cat", "0")):
            raise NotImplementedError("categorical splits are not supported")
        self.feature = np.array(kv["split_feature"].split(), dtype=int)
        self.threshold = np.array(kv["threshold"].split(), dtype=float)
        dt = np.array(kv["decision_type"].split(), dtype=int)
        self.default_left = (dt >> 1) & 1 == 1
        self.missing_type = (dt >> 2) & 3            # 0 none, 1 zero, 2 NaN
        self.left = np.array(kv["left_child"].split(), dtype=int)
        self.right = np.array(kv["right_child"].split(), dtype=int)

    def predict(self, X):
        if self.num_leaves == 1:
            return np.full(len(X), self.leaf_value[0])
        rows = np.arange(len(X))
        node = np.zeros(len(X), dtype=int)           # >= 0: internal node, < 0: ~leaf index
        active = node >= 0
        while active.any():
            r, n = rows[active], node[active]
            v = X[r, self.feature[n]]
            mt = self.missing_type[n]
            nan = np.isnan(v)
            v = np.where(nan & (mt != 2), 0.0, v)    # NaN counts as zero unless NaN is the missing value
            missing = ((mt == 1) & (np.abs(v) <= _ZERO)) | ((mt == 2) & nan)
            go_left = np.where(missing, self.default_left[n], v <= self.threshold[n])
            node[r] = np.where(go_left, self.left[n], self.right[n])
            active = node >= 0
        return self.leaf_value[~node]


class Booster:
    """Drop-in for lightgbm.Booster(model_file=...).predict(X) on binary models."""

    def __init__(self, model_file=None, model_str=None):
        text = model_str if model_str is not None else open(model_file).read()
        head, _, rest = text.partition("\nTree=")
        params = dict(line.split("=", 1) for line in head.splitlines() if "=" in line)
        obj = params.get("objective", "").split()
        if params.get("num_tree_per_iteration", "1") != "1" or not obj or obj[0] not in ("binary", "regression"):
            raise NotImplementedError(f"unsupported model: objective={params.get('objective')}")
        self.sigmoid = float(next((o.split(":")[1] for o in obj[1:] if o.startswith("sigmoid:")), 1.0)) \
            if obj[0] == "binary" else None
        self.feature_names = params.get("feature_names", "").split()
        self.trees = []
        for block in ("Tree=" + rest).split("\nTree="):
            body = block.split("end of trees")[0]
            kv = dict(line.split("=", 1) for line in body.splitlines() if "=" in line)
            if "num_leaves" in kv:
                self.trees.append(_Tree(kv))

    def num_trees(self):
        return len(self.trees)

    def predict(self, X, raw_score=False):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        raw = np.zeros(len(X))
        for t in self.trees:
            raw += t.predict(X)
        if raw_score or self.sigmoid is None:
            return raw
        return 1.0 / (1.0 + np.exp(-self.sigmoid * raw))


def load(model_file):
    """lightgbm.Booster when the package is importable, otherwise this reader."""
    try:
        import lightgbm as lgb
        return lgb.Booster(model_file=model_file)
    except (ImportError, OSError):      # OSError: lightgbm present but its OpenMP runtime is missing
        return Booster(model_file=model_file)

