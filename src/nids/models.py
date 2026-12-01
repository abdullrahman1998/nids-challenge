"""Phase 2 — model definitions.

Every model exposes the same minimal interface used by training, evaluation and
the dashboard:  ``fit(X, y, w, X_val, y_val, w_val)`` and ``predict_proba(X)``.
``X`` is always the *tree* representation from ``FeaturePipeline.transform``;
the MLP applies the pipeline's scaling internally.
"""
from __future__ import annotations

import time

import numpy as np

from .config import RANDOM_STATE


# ---------------------------------------------------------------- baselines
class RandomForestModel:
    name = "random_forest"

    # Memory-bounded defaults (8 GB RAM): bootstrap half-samples, limited depth,
    # and fewer parallel workers (each worker holds a tree under construction).
    def __init__(self, n_estimators: int = 100, max_depth: int | None = 25, n_jobs: int = 4,
                 min_samples_leaf: int = 2, max_samples: float = 0.5, **kw):
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features="sqrt", max_samples=max_samples, n_jobs=n_jobs,
            random_state=RANDOM_STATE, **kw)

    def fit(self, X, y, w, X_val=None, y_val=None, w_val=None):
        self.model.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class XGBoostModel:
    name = "xgboost"

    def __init__(self, n_classes: int, **params):
        from xgboost import XGBClassifier
        base = dict(n_estimators=1500, learning_rate=0.1, max_depth=10, subsample=0.8,
                    colsample_bytree=0.8, min_child_weight=1, tree_method="hist",
                    max_bin=256, objective="multi:softprob", num_class=n_classes,
                    eval_metric="mlogloss", early_stopping_rounds=40, n_jobs=8,
                    random_state=RANDOM_STATE)
        base.update(params)
        self.model = XGBClassifier(**base)

    def fit(self, X, y, w, X_val=None, y_val=None, w_val=None):
        self.model.fit(X, y, sample_weight=w, eval_set=[(X_val, y_val)],
                       sample_weight_eval_set=[w_val], verbose=100)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class LightGBMModel:
    name = "lightgbm"

    def __init__(self, n_classes: int, **params):
        import lightgbm as lgb
        base = dict(n_estimators=1500, learning_rate=0.1, num_leaves=127, max_depth=-1,
                    min_child_samples=10, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, objective="multiclass",
                    num_class=n_classes, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
        base.update(params)
        self.model = lgb.LGBMClassifier(**base)

    def fit(self, X, y, w, X_val=None, y_val=None, w_val=None):
        import lightgbm as lgb
        self.model.fit(X, y, sample_weight=w, eval_set=[(X_val, y_val)],
                       eval_sample_weight=[w_val],
                       callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)])
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ---------------------------------------------------------------- deep model
def _build_mlp(n_in: int, n_out: int, hidden=(512, 256, 128), dropout: float = 0.2):
    import torch.nn as nn
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class MLPModel:
    """Feed-forward network on log-scaled, standardised flow features.

    Imbalance is handled by per-sample loss weights (the same tempered class
    weights the tree models use). Early stopping on weighted validation macro-F1.
    """
    name = "mlp"

    def __init__(self, n_classes: int, pipeline, hidden=(512, 256, 128), dropout=0.2,
                 lr=1e-3, batch_size=4096, max_epochs=30, patience=6, threads: int | None = None):
        self.n_classes = n_classes
        self.pipeline = pipeline
        self.hidden, self.dropout = tuple(hidden), dropout
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience = max_epochs, patience
        self.threads = threads
        self.state_dict = None
        self.n_in = None

    def _scale(self, X):
        Z = np.sign(X) * np.log1p(np.abs(X))
        return ((Z - self.pipeline.mean_) / self.pipeline.std_).astype(np.float32)

    def fit(self, X, y, w, X_val=None, y_val=None, w_val=None):
        import torch
        from sklearn.metrics import f1_score
        if self.threads:
            torch.set_num_threads(self.threads)
        torch.manual_seed(RANDOM_STATE)
        Xs, Xv = torch.from_numpy(self._scale(X)), torch.from_numpy(self._scale(X_val))
        yt = torch.from_numpy(np.array(y, dtype=np.int64))
        wt = torch.from_numpy((w / w.mean()).astype(np.float32))
        self.n_in = Xs.shape[1]
        net = _build_mlp(self.n_in, self.n_classes, self.hidden, self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.max_epochs * int(np.ceil(len(Xs) / self.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        best, best_state, bad = -1.0, None, 0
        for epoch in range(self.max_epochs):
            t0 = time.time()
            net.train()
            perm = torch.randperm(len(Xs))
            total = 0.0
            for i in range(0, len(Xs), self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                wb = wt[idx]
                loss = (loss_fn(net(Xs[idx]), yt[idx]) * wb).sum() / wb.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            pred = self._predict_tensor(net, Xv).argmax(1)
            f1 = f1_score(y_val, pred, average="macro", sample_weight=w_val)
            print(f"  epoch {epoch+1:02d} loss {total/len(Xs):.4f} val-macroF1 {f1:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if f1 > best + 1e-4:
                best, bad = f1, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.state_dict = best_state
        self._net = None
        return self

    @staticmethod
    def _predict_tensor(net, Xt, bs: int = 65536):
        import torch
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), bs):
                out.append(torch.softmax(net(Xt[i:i + bs]), dim=1))
        return torch.cat(out).numpy()

    def _get_net(self):
        if getattr(self, "_net", None) is None:
            net = _build_mlp(self.n_in, self.n_classes, self.hidden, self.dropout)
            net.load_state_dict(self.state_dict)
            self._net = net
        return self._net

    def predict_proba(self, X):
        import torch
        return self._predict_tensor(self._get_net(), torch.from_numpy(self._scale(X)))

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_net"] = None
        return d


class EnsembleModel:
    """Weighted soft-voting over fitted member models."""
    name = "ensemble"

    def __init__(self, members: list, weights: list[float]):
        self.members = members
        self.weights = np.asarray(weights, dtype=np.float64) / np.sum(weights)

    def predict_proba(self, X):
        return sum(wt * m.predict_proba(X) for m, wt in zip(self.members, self.weights))
