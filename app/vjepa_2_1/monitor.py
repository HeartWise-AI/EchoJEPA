# app/vjepa_2_1/monitor.py

"""Periodic feature monitor for V-JEPA 2.1 pretraining (`diagnostics.monitor`).

The pretraining loss is not a progress signal for an EMA-teacher JEPA (it can rise while the features
improve), and the per-batch `features/effective_rank` is capped at
(clips per GPU - 1). Every `every_steps` updates, the monitor therefore encodes one FIXED set of
clips (`clips`, a few thousand, never seen as evaluation patients by the downstream benchmarks)
with the frozen teacher, exactly as the frozen probes see it (last layer, final norm, eval mode,
deterministic centre crop), mean-pools each clip and measures the bank of clip features:

  - spectrum: RankMe (Garrido et al. 2023), alpha-ReQ eigenspectrum decay (Agrawal et al. 2022),
    top-eigenvalue share, participation ratio;
  - geometry: mean cosine between clips, uniformity (Wang & Isola 2020), per-dimension spread of
    the unit-normalised features (SimSiam's collapse check);
  - LiDAR (Thilak et al. 2024): rank of the between-clip vs within-clip covariance of the
    STUDENT's features of several masked views of each clip, the label-free metric validated on
    I-JEPA; views are masks drawn like the training masks, the same ones at every evaluation;
  - token effective rank: the rank of the tokens within a clip (dense features can degrade while
    pooled ones improve);
  - drift: cosine and linear CKA between this bank and the previous evaluation's (how much the
    representation still moves);
  - optionally, a cheap label probe (`labels`): kNN and ridge (EF), kNN and ridge classifier (view)
    fit on one labelled half and scored on the other. This is a TREND MONITOR on training-split
    patients, not a reported result: the decisive check remains the frozen attentive probe on
    saved checkpoints.

Each rank encodes a deterministic shard of the clips; the features are gathered and rank 0
computes the metrics. The models are put in eval mode under `no_grad` and restored, and every
random state (Python, NumPy, torch CPU and CUDA) is restored afterwards, so training is unchanged.

Messages and logged values hold counts and metrics only, never clip paths.
"""

import csv
import hashlib
import math
import os
import random
import time
from logging import getLogger

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from src.utils.checkpoint_loader import load_weights

logger = getLogger()

# Written by rank 0 in the run folder.
MONITOR_FILE = "monitor.csv"
MONITOR_STATE_FILE = "monitor_state.pt"

# Columns of MONITOR_FILE after `step`, and the W&B keys under `monitor/`; NaN when not measured.
MONITOR_COLUMNS = (
    "clips", "clips_failed", "seconds",
    "rankme", "rankme_frac", "alpha_req", "top_eig_share", "participation_ratio",
    "mean_cosine", "uniformity", "feature_std",
    "lidar", "token_effective_rank",
    "drift_cosine", "cka_prev",
    "probe/ef_knn_mae", "probe/ef_knn_r", "probe/ef_ridge_mae", "probe/ef_ridge_r", "probe/ef_const_mae",
    "probe/view_knn_acc", "probe/view_knn_bacc", "probe/view_ridge_acc", "probe/view_ridge_bacc",
    "probe/view_majority_acc",
    "plateau",
)

# Metrics the plateau notice can track, and the direction in which they improve.
PLATEAU_DIRECTIONS = {
    "rankme": "max", "lidar": "max", "token_effective_rank": "max", "participation_ratio": "max",
    "probe/ef_knn_mae": "min", "probe/ef_ridge_mae": "min",
    "probe/ef_knn_r": "max", "probe/ef_ridge_r": "max",
    "probe/view_knn_acc": "max", "probe/view_ridge_acc": "max",
    "probe/view_knn_bacc": "max", "probe/view_ridge_bacc": "max",
}

PLACEHOLDER_PREFIX = "/your_"
LABEL_SPLITS = ("fit", "score")
# Fewer labelled clips than this in a split disables nothing silently: the run refuses to start.
MIN_LABELLED_PER_SPLIT = 10
# Archive paths are <root>/<year>/<patient>/<study>/<file>, as in src/datasets/utils/exclusion_check.py.
PATIENT_DEPTH = 3


# --------------------------------------------------------------------------- #
#  Metrics on a bank of features (pure functions, any device; float64 inside)
# --------------------------------------------------------------------------- #


def _entropy_rank(values, eps=1e-7):
    """exp(entropy) of the distribution values / sum(values) (+ eps); 0 for an all-zero spectrum."""
    values = values.double().clamp(min=0)
    total = values.sum()
    if not total > 0:
        return 0.0
    p = values / total + eps
    return float(torch.exp(-(p * p.log()).sum()))


def rankme(features, eps=1e-7):
    """RankMe (Garrido et al. 2023, Eq. 1): exp of the entropy of the normalised singular values of
    the feature matrix [N, D]. The features are centred first (as the per-batch `effective_rank`),
    so the mean direction that every mean-pooled LayerNorm feature shares does not count as one.
    At most min(N - 1, D)."""
    x = features.double()
    x = x - x.mean(dim=0, keepdim=True)
    return _entropy_rank(torch.linalg.svdvals(x), eps)


def covariance_eigenvalues(features):
    """Eigenvalues of the feature covariance, largest first (float64)."""
    x = features.double()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    return s.pow(2) / max(x.size(0) - 1, 1)


def alpha_req(eigenvalues, fit_start=10, fit_end_frac=0.9, rel_floor=1e-10):
    """alpha-ReQ (Agrawal et al. 2022): minus the slope of log(eigenvalue) against log(index), fitted
    by least squares on indices [fit_start, fit_end_frac * number of non-zero eigenvalues] (1-based).
    The range is ours: alpha depends on it, and the fit means little for a spectrum that is not a
    power law (e.g. collapsed). NaN when fewer than 5 eigenvalues are in range."""
    lam = eigenvalues.double()
    lam = lam[lam > rel_floor * lam.max()] if lam.numel() and lam.max() > 0 else lam[:0]
    end = int(fit_end_frac * lam.numel())
    if end - fit_start + 1 < 5:
        return float("nan")
    k = torch.arange(fit_start, end + 1, dtype=torch.float64, device=lam.device)
    y = lam[fit_start - 1:end].log()
    x = k.log()
    x_c, y_c = x - x.mean(), y - y.mean()
    return float(-(x_c * y_c).sum() / (x_c * x_c).sum())


def participation_ratio(eigenvalues):
    """(sum eigenvalues)^2 / sum eigenvalues^2: the number of directions carrying the variance."""
    lam = eigenvalues.double()
    denom = lam.pow(2).sum()
    return float(lam.sum().pow(2) / denom) if denom > 0 else 0.0


def mean_cosine(features):
    """Mean cosine between different rows (uncentred, as `features/clip_cosine`)."""
    unit = F.normalize(features.double(), dim=1)
    n = unit.size(0)
    if n < 2:
        return float("nan")
    s = unit.sum(dim=0)
    return float((s @ s - n) / (n * (n - 1)))


def uniformity(features, t=2.0, max_rows=4096, chunk=1024):
    """Wang & Isola (2020): log mean over pairs i != j of exp(-t ||u_i - u_j||^2) for the unit-normalised
    rows u (uncentred). From 0 (all identical) down to about -4 (spread over the sphere); lower is more
    uniform. The first `max_rows` rows are used (the bank order is fixed, so the subset is too)."""
    unit = F.normalize(features[:max_rows].double(), dim=1)
    n = unit.size(0)
    if n < 2:
        return float("nan")
    total = torch.zeros((), dtype=torch.float64, device=unit.device)
    for start in range(0, n, chunk):
        block = unit[start:start + chunk]
        sq = (2 - 2 * block @ unit.T).clamp(min=0)
        total = total + torch.exp(-t * sq).sum()
    total = total - n  # the diagonal: exp(0) for each row
    return float(torch.log(total / (n * (n - 1))))


def feature_std(features):
    """SimSiam's collapse check: per-dimension std over rows of the unit-normalised features, averaged
    over dimensions and multiplied by sqrt(D). About 1 for features spread evenly over the sphere,
    0 for a collapse to one point."""
    unit = F.normalize(features.double(), dim=1)
    if unit.size(0) < 2:
        return float("nan")
    return float(unit.std(dim=0).mean() * math.sqrt(unit.size(1)))


def spectrum_metrics(features):
    """All bank metrics that need no labels and no second view."""
    n, d = features.shape
    lam = covariance_eigenvalues(features)
    rank = _entropy_rank(lam.sqrt())  # singular values of the centred features
    cap = max(min(n - 1, d), 1)
    total = lam.sum()
    return {
        "clips": float(n),
        "rankme": rank,
        "rankme_frac": rank / cap,  # of the largest value this bank allows
        "alpha_req": alpha_req(lam),
        "top_eig_share": float(lam[0] / total) if total > 0 else float("nan"),
        "participation_ratio": participation_ratio(lam),
        "mean_cosine": mean_cosine(features),
        "uniformity": uniformity(features),
        "feature_std": feature_std(features),
    }


def lidar(views, delta_rel=1e-3, eps=1e-7):
    """LiDAR (Thilak et al. 2024, Eq. 1-4). `views` [n, q, D]: q embeddings (views) of each of n clips
    (surrogate classes). Sigma_b: covariance of the class means; Sigma_w: within-class covariance plus
    delta * I, with delta = `delta_rel` * trace(Sigma_w) / D (relative, so the value does not depend on
    the feature scale; the paper only says "small"). LiDAR is the entropy rank of the eigenvalues of
    Sigma_w^-1/2 Sigma_b Sigma_w^-1/2; at most min(n - 1, D)."""
    v = views.double()
    n, q, d = v.shape
    if n < 2 or q < 2:
        return float("nan")
    means = v.mean(dim=1)
    centred_means = means - means.mean(dim=0, keepdim=True)
    sigma_b = centred_means.T @ centred_means / n
    within = (v - means[:, None, :]).reshape(n * q, d)
    sigma_w = within.T @ within / (n * q)
    delta = delta_rel * float(torch.trace(sigma_w)) / d
    if not delta > 0:
        return 0.0
    w_vals, w_vecs = torch.linalg.eigh(sigma_w + delta * torch.eye(d, dtype=v.dtype, device=v.device))
    inv_sqrt = w_vecs @ torch.diag(w_vals.clamp(min=1e-30).rsqrt()) @ w_vecs.T
    lam = torch.linalg.eigvalsh(inv_sqrt @ sigma_b @ inv_sqrt)
    return _entropy_rank(lam, eps)


def token_effective_ranks(tokens, valid=None):
    """Entropy rank of the centred tokens of each clip. tokens [B, N, D]; valid [B, N, 1] or None.
    Padded tokens are left out. Returns a list of B floats (NaN for a clip with < 2 real tokens)."""
    out = []
    for b in range(tokens.size(0)):
        x = tokens[b]
        if valid is not None:
            x = x[valid[b, :, 0] > 0]
        if x.size(0) < 2:
            out.append(float("nan"))
            continue
        x = x.float()
        x = x - x.mean(dim=0, keepdim=True)
        out.append(_entropy_rank(torch.linalg.svdvals(x)))
    return out


def linear_cka(x, y):
    """Linear CKA (Kornblith et al. 2019) between two feature banks of the same rows: 1 when one is a
    rotation and scaling of the other, lower as the geometry changes."""
    x = x.double() - x.double().mean(dim=0, keepdim=True)
    y = y.double() - y.double().mean(dim=0, keepdim=True)
    xty = (x.T @ y).pow(2).sum()
    denom = (x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()
    return float(xty / denom) if denom > 0 else float("nan")


def paired_cosine_drift(x, y):
    """1 - mean cosine between row i of x and row i of y: how far each clip's features moved."""
    return float(1 - F.cosine_similarity(x.double(), y.double(), dim=1).mean())


# --------------------------------------------------------------------------- #
#  Cheap label probe (trend monitor only)
# --------------------------------------------------------------------------- #


def _pearson(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _balanced_accuracy(true, pred):
    recalls = [np.mean(pred[true == c] == c) for c in np.unique(true)]
    return float(np.mean(recalls)) if recalls else float("nan")


def knn_weights(fit, score, k=20, temperature=0.07):
    """(indices [m, k], weights [m, k]) of the k nearest fit rows of each score row by cosine, weighted
    exp(cosine / T) as DINO's kNN evaluation. Both banks are centred by the fit mean first: mean-pooled
    features share a large common direction that would make every cosine high."""
    mean = fit.mean(dim=0, keepdim=True)
    f = F.normalize((fit - mean).double(), dim=1)
    s = F.normalize((score - mean).double(), dim=1)
    k = min(int(k), f.size(0))
    sims, idx = (s @ f.T).topk(k, dim=1)
    w = torch.exp(sims / temperature)
    return idx, w / w.sum(dim=1, keepdim=True)


def knn_regression(fit, y_fit, score, k=20, temperature=0.07):
    idx, w = knn_weights(fit, score, k, temperature)
    y = torch.as_tensor(y_fit, dtype=torch.float64, device=w.device)
    return (w * y[idx]).sum(dim=1).cpu().numpy()


def knn_classification(fit, c_fit, score, n_classes, k=20, temperature=0.07):
    idx, w = knn_weights(fit, score, k, temperature)
    c = torch.as_tensor(c_fit, dtype=torch.long, device=w.device)
    votes = torch.zeros(score.size(0), n_classes, dtype=torch.float64, device=w.device)
    votes.scatter_add_(1, c[idx], w)
    return votes.argmax(dim=1).cpu().numpy()


ALPHAS = tuple(10.0 ** e for e in np.arange(-3, 5.5, 0.5))


def _ridge_fit(x_fit, Y, select):
    """Ridge on standardised features with the penalty chosen by leave-one-out on the fit rows
    (closed form through the SVD; the intercept is the fit mean, so the leave-one-out is approximate).
    `select(loo_predictions) -> loss` picks the penalty. Returns predict(x) -> [m, C] numpy."""
    mu, sd = x_fit.mean(dim=0, keepdim=True), x_fit.std(dim=0, keepdim=True).clamp(min=1e-6)
    x = ((x_fit - mu) / sd).double()
    y_mean = Y.mean(dim=0, keepdim=True)
    yc = Y - y_mean
    u, s, vt = torch.linalg.svd(x, full_matrices=False)
    uty = u.T @ yc
    s2 = s.pow(2)
    best = None
    for alpha in ALPHAS:
        a = alpha * x.size(0)  # scale the penalty with the number of rows
        shrink = s2 / (s2 + a)
        fitted = u @ (shrink[:, None] * uty)
        h = (u.pow(2) * shrink).sum(dim=1, keepdim=True)
        loo = yc - (yc - fitted) / (1 - h).clamp(min=1e-6) + y_mean
        loss = select(loo)
        if best is None or loss < best[0]:
            best = (loss, a)
    a = best[1]
    coef = vt.T @ ((s / (s2 + a))[:, None] * uty)

    def predict(x_new):
        z = ((x_new - mu) / sd).double()
        return (z @ coef + y_mean).cpu().numpy()

    return predict


def ridge_regression(fit, y_fit, score):
    y = torch.as_tensor(np.asarray(y_fit, dtype=float), dtype=torch.float64, device=fit.device)[:, None]
    predict = _ridge_fit(fit, y, lambda loo: float((loo - y).abs().mean()))
    return predict(score)[:, 0]


def ridge_classification(fit, c_fit, score, n_classes):
    c = torch.as_tensor(np.asarray(c_fit), dtype=torch.long, device=fit.device)
    onehot = F.one_hot(c, n_classes).double()
    predict = _ridge_fit(fit, onehot, lambda loo: -float((loo.argmax(dim=1) == c).double().mean()))
    return predict(score).argmax(axis=1)


def probe_metrics(bank, labels, k=20, temperature=0.07):
    """Probe metrics on the bank [N, D] (rows in manifest order) for `labels` (a `MonitorLabels`).
    Returns a dict of `probe/...` values; rows whose clip failed to load are NaN in `bank` and left out."""
    out = {}
    ok = torch.isfinite(bank).all(dim=1).cpu().numpy()
    for task in ("ef", "view"):
        rows = labels.rows.get(task)
        if rows is None:
            continue
        fit = np.array([i for i in rows["fit"] if ok[i]], dtype=np.int64)
        score = np.array([i for i in rows["score"] if ok[i]], dtype=np.int64)
        if fit.size < 2 or score.size < 1:
            continue
        x_fit = bank[torch.as_tensor(fit, device=bank.device)]
        x_score = bank[torch.as_tensor(score, device=bank.device)]
        if task == "ef":
            y_fit, y_score = labels.ef[fit], labels.ef[score]
            knn = knn_regression(x_fit, y_fit, x_score, k, temperature)
            ridge = ridge_regression(x_fit, y_fit, x_score)
            out.update({
                "probe/ef_knn_mae": float(np.abs(knn - y_score).mean()),
                "probe/ef_knn_r": _pearson(knn, y_score),
                "probe/ef_ridge_mae": float(np.abs(ridge - y_score).mean()),
                "probe/ef_ridge_r": _pearson(ridge, y_score),
                "probe/ef_const_mae": float(np.abs(y_fit.mean() - y_score).mean()),
            })
        else:
            c_fit, c_score = labels.view[fit], labels.view[score]
            n_classes = len(labels.view_classes)
            knn = knn_classification(x_fit, c_fit, x_score, n_classes, k, temperature)
            ridge = ridge_classification(x_fit, c_fit, x_score, n_classes)
            majority = np.bincount(c_fit, minlength=n_classes).argmax()
            out.update({
                "probe/view_knn_acc": float((knn == c_score).mean()),
                "probe/view_knn_bacc": _balanced_accuracy(c_score, knn),
                "probe/view_ridge_acc": float((ridge == c_score).mean()),
                "probe/view_ridge_bacc": _balanced_accuracy(c_score, ridge),
                "probe/view_majority_acc": float((c_score == majority).mean()),
            })
    return out


# --------------------------------------------------------------------------- #
#  Plateau notice
# --------------------------------------------------------------------------- #


class PlateauTracker:
    """Flags a plateau (a notice, never a stop): none of the tracked metrics improved, over the last
    `window` evaluations, on its best value before them by more than `min_rel_improvement` (relative).
    Metrics without a finite value are ignored; with no tracked value at all there is no plateau.
    `update` returns (plateau, newly): `newly` is True on the evaluation where the plateau begins."""

    def __init__(self, metrics=("rankme", "probe/ef_ridge_mae"), window=5, min_rel_improvement=0.01):
        unknown = [m for m in metrics if m not in PLATEAU_DIRECTIONS]
        if unknown:
            raise ValueError(f"monitor.plateau.metrics {unknown} are not trackable; choose from "
                             f"{sorted(PLATEAU_DIRECTIONS)}.")
        if int(window) < 1:
            raise ValueError(f"monitor.plateau.window must be at least 1, got {window!r}.")
        if not float(min_rel_improvement) >= 0:
            raise ValueError(f"monitor.plateau.min_rel_improvement must be >= 0, got {min_rel_improvement!r}.")
        self.metrics = list(metrics)
        self.window = int(window)
        self.min_rel_improvement = float(min_rel_improvement)
        self.history = []  # [(step, {metric: value})]
        self.plateau = False

    def improved(self, metric):
        """True/False whether `metric` improved within the window; None without enough values."""
        values = [h[metric] for _, h in self.history if math.isfinite(h.get(metric, float("nan")))]
        if len(values) < self.window + 1:
            return None
        before, recent = values[:-self.window], values[-self.window:]
        if PLATEAU_DIRECTIONS[metric] == "max":
            ref, new = max(before), max(recent)
            gain = new - ref
        else:
            ref, new = min(before), min(recent)
            gain = ref - new
        return gain > self.min_rel_improvement * max(abs(ref), 1e-12)

    def update(self, step, values):
        # A step evaluated again (a restart re-running steps) replaces that evaluation and later ones.
        self.history = [(s, v) for s, v in self.history if s < int(step)]
        self.history.append((int(step), {m: float(values.get(m, float("nan"))) for m in self.metrics}))
        verdicts = [self.improved(m) for m in self.metrics]
        known = [v for v in verdicts if v is not None]
        plateau = bool(known) and not any(known)
        newly = plateau and not self.plateau
        self.plateau = plateau
        return plateau, newly

    def state_dict(self):
        return {"history": self.history, "plateau": self.plateau}

    def load_state_dict(self, state, before_step=None):
        """Restore the history, keeping only evaluations at or before `before_step` (a restart resumes
        an earlier checkpoint and re-runs the later steps)."""
        history = [(int(s), dict(v)) for s, v in state.get("history", [])]
        if before_step is not None:
            history = [(s, v) for s, v in history if s <= before_step]
        self.history = [(s, {m: v.get(m, float("nan")) for m in self.metrics}) for s, v in history]
        self.plateau = False
        if self.history:  # recompute the flag for the kept history without signalling a new plateau
            kept, self.history = self.history, []
            for s, v in kept:
                self.update(s, v)


# --------------------------------------------------------------------------- #
#  Alerts
# --------------------------------------------------------------------------- #


def send_alert(run, title, text, level="WARN"):
    """`wandb.alert` on `run`; a no-op when W&B is off, and a warning (never an error) when it fails.
    The text must hold metrics only (W&B forwards it by e-mail or Slack)."""
    if run is None:
        return False
    try:
        run.alert(title=title[:63], text=text, level=level)
        return True
    except Exception as e:
        logger.warning(f"W&B alert not sent ({type(e).__name__}): {title}")
        return False


# --------------------------------------------------------------------------- #
#  Configuration and input files
# --------------------------------------------------------------------------- #


class MonitorConfig:
    """`diagnostics.monitor`. Absent, or `enabled: false`: no monitor (`from_config` returns None)."""

    KEYS = ("enabled", "clips", "labels", "every_steps", "at_start", "batch_size", "num_workers",
            "lidar_clips", "lidar_views", "token_rank_clips", "knn_k", "knn_temperature", "plateau")
    PLATEAU_KEYS = ("enabled", "metrics", "window", "min_rel_improvement")

    def __init__(self, clips=None, labels=None, every_steps=1000, at_start=True, batch_size=32, num_workers=4,
                 lidar_clips=1024, lidar_views=8, token_rank_clips=256, knn_k=20, knn_temperature=0.07,
                 plateau=None):
        for key, value in (("clips", clips), ("labels", labels)):
            if value is None:
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"diagnostics.monitor.{key} must be a file path, got {value!r}.")
            if value.startswith(PLACEHOLDER_PREFIX):
                raise ValueError(f"diagnostics.monitor.{key} is still the placeholder {value!r}; set the "
                                 "monitor file built from training patients, or set monitor.enabled: false.")
        if clips is None:
            raise ValueError("diagnostics.monitor.clips is required when the monitor is enabled.")
        for key, value, low in (("every_steps", every_steps, 1), ("batch_size", batch_size, 1),
                                ("num_workers", num_workers, 0), ("lidar_clips", lidar_clips, 0),
                                ("lidar_views", lidar_views, 2), ("token_rank_clips", token_rank_clips, 0),
                                ("knn_k", knn_k, 1)):
            if int(value) != value or int(value) < low:
                raise ValueError(f"diagnostics.monitor.{key} must be an integer >= {low}, got {value!r}.")
        if not float(knn_temperature) > 0:
            raise ValueError(f"diagnostics.monitor.knn_temperature must be positive, got {knn_temperature!r}.")
        self.clips, self.labels = clips, labels
        self.every_steps, self.at_start = int(every_steps), bool(at_start)
        self.batch_size, self.num_workers = int(batch_size), int(num_workers)
        self.lidar_clips, self.lidar_views = int(lidar_clips), int(lidar_views)
        self.token_rank_clips = int(token_rank_clips)
        self.knn_k, self.knn_temperature = int(knn_k), float(knn_temperature)
        plateau = dict(plateau or {})
        unknown = set(plateau) - set(self.PLATEAU_KEYS)
        if unknown:
            raise ValueError(f"Unknown diagnostics.monitor.plateau keys {sorted(unknown)}.")
        self.plateau = None
        if plateau.get("enabled", True):
            self.plateau = PlateauTracker(**{k: v for k, v in plateau.items() if k != "enabled"})

    @classmethod
    def from_config(cls, cfg):
        if not cfg:
            return None
        unknown = set(cfg) - set(cls.KEYS)
        if unknown:
            raise ValueError(f"Unknown diagnostics.monitor keys {sorted(unknown)}; expected some of {list(cls.KEYS)}.")
        if not cfg.get("enabled", False):
            return None
        return cls(**{k: v for k, v in cfg.items() if k != "enabled"})


def read_clip_paths(manifest):
    """Video paths of a `<path> <label>` manifest (the training format; `::` accepted), in order."""
    paths = []
    with open(manifest) as f:
        for raw in f:
            line = raw.strip()
            if line:
                paths.append(line.split("::", 1)[0].strip() if "::" in line else line.split(None, 1)[0])
    return paths


def sha256_lines(lines):
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode())
        h.update(b"\n")
    return h.hexdigest()


def patient_of(path, depth=PATIENT_DEPTH):
    parts = path.replace("\\", "/").rstrip("/").split("/")
    return parts[-depth] if len(parts) >= depth else None


class MonitorLabels:
    """The monitor's labels file: a CSV with a header and the columns
      - `path`: a video path of the monitor clips manifest (each at most once);
      - `split`: `fit` (the probe is fitted on it) or `score` (it is measured on it);
      - `ef`: ejection fraction in percent (0-100), empty when unknown; and/or
      - `view`: view class name, empty when unknown;
      - `patient_id` (optional): when absent the patient is the folder 3 levels above the file.
    At least one of `ef` and `view`. No patient may be in both splits. Every task present needs at least
    `MIN_LABELLED_PER_SPLIT` labelled clips per split. Errors give counts only, never identifiers.
    """

    def __init__(self, path, clip_paths):
        import pandas as pd

        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        name = os.path.basename(path)
        missing = {"path", "split"} - set(table.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}.")
        tasks = [t for t in ("ef", "view") if t in table.columns]
        if not tasks:
            raise ValueError(f"{name}: needs an `ef` and/or a `view` column.")
        index = {p: i for i, p in enumerate(clip_paths)}
        if len(index) != len(clip_paths):
            raise ValueError("The monitor clips manifest lists a video more than once.")
        paths = table["path"].str.strip()
        if paths.duplicated().any():
            raise ValueError(f"{name}: {int(paths.duplicated().sum())} paths are listed more than once.")
        unknown = ~paths.isin(index)
        if unknown.any():
            raise ValueError(f"{name}: {int(unknown.sum())} paths are not in the monitor clips manifest.")
        split = table["split"].str.strip().str.lower()
        bad_split = ~split.isin(LABEL_SPLITS)
        if bad_split.any():
            raise ValueError(f"{name}: {int(bad_split.sum())} rows have a split other than {LABEL_SPLITS}.")
        if "patient_id" in table.columns:
            patients = table["patient_id"].str.strip()
        else:
            patients = paths.map(patient_of)
        if (patients.isna() | (patients == "")).any():
            raise ValueError(f"{name}: {int((patients.isna() | (patients == '')).sum())} rows have no patient.")
        fit_p, score_p = set(patients[split == "fit"]), set(patients[split == "score"])
        if fit_p & score_p:
            raise ValueError(f"{name}: {len(fit_p & score_p)} patients are in both the fit and score splits; "
                             "split by patient.")

        n = len(clip_paths)
        self.rows, self.ef, self.view, self.view_classes = {}, np.full(n, np.nan), np.full(n, -1), []
        if "ef" in tasks:
            text = table["ef"].str.strip()
            has = text != ""
            values = pd.to_numeric(text[has], errors="coerce")
            if values.isna().any() or ((values < 0) | (values > 100)).any():
                raise ValueError(f"{name}: {int((values.isna() | (values < 0) | (values > 100)).sum())} `ef` "
                                 "values are not numbers in [0, 100].")
            rows = paths[has].map(index).to_numpy()
            self.ef[rows] = values.to_numpy(dtype=float)
            self.rows["ef"] = self._split_rows(rows, split[has].to_numpy(), "ef", name)
        if "view" in tasks:
            text = table["view"].str.strip()
            has = text != ""
            self.view_classes = sorted(set(text[has]))
            if len(self.view_classes) < 2:
                raise ValueError(f"{name}: `view` needs at least 2 classes.")
            code = {c: i for i, c in enumerate(self.view_classes)}
            rows = paths[has].map(index).to_numpy()
            self.view[rows] = text[has].map(code).to_numpy()
            self.rows["view"] = self._split_rows(rows, split[has].to_numpy(), "view", name)

    @staticmethod
    def _split_rows(rows, split, task, name):
        out = {s: np.sort(rows[split == s]) for s in LABEL_SPLITS}
        for s in LABEL_SPLITS:
            if out[s].size < MIN_LABELLED_PER_SPLIT:
                raise ValueError(f"{name}: only {out[s].size} `{task}` labels in split `{s}`; at least "
                                 f"{MIN_LABELLED_PER_SPLIT} are needed (a few hundred are recommended).")
        return out

    def counts(self):
        return {task: {s: int(r[s].size) for s in LABEL_SPLITS} for task, r in self.rows.items()}


def count_in_manifests(clip_paths, manifests):
    """How many monitor clips also appear in the training manifests (for the log); None when a manifest
    cannot be read here (the training loader reports that itself)."""
    wanted, found = set(clip_paths), set()
    try:
        for manifest in manifests:
            for path in read_clip_paths(manifest):
                if path in wanted:
                    found.add(path)
    except OSError:
        return None
    return len(found)


# --------------------------------------------------------------------------- #
#  Sharding and gathering
# --------------------------------------------------------------------------- #


def shard_indices(n, rank, world_size):
    """The clips one rank encodes: every `world_size`-th clip from `rank` (deterministic, balanced)."""
    return list(range(rank, n, world_size))


def merge_shards(shards, n):
    """Rebuild the bank in manifest order from every rank's result.

    shards: one dict per rank with `indices` (list of int), `features` [n_r, D] (rows of clips that
    failed hold NaN), and optionally `lidar` {index: [q, D]} and `token_ranks` {index: float}.
    Returns (bank [n, D] with NaN rows for clips nobody encoded, lidar views [m, q, D] in index order
    or None, token ranks list)."""
    dim = next((s["features"].size(1) for s in shards if s["features"].numel()), None)
    if dim is None:
        raise ValueError("No rank returned any features.")
    bank = torch.full((n, dim), float("nan"), dtype=torch.float32)
    seen = set()
    lidar_views, token_ranks = {}, {}
    for s in shards:
        idx = list(s["indices"])
        if seen & set(idx):
            raise ValueError("Two ranks encoded the same clip.")
        seen |= set(idx)
        if idx:
            bank[torch.as_tensor(idx)] = s["features"].float().cpu()
        lidar_views.update(s.get("lidar") or {})
        token_ranks.update(s.get("token_ranks") or {})
    views = None
    if lidar_views:
        views = torch.stack([lidar_views[i].float().cpu() for i in sorted(lidar_views)])
    return bank, views, [token_ranks[i] for i in sorted(token_ranks)]


def gather_objects(obj):
    """Every rank's `obj`, in rank order (a list of one outside distributed runs)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        out = [None] * dist.get_world_size()
        dist.all_gather_object(out, obj)
        return out
    return [obj]


# --------------------------------------------------------------------------- #
#  Clips
# --------------------------------------------------------------------------- #


class MonitorClips(torch.utils.data.Dataset):
    """The monitor clips of one rank, decoded deterministically: the first window of each video at the
    training frame rate and clip length (`random_clip_sampling=False`), the frozen probes' evaluation
    transform (short side resize, centre crop). A video that fails to load gives a zero clip flagged
    `ok = False` instead of another video, so every row stays the clip of its manifest line.
    Items: (clip [C, T, H, W], clip_indices [T] with -1 for black padding, manifest index, ok)."""

    def __init__(self, manifest, indices, frames, fps, crop_size, temporal_padding="black", square=None,
                 normalize=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), fractional_frame_step=False):
        from evals.video_classification_frozen.utils import make_transforms
        from src.datasets.video_dataset import VideoDataset

        self.videos = VideoDataset(
            data_paths=[manifest], frames_per_clip=frames, dataset_fpcs=[frames], fps=fps, frame_step=None,
            random_clip_sampling=False, allow_clip_overlap=False, temporal_padding=temporal_padding,
            fractional_frame_step=fractional_frame_step,
            transform=make_transforms(training=False, crop_size=crop_size, normalize=normalize, square=square),
        )
        self.indices = list(indices)
        self.frames, self.crop_size = frames, crop_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        try:
            loaded = self.videos.get_item_video(index)
        except Exception:
            loaded = None
        if not loaded:
            return (torch.zeros(3, self.frames, self.crop_size, self.crop_size),
                    torch.full((self.frames,), -1, dtype=torch.long), index, False)
        buffer, _, clip_indices = loaded
        clip = buffer[0]
        while isinstance(clip, (list, tuple)):  # the evaluation transform returns a list of views
            clip = clip[0]
        return clip, torch.as_tensor(np.asarray(clip_indices[0]), dtype=torch.long), index, True


def make_monitor_dataset(**kwargs):
    """Factory, so tests can substitute clips without video files."""
    return MonitorClips(**kwargs)


# --------------------------------------------------------------------------- #
#  The monitor
# --------------------------------------------------------------------------- #


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


class _EvalMode:
    """Put modules in eval mode and restore each submodule's own flag afterwards."""

    def __init__(self, *models):
        self.flags = [(m, m.training) for model in models for m in model.modules()]

    def __enter__(self):
        for m, _ in self.flags:
            m.training = False

    def __exit__(self, *exc):
        for m, flag in self.flags:
            m.training = flag


class _RandomStates:
    """Restore the Python, NumPy and torch (CPU and current CUDA device) random states on exit."""

    def __enter__(self):
        self.py, self.np = random.getstate(), np.random.get_state()
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
        return self

    def __exit__(self, *exc):
        random.setstate(self.py)
        np.random.set_state(self.np)
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)


def _write_atomically(obj, path):
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class FeatureMonitor:
    """Runs the monitor inside the trainer. Build it on every rank; `due` and `evaluate` must be called
    at the same steps on every rank (evaluate gathers across ranks). `evaluate` returns the metrics on
    rank 0 and None on the other ranks, and never raises for a monitor failure: it logs a warning and
    skips that evaluation on every rank."""

    def __init__(self, config, folder, rank, world_size, device, embed_dim, frames, fps, crop_size,
                 patch_size, tubelet_size, temporal_padding="black", square=None, cfgs_mask=None,
                 dtype=torch.float32, mixed_precision=False, start_step=0, fractional_frame_step=False):
        self.cfg = config
        self.folder, self.rank, self.world_size, self.device = folder, rank, world_size, device
        self.embed_dim, self.frames = embed_dim, frames
        self.grid = crop_size // patch_size
        self.tubelet = tubelet_size
        self.dtype, self.mixed_precision = dtype, mixed_precision
        self.paths = read_clip_paths(config.clips)
        if len(self.paths) < 2:
            raise ValueError("The monitor clips manifest needs at least 2 clips.")
        self.n = len(self.paths)
        self.clips_sha256 = sha256_lines(self.paths)
        self.labels = MonitorLabels(config.labels, self.paths) if config.labels else None
        if self.n < 2 * embed_dim:
            logger.warning(f"Monitor: {self.n} clips for {embed_dim}-dimensional features; RankMe is capped at "
                           f"{self.n - 1}. Use at least {2 * embed_dim} (4096 recommended).")
        self.indices = shard_indices(self.n, rank, world_size)
        self.lidar_cut = min(config.lidar_clips, self.n)
        self.token_cut = min(config.token_rank_clips, self.n)
        self.mask_cfgs = list(cfgs_mask or [])
        self._mask_generators = {}
        self.crop_size, self.patch_size = crop_size, patch_size
        dataset = make_monitor_dataset(
            manifest=config.clips, indices=self.indices, frames=frames, fps=fps, crop_size=crop_size,
            temporal_padding=temporal_padding, square=square,
            # The training run's clip sampling (src/datasets/utils/frame_sampling.py), as its probes read clips.
            fractional_frame_step=fractional_frame_step)
        kwargs = dict(batch_size=config.batch_size, shuffle=False, drop_last=False, num_workers=config.num_workers)
        if config.num_workers > 0:
            kwargs.update(persistent_workers=True, prefetch_factor=2)
        self.loader = torch.utils.data.DataLoader(dataset, **kwargs)
        self.previous = None  # (step, bank) of the last evaluation, rank 0
        self.csv_path = os.path.join(folder, MONITOR_FILE)
        self.state_path = os.path.join(folder, MONITOR_STATE_FILE)
        if rank == 0:
            self._load_state(start_step)
            if self.labels is not None:
                logger.info(f"Monitor labels: {self.labels.counts()}")
            logger.info(f"Monitor: {self.n} clips, every {config.every_steps} updates.")

    # -- schedule

    def due(self, updates, last=False):
        """Evaluate after `updates` optimizer updates: every `every_steps` and after the last one."""
        return updates > 0 and (updates % self.cfg.every_steps == 0 or last)

    # -- state

    def _load_state(self, start_step):
        if not os.path.exists(self.state_path):
            return
        try:
            # Plain values and tensors only: read without unpickling code, as every checkpoint read is.
            state = load_weights(self.state_path, map_location="cpu")
        except Exception as e:
            logger.warning(f"Monitor state not read ({type(e).__name__}); starting a new history.")
            return
        if state.get("clips_sha256") != self.clips_sha256:
            logger.warning("Monitor state is for another clip set; starting a new history.")
            return
        if self.cfg.plateau is not None and "plateau" in state:
            self.cfg.plateau.load_state_dict(state["plateau"], before_step=start_step)
        if state.get("previous") is not None and state["previous"][0] <= start_step:
            self.previous = (state["previous"][0], state["previous"][1].float())

    def _save_state(self):
        state = {"clips_sha256": self.clips_sha256,
                 "previous": None if self.previous is None else (self.previous[0], self.previous[1].half()),
                 "plateau": None if self.cfg.plateau is None else self.cfg.plateau.state_dict()}
        _write_atomically(state, self.state_path)

    # -- encoding

    def _views_masks(self, batch_size, view):
        """Encoder (context) masks of LiDAR view `view` for a batch: drawn like the training masks of the
        mask block `view % blocks`, from a seed fixed by the view and the rank, so every evaluation uses
        the same views."""
        from src.masks.multiseq_multiblock3d import _MaskGenerator

        block = view % len(self.mask_cfgs)
        if block not in self._mask_generators:
            m = self.mask_cfgs[block]
            self._mask_generators[block] = _MaskGenerator(
                crop_size=self.crop_size, num_frames=self.frames, spatial_patch_size=self.patch_size,
                temporal_patch_size=self.tubelet, spatial_pred_mask_scale=m.get("spatial_scale"),
                temporal_pred_mask_scale=m.get("temporal_scale"), aspect_ratio=m.get("aspect_ratio"),
                npred=m.get("num_blocks"), max_context_frames_ratio=m.get("max_temporal_keep", 1.0),
                max_keep=m.get("max_keep", None), full_complement=m.get("full_complement", False),
                pred_full_complement=m.get("pred_full_complement", False), inv_block=m.get("inv_block", False),
            )
        gen = self._mask_generators[block]
        # The block size is drawn from a seed the generator counts up at each call: set it per view.
        with gen._itr_counter.get_lock():
            gen._itr_counter.value = view - 1
        masks_enc, _ = gen(batch_size)
        return masks_enc

    def _encode_shard(self, target_encoder, encoder):
        from app.vjepa_2_1.utils import token_validity
        from src.masks.utils import apply_masks

        teacher = _unwrap(target_encoder)
        teacher = getattr(teacher, "backbone", teacher)
        student = _unwrap(encoder)
        student = getattr(student, "backbone", student)
        feats, idx, failed = [], [], 0
        lidar_views, token_ranks = {}, {}
        use_lidar = self.lidar_cut > 1 and self.mask_cfgs
        autocast = torch.autocast(device_type=self.device.type, dtype=self.dtype,
                                  enabled=self.mixed_precision and self.device.type == "cuda")
        for batch_number, (clips, clip_indices, index, ok) in enumerate(self.loader):
            clips = clips.to(self.device, non_blocking=True)
            valid = token_validity(clip_indices, self.tubelet, self.grid).to(self.device)
            with autocast:
                tokens = teacher(clips, training=False)
            tokens = tokens.float()
            pooled = (tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            pooled[~ok.to(self.device)] = float("nan")
            failed += int((~ok).sum())
            feats.append(pooled.cpu())
            idx += [int(i) for i in index]

            keep = [b for b, i in enumerate(index.tolist()) if i < self.token_cut and ok[b]]
            if keep:
                ranks = token_effective_ranks(tokens[keep], valid[keep])
                token_ranks.update({int(index[b]): r for b, r in zip(keep, ranks)})

            pick = [b for b, i in enumerate(index.tolist()) if i < self.lidar_cut and ok[b]]
            if use_lidar and pick:
                sub, sub_valid = clips[pick], valid[pick]
                views = []
                for view in range(self.cfg.lidar_views):
                    torch.manual_seed(1_000_003 * (view + 1) + 7919 * self.rank + batch_number)
                    m = self._views_masks(len(pick), view).to(self.device)
                    with autocast:
                        z = student(sub, masks=m, training=False).float()
                    v = apply_masks(sub_valid, [m])
                    views.append((z * v).sum(dim=1) / v.sum(dim=1).clamp(min=1))
                stacked = torch.stack(views, dim=1).cpu()  # [b, q, D]
                lidar_views.update({int(index[b]): stacked[j] for j, b in enumerate(pick)})
        features = torch.cat(feats) if feats else torch.zeros(0, self.embed_dim)
        return {"indices": idx, "features": features, "failed": failed,
                "lidar": lidar_views, "token_ranks": token_ranks}

    # -- evaluation

    def evaluate(self, target_encoder, encoder, step):
        """Encode the clips, gather them on rank 0 and measure. Returns the metrics (rank 0) or None."""
        start = time.time()
        local, error = None, None
        with _RandomStates(), _EvalMode(target_encoder, encoder), torch.no_grad():
            try:
                local = self._encode_shard(target_encoder, encoder)
            except Exception as e:  # one rank failing must not leave the others waiting
                error = e
        shards = gather_objects(None if error is not None else local)
        if any(s is None for s in shards):
            if error is not None:
                logger.warning(f"Monitor encoding failed at step {step} ({type(error).__name__}: {error}); skipped.")
            else:
                logger.warning(f"Monitor encoding failed on another rank at step {step}; skipped.")
            return None
        if self.rank != 0:
            return None
        try:
            with _RandomStates():
                return self._measure(shards, step, start)
        except Exception as e:
            logger.warning(f"Monitor metrics failed at step {step} ({type(e).__name__}: {e}); skipped.")
            return None

    def _measure(self, shards, step, start):
        bank, views, token_ranks = merge_shards(shards, self.n)
        ok = torch.isfinite(bank).all(dim=1)
        good = bank[ok].to(self.device)
        metrics = {"clips": float(int(ok.sum())), "clips_failed": float(sum(s["failed"] for s in shards))}
        if good.size(0) >= 2:
            metrics.update(spectrum_metrics(good))
            metrics["clips"] = float(good.size(0))
        if views is not None and views.size(0) >= 2:
            metrics["lidar"] = lidar(views.to(self.device))
        finite_ranks = [r for r in token_ranks if math.isfinite(r)]
        if finite_ranks:
            metrics["token_effective_rank"] = float(np.mean(finite_ranks))
        if self.previous is not None:
            prev = self.previous[1]
            both = ok & torch.isfinite(prev).all(dim=1)
            if int(both.sum()) >= 2:
                metrics["drift_cosine"] = paired_cosine_drift(bank[both], prev[both])
                metrics["cka_prev"] = linear_cka(bank[both], prev[both])
        if self.labels is not None:
            metrics.update(probe_metrics(bank.to(self.device), self.labels, self.cfg.knn_k,
                                         self.cfg.knn_temperature))
        self.previous = (int(step), bank)
        metrics["plateau_new"] = 0.0
        if self.cfg.plateau is not None:
            plateau, newly = self.cfg.plateau.update(step, metrics)
            metrics["plateau"] = float(plateau)
            metrics["plateau_new"] = float(newly)
        metrics["seconds"] = time.time() - start
        try:
            self._save_state()
        except Exception as e:
            logger.warning(f"Monitor state not saved ({type(e).__name__}).")
        self._write_csv(step, metrics)
        return metrics

    def _write_csv(self, step, metrics):
        new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["step", *MONITOR_COLUMNS])
            writer.writerow([int(step)] + [f"{float(metrics.get(c, float('nan'))):.6g}" for c in MONITOR_COLUMNS])


def wandb_payload(metrics):
    """`monitor/<name>` for every column of MONITOR_COLUMNS that was measured."""
    return {f"monitor/{k}": float(v) for k, v in metrics.items() if k in MONITOR_COLUMNS and math.isfinite(float(v))}


def define_summaries(run, step_metric, names):
    """Keep min, max and last of each metric in the W&B run summary, so runs compare on one table."""
    if run is None:
        return
    for name in names:
        try:
            run.define_metric(name, step_metric=step_metric, summary="min,max,last")
        except Exception as e:
            logger.warning(f"W&B summary for {name} not defined ({type(e).__name__}).")
