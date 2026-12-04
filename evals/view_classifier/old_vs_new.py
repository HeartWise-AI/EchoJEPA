# evals/view_classifier/old_vs_new.py

"""The retrained classifier against the deployed one on the human-labelled clips.

New: one run's pooled out-of-fold predictions (`<runs>/<arm>/pseudo_<p>/oof_predictions.csv`: each clip predicted by
the fold model that never saw it, not by the final model). Old: the deployed 20-class classifier's probabilities stored
in the archive (`<inputs>/pool_old_probs.csv`, from the master metadata; computed on the colour-swapped MP4 files, as
deployed). The human label is the folds table's (after `label_merge`); the old classifier is scored on the human
label's parent among its 20 classes, the new one at its own classes and collapsed to the 20 (probabilities summed over
each parent's children, as the report does). The prefill is the export's `predicted_view` (the clip's archive view at
the draw); a clip predicted `PSAX` had none (not a choice of the form).

Tables written to `--out` (default `<runs>/report_old_vs_new/`); counts and rates only, nothing names a clip or
patient:
- `rates.csv`: per subset (all clips, each upload batch), old and new side by side, each with a 95% bootstrap interval,
  and new minus old with a paired interval: predicted OTHER; predicted OTHER where the human did not say OTHER; human
  OTHER not predicted OTHER; error at the 20 classes. The new model's error at its own classes is added (no old value).
  Each rate twice: on the labelled pool, and weighted to the archive's mix of old predicted views (`*_archive`;
  `metrics.archive_weights` from `<inputs>/archive_counts.json`). The pool was drawn with fixed quotas per old
  predicted view, so the old classifier's raw OTHER count on it is the OTHER quota; only the weighted rates estimate
  how many archive clips each classifier sends to OTHER.
- `per_view.csv`: per human class (granularity `new`: the new model's agreement; the old one's too where the class is
  one of its 20, unchanged) and per parent class (`old`: both, paired difference), with the most frequent wrong
  predictions; `evaluated` = at least `report.min_class_support` labels.
- `prefill.csv` (every `done` row of the export's `label_batches`, `unsure` included) per subset: prefilled rows, kept
  (answer = prefill), changed (to a child of the same parent, e.g. PLAX_ZOOM -> PLAX_ZOOM_AV, or to another parent),
  unsure, with intervals; `prefill_by_view.csv` per prefilled view with the commonest changed answers.
- `by_prefill_outcome.csv`: accuracy and OTHER rate of both classifiers on the scored clips whose prefill was kept,
  changed, or absent. On `kept` clips the old classifier agrees with the human by construction (anchoring); `changed`
  and `not_prefilled` are the clips where the comparison is least biased towards it.
- `old_x_new.csv`: old prediction (rows) x new prediction collapsed to the 20 classes (columns), all scored clips.
- `old_vs_new.md`: the headline tables and the caveats.

Bootstrap: percentile, `report.bootstrap` resamples of the clips, seed `report.seed`, as `metrics.summary` and
`compare_runs` do. A clip stands for a patient: the draw takes at most one clip per patient, and the comparison stops
when the folds table or the export lists a patient twice (`one_clip_per_patient`), where resampling clips would
understate the uncertainty.

    python -m evals.view_classifier.old_vs_new --config CONFIG [--arm arm_b] [--pseudo off] [--out DIR]
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from evals.view_classifier import classes as vc
from evals.view_classifier import labels as vl
from evals.view_classifier import metrics as vm
from evals.view_classifier.io import read_folds, run_dir

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OTHER = "OTHER"
NO_PREFILL = ("", "PSAX")          # the form had no level-less PSAX choice, so PSAX clips were not prefilled
OUTCOMES = ("kept", "changed", "not_prefilled")


def outside_repo(path):
    root, target = os.path.realpath(REPO), os.path.realpath(path)
    if os.path.commonpath([root, target]) == root:
        raise ValueError("--out must be outside the repository.")


def one_clip_per_patient(patient_ids, table):
    """Raise when a patient has several clips: every interval here resamples clips as if each were a patient."""
    ids = pd.Series(patient_ids, dtype=str).str.strip()
    if ids.duplicated().any():
        raise ValueError(f"{int(ids.duplicated().sum())} clips of {table} belong to a patient listed before: the "
                         "intervals resample clips, which stand for patients only with one clip per patient.")


def rate(x, samples, seed):
    """(count, mean, low, high) of a boolean array, percentile bootstrap over its items."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        return 0, float("nan"), float("nan"), float("nan")
    low, high = vm._interval(lambda i: x[i].mean(), len(x), samples, seed)
    return int(x.sum()), float(x.mean()), low, high


def weighted_rate(x, w, samples, seed):
    """(weighted mean, low, high) of a boolean array with clip weights `w`, percentile bootstrap over the clips."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    low, high = vm._interval(lambda i: np.average(x[i], weights=w[i]), len(x), samples, seed)
    return float(np.average(x, weights=w)), low, high


def weighted_paired(a, b, w, samples, seed):
    a, b, w = (np.asarray(v, dtype=float) for v in (a, b, w))
    if not len(a):
        return float("nan"), float("nan"), float("nan")
    low, high = vm._interval(lambda i: np.average(b[i] - a[i], weights=w[i]), len(a), samples, seed)
    return float(np.average(b - a, weights=w)), low, high


def paired(a, b, samples, seed):
    """(mean of b - a, low, high): paired bootstrap of two boolean arrays over the same items."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not len(a):
        return float("nan"), float("nan"), float("nan")
    low, high = vm._interval(lambda i: b[i].mean() - a[i].mean(), len(a), samples, seed)
    return float(b.mean() - a.mean()), low, high


def top_answers(values, k=3):
    counts = pd.Series(values, dtype=str).value_counts()
    return "; ".join(f"{c} {n}" for c, n in counts.head(k).items())


def raw_parent(names, classes, parent, merge):
    """The old-class parent of each raw label name (merged first), '' for unsure or a name outside the list."""
    out = []
    for n in names:
        m = merge.get(n, n)
        out.append(parent[m] if m in parent and m in classes else "")
    return out


def clip_table(cfg, arm, pseudo):
    """(one row per scored clip, counts of clips left out). Columns: label, truth_old, batch, outcome, old_pred,
    new_pred, new_pred_old."""
    p = cfg["paths"]
    classes, parent = vc.from_config(cfg)
    merge = vc.label_map(cfg, classes)            # blocked classes are scored as their parents
    labels = read_folds(p["folds"], classes, merge)
    one_clip_per_patient(labels.patient_id, "the folds table")
    for column in ("global_key", "predicted_view", "human_view"):
        if column not in labels.columns:
            raise ValueError(f"The folds table lacks {column}: it was not written from a label export.")
    oof_path = os.path.join(run_dir(cfg, arm, pseudo), "oof_predictions.csv")
    oof = pd.read_csv(oof_path, dtype={"clip_id": str})
    new_cols = [f"p_{c}" for c in classes]
    t = labels.merge(oof[["clip_id"] + new_cols], on="clip_id", how="inner", validate="one_to_one")
    if len(t) != len(labels):
        raise ValueError(f"{arm} pseudo {pseudo} predicts {len(t)} of {len(labels)} labelled clips.")
    old = pd.read_csv(os.path.join(p["inputs"], "pool_old_probs.csv"), dtype={"global_key": str})
    old = old.rename(columns={f"p_{c}": f"old_p_{c}" for c in vc.OLD_CLASSES})
    old_cols = [f"old_p_{c}" for c in vc.OLD_CLASSES]
    t = t.merge(old[["global_key"] + old_cols], on="global_key", how="left", validate="one_to_one")
    has_old = np.isfinite(t[old_cols].to_numpy(dtype=float)).all(axis=1)
    left_out = {"labelled": len(labels), "without_archive_probabilities": int((~has_old).sum())}
    t = t[has_old].reset_index(drop=True)
    new_p = t[new_cols].to_numpy(dtype=float)
    old_p = t[old_cols].to_numpy(dtype=float)
    if "pool_view" not in t.columns:
        raise ValueError("The folds table lacks pool_view (the old classifier's view at the draw).")
    out = pd.DataFrame({
        "pool_view": t.pool_view.astype(str).to_numpy(),
        "label": t.label.to_numpy(),
        "truth_old": [parent[c] for c in t.label],
        "batch": t.batch.astype(str).to_numpy() if "batch" in t.columns else "1",
        "old_pred": np.asarray(vc.OLD_CLASSES)[old_p.argmax(axis=1)],
        "new_pred": np.asarray(classes)[new_p.argmax(axis=1)],
        "new_pred_old": np.asarray(vc.OLD_CLASSES)[
            vm.collapse_probabilities(new_p, classes, parent, vc.OLD_CLASSES).argmax(axis=1)],
    })
    prefill = t.predicted_view.map(vc.canonical)
    human = t.human_view.map(vc.canonical)
    out["outcome"] = np.where(prefill.isin(NO_PREFILL), "not_prefilled",
                              np.where(human == prefill, "kept", "changed"))
    left_out["old_argmax_differs_from_pool_view"] = int((out.old_pred != out.pool_view).sum())
    return out, left_out


def subsets(t):
    """[(name, boolean mask)]: all clips, then each batch when there are several."""
    out = [("all", np.ones(len(t), dtype=bool))]
    batches = sorted(set(t.batch), key=lambda b: (len(b), b))
    if len(batches) > 1:
        out += [(f"batch_{b}", (t.batch == b).to_numpy()) for b in batches]
    return out


def rates_table(t, samples, seed, archive_counts):
    """See the module docstring. `archive_counts` ({old class: archive clips}): the `*_archive` columns weight each
    clip by its predicted class's share of the archive over its share of the subset (`metrics.archive_weights`), so
    they estimate the rate over the whole archive rather than over the quota-drawn pool."""
    rows = []
    for name, keep in subsets(t):
        s = t[keep]
        w = vm.archive_weights(s.pool_view, archive_counts)
        human_other = (s.label == OTHER).to_numpy()
        quantities = (
            ("predicted OTHER", s.old_pred == OTHER, s.new_pred == OTHER),
            ("predicted OTHER, human not OTHER", (s.old_pred == OTHER) & ~human_other,
             (s.new_pred == OTHER) & ~human_other),
            ("human OTHER, not predicted OTHER", human_other & (s.old_pred != OTHER),
             human_other & (s.new_pred != OTHER)),
            ("error, 20 classes", s.old_pred != s.truth_old, s.new_pred_old != s.truth_old),
            ("error, new classes", None, s.new_pred != s.label),
        )
        for k, (quantity, old, new) in enumerate(quantities):
            new = np.asarray(new, dtype=bool)
            row = {"subset": name, "quantity": quantity, "n": int(len(s)), "human_other": int(human_other.sum())}
            for who, x in (("old", old), ("new", new)):
                if x is None:
                    row.update({f"{who}_{c}": np.nan for c in ("count", "rate", "low", "high", "archive",
                                                               "archive_low", "archive_high")})
                    continue
                x = np.asarray(x, dtype=bool)
                c, r, lo, hi = rate(x, samples, seed + 10 * k + (who == "new"))
                a, alo, ahi = weighted_rate(x, w, samples, seed + 10 * k + 2 + (who == "new"))
                row.update({f"{who}_count": c, f"{who}_rate": r, f"{who}_low": lo, f"{who}_high": hi,
                            f"{who}_archive": a, f"{who}_archive_low": alo, f"{who}_archive_high": ahi})
            d = paired(old, new, samples, seed + 10 * k + 5) if old is not None else (np.nan,) * 3
            row.update({"new_minus_old": d[0], "new_minus_old_low": d[1], "new_minus_old_high": d[2]})
            d = weighted_paired(old, new, w, samples, seed + 10 * k + 6) if old is not None else (np.nan,) * 3
            row.update({"new_minus_old_archive": d[0], "new_minus_old_archive_low": d[1],
                        "new_minus_old_archive_high": d[2]})
            rows.append(row)
    return pd.DataFrame(rows)


def per_view_table(t, classes, parent, min_support, samples, seed):
    rows = []
    for j, c in enumerate(classes):
        s = t[t.label == c]
        if not len(s):
            continue
        new_ok = (s.new_pred == c).to_numpy()
        comparable = c in vc.OLD_CLASSES and parent[c] == c
        old_ok = (s.old_pred == c).to_numpy() if comparable else None
        row = {"granularity": "new", "class": c, "n": len(s), "evaluated": len(s) >= min_support}
        _, row["new_agree"], row["new_low"], row["new_high"] = rate(new_ok, samples, seed + j)
        row["new_wrong_top"] = top_answers(s.new_pred[~new_ok])
        if comparable:
            _, row["old_agree"], row["old_low"], row["old_high"] = rate(old_ok, samples, seed + 1000 + j)
            row["new_minus_old"], row["new_minus_old_low"], row["new_minus_old_high"] = \
                paired(old_ok, new_ok, samples, seed + 2000 + j)
            row["old_wrong_top"] = top_answers(s.old_pred[~old_ok])
        rows.append(row)
    for j, c in enumerate(vc.OLD_CLASSES):
        s = t[t.truth_old == c]
        if not len(s):
            continue
        old_ok, new_ok = (s.old_pred == c).to_numpy(), (s.new_pred_old == c).to_numpy()
        row = {"granularity": "old", "class": c, "n": len(s), "evaluated": len(s) >= min_support}
        _, row["new_agree"], row["new_low"], row["new_high"] = rate(new_ok, samples, seed + 3000 + j)
        _, row["old_agree"], row["old_low"], row["old_high"] = rate(old_ok, samples, seed + 4000 + j)
        row["new_minus_old"], row["new_minus_old_low"], row["new_minus_old_high"] = \
            paired(old_ok, new_ok, samples, seed + 5000 + j)
        row["new_wrong_top"] = top_answers(s.new_pred_old[~new_ok])
        row["old_wrong_top"] = top_answers(s.old_pred[~old_ok])
        rows.append(row)
    return pd.DataFrame(rows)


def export_rows(cfg):
    """The export's `done` rows of the config's `label_batches` (unsure included), with prefill, answer, batch."""
    p = cfg["paths"]
    e = pd.read_csv(p["labels"], dtype=str, keep_default_na=False)
    if cfg.get("label_batches") is not None:
        e = e[vl.batch_numbers(e).isin(vl.parse_batches(cfg["label_batches"]))]
    e = e[e.label_status.str.strip().str.lower() == "done"].copy()
    if "patient_id" in e.columns:
        one_clip_per_patient(e.patient_id, "the export's done rows")
    e["prefill"] = e.predicted_view.map(vc.canonical)
    e["answer"] = e.human_view.map(vc.canonical)
    e["batch"] = e.batch.astype(str).str.strip() if "batch" in e.columns else "1"
    return e.reset_index(drop=True)


def prefill_tables(cfg, samples, seed):
    classes, parent = vc.from_config(cfg)
    merge = vc.label_merge(cfg, classes)
    e = export_rows(cfg)
    e["answer_parent"] = raw_parent(e.answer, classes, parent, merge)
    rows = []
    for name, keep in subsets(e):
        s = e[keep]
        pre = s[~s.prefill.isin(NO_PREFILL)]
        kept = (pre.answer == pre.prefill).to_numpy()
        unsure = (pre.answer == vc.UNSURE).to_numpy()
        changed = ~kept & ~unsure
        same_parent = changed & (pre.answer_parent == pre.prefill).to_numpy()
        row = {"subset": name, "done_rows": len(s), "not_prefilled": int(len(s) - len(pre)), "prefilled": len(pre)}
        for k, (what, x) in enumerate((("kept", kept), ("changed", changed), ("changed_same_parent", same_parent),
                                       ("changed_other_parent", changed & ~same_parent), ("unsure", unsure))):
            row[f"{what}"], row[f"{what}_rate"], row[f"{what}_low"], row[f"{what}_high"] = \
                rate(x, samples, seed + 7000 + k)
        rows.append(row)
    by_view = []
    pre = e[~e.prefill.isin(NO_PREFILL)]
    for view, s in pre.groupby("prefill"):
        kept, unsure = s.answer == s.prefill, s.answer == vc.UNSURE
        changed = ~kept & ~unsure
        by_view.append({"prefill": view, "n": len(s), "kept": int(kept.sum()), "changed": int(changed.sum()),
                        "unsure": int(unsure.sum()), "kept_rate": float(kept.mean()),
                        "changed_to_top": top_answers(s.answer[changed])})
    return pd.DataFrame(rows), pd.DataFrame(by_view).sort_values("n", ascending=False)


def outcome_table(t, samples, seed):
    rows = []
    for k, outcome in enumerate(OUTCOMES):
        s = t[t.outcome == outcome]
        row = {"outcome": outcome, "n": len(s)}
        for m, (name, x) in enumerate((("old_accuracy_20", s.old_pred == s.truth_old),
                                       ("new_accuracy_20", s.new_pred_old == s.truth_old),
                                       ("new_accuracy_new", s.new_pred == s.label),
                                       ("old_other_rate", s.old_pred == OTHER),
                                       ("new_other_rate", s.new_pred == OTHER))):
            _, row[name], row[f"{name}_low"], row[f"{name}_high"] = \
                rate(np.asarray(x, dtype=bool), samples, seed + 8000 + 10 * k + m)
        rows.append(row)
    return pd.DataFrame(rows)


def _ci(v, lo, hi, signed=False):
    if v is None or not np.isfinite(v):
        return "-"
    f = "{:+.3f}" if signed else "{:.3f}"
    inner = f"{f.format(v)}"
    return inner + (f" [{f.format(lo)}, {f.format(hi)}]" if np.isfinite(lo) and np.isfinite(hi) else "")


def markdown(cfg, arm, pseudo, rates, per_view, prefill, by_view, outcomes, left_out):
    from evals.view_classifier.report import markdown as table
    head = rates[rates.subset == "all"]
    lines = [f"# Retrained vs deployed view classifier: {cfg.get('name', '')}", "",
             f"New: {arm} pseudo {pseudo}, pooled out-of-fold predictions (5-fold, nested selection). Old: the "
             "deployed 20-class classifier's stored archive probabilities (computed on the colour-swapped MP4 files, "
             f"as deployed). Scored clips: {int(head.n.iloc[0]) if len(head) else 0} of {left_out['labelled']} "
             f"labelled ({left_out['without_archive_probabilities']} without archive probabilities). 95% percentile "
             "bootstrap intervals over clips (one clip per patient); new minus old is paired.", "",
             "**Anchoring.** The form was prefilled with the old classifier's view on every clip it did not predict "
             "PSAX. Agreement between the old classifier and the humans is therefore biased upwards, and so is any "
             "old-vs-new difference on prefilled clips; see the prefill outcome table (the `changed` and "
             "`not_prefilled` rows are the least biased).", "",
             "**Blocked classes** (in the output with probability 0, labels scored as the parent; blocked, not "
             "scored): " + (", ".join(f"{c} -> {t}" for c, t in vc.blocked_targets(cfg).items()) or "none") + ".",
             "",
             "**Sampling.** The clips were drawn with fixed quotas per view the old classifier predicted (e.g. a "
             "fixed number of OTHER clips per batch). On the pool, the old classifier's OTHER count is set by that "
             "quota, and its agreement per human view is inflated: a clip it sent to another view is present only if "
             "drawn from that view's quota. The `archive` columns weight each clip by its predicted view's share of "
             "the archive over its share of the pool: they estimate the rate over the whole archive, and are the "
             "numbers to quote for \"how many clips go to OTHER\".", "", "## Rates", ""]
    show = rates.assign(
        old=[_ci(r.old_rate, r.old_low, r.old_high) for r in rates.itertuples()],
        new=[_ci(r.new_rate, r.new_low, r.new_high) for r in rates.itertuples()],
        new_minus_old=[_ci(r.new_minus_old, r.new_minus_old_low, r.new_minus_old_high, True)
                       for r in rates.itertuples()],
        old_archive=[_ci(r.old_archive, r.old_archive_low, r.old_archive_high) for r in rates.itertuples()],
        new_archive=[_ci(r.new_archive, r.new_archive_low, r.new_archive_high) for r in rates.itertuples()],
        new_minus_old_archive=[_ci(r.new_minus_old_archive, r.new_minus_old_archive_low,
                                   r.new_minus_old_archive_high, True) for r in rates.itertuples()])
    show["old_count"] = show.old_count.map(lambda v: "-" if pd.isna(v) else str(int(v)))
    show["new_count"] = show.new_count.map(lambda v: "-" if pd.isna(v) else str(int(v)))
    lines += ["Counts and rates on the labelled pool:", "",
              table(show[["subset", "quantity", "n", "human_other", "old_count", "old", "new_count", "new",
                          "new_minus_old"]]), "",
              "Weighted to the archive's mix of (old) predicted views:", "",
              table(show[["subset", "quantity", "n", "old_archive", "new_archive", "new_minus_old_archive"]]), ""]
    lines += ["## Prefill: kept or changed by the reviewer (every done row, unsure included)", "",
              table(prefill.assign(**{w: [f"{int(r[w])} ({_ci(r[w + '_rate'], r[w + '_low'], r[w + '_high'])})"
                                          for _, r in prefill.iterrows()]
                                      for w in ("kept", "changed", "changed_same_parent", "changed_other_parent",
                                                "unsure")})
                    [["subset", "done_rows", "not_prefilled", "prefilled", "kept", "changed", "changed_same_parent",
                      "changed_other_parent", "unsure"]]), "",
              "A prefill submitted unchanged and a view chosen afresh look the same in the export.", "",
              "## Accuracy by prefill outcome", "",
              table(outcomes.assign(**{m: [_ci(r[m], r[m + "_low"], r[m + "_high"]) for _, r in outcomes.iterrows()]
                                       for m in ("old_accuracy_20", "new_accuracy_20", "new_accuracy_new",
                                                 "old_other_rate", "new_other_rate")})
                    [["outcome", "n", "old_accuracy_20", "new_accuracy_20", "new_accuracy_new", "old_other_rate",
                      "new_other_rate"]]), "",
              "## Per view (all clips)", ""]
    for gran, title in (("old", "Parent classes (the old 20; new collapsed)"), ("new", "New classes")):
        v = per_view[per_view.granularity == gran]
        if not len(v):
            continue
        cols = {"class": v["class"], "n": v.n, "evaluated": v.evaluated,
                "new": [_ci(r.new_agree, r.new_low, r.new_high) for r in v.itertuples()],
                "old": [_ci(getattr(r, "old_agree", np.nan), getattr(r, "old_low", np.nan),
                            getattr(r, "old_high", np.nan)) for r in v.itertuples()],
                "new_minus_old": [_ci(getattr(r, "new_minus_old", np.nan), getattr(r, "new_minus_old_low", np.nan),
                                      getattr(r, "new_minus_old_high", np.nan), True) for r in v.itertuples()],
                "new_wrong_top": v.new_wrong_top.fillna(""),
                "old_wrong_top": v.old_wrong_top.fillna("") if "old_wrong_top" in v else ""}
        lines += [f"### {title}", "", table(pd.DataFrame(cols)), ""]
    lines += ["## Prefill per prefilled view", "", table(by_view), ""]
    if left_out.get("old_argmax_differs_from_pool_view"):
        lines += [f"Note: the stored probabilities' argmax differs from the view at the draw for "
                  f"{left_out['old_argmax_differs_from_pool_view']} clips.", ""]
    return "\n".join(lines)


def write(cfg, arm="arm_b", pseudo="off", out=None):
    out = out or os.path.join(cfg["paths"]["runs"], "report_old_vs_new")
    outside_repo(out)
    r = cfg.get("report") or {}
    samples, seed = int(r.get("bootstrap", 1000)), int(r.get("seed", 0))
    classes, parent = vc.from_config(cfg)
    t, left_out = clip_table(cfg, arm, pseudo)
    with open(os.path.join(cfg["paths"]["inputs"], "archive_counts.json")) as f:
        archive_counts = json.load(f)["all_splits"]
    rates = rates_table(t, samples, seed, archive_counts)
    per_view = per_view_table(t, classes, parent, int(r.get("min_class_support", 10)), samples, seed)
    prefill, by_view = prefill_tables(cfg, samples, seed)
    outcomes = outcome_table(t, samples, seed)
    cross = pd.crosstab(pd.Categorical(t.old_pred, vc.OLD_CLASSES), pd.Categorical(t.new_pred_old, vc.OLD_CLASSES),
                        dropna=False)
    cross.index.name, cross.columns.name = "old_predicted", "new_predicted_20"
    cross = cross.loc[cross.sum(axis=1) > 0, cross.sum(axis=0) > 0]
    os.makedirs(out, exist_ok=True)
    rates.to_csv(os.path.join(out, "rates.csv"), index=False)
    per_view.to_csv(os.path.join(out, "per_view.csv"), index=False)
    prefill.to_csv(os.path.join(out, "prefill.csv"), index=False)
    by_view.to_csv(os.path.join(out, "prefill_by_view.csv"), index=False)
    outcomes.to_csv(os.path.join(out, "by_prefill_outcome.csv"), index=False)
    cross.to_csv(os.path.join(out, "old_x_new.csv"))
    with open(os.path.join(out, "old_vs_new.md"), "w") as f:
        f.write(markdown(cfg, arm, pseudo, rates, per_view, prefill, by_view, outcomes, left_out))
    head = rates[(rates.subset == "all") & (rates.quantity == "predicted OTHER")].iloc[0]
    print(f"{int(head.n)} clips: predicted OTHER old {int(head.old_count)}, new {int(head.new_count)}; "
          f"written to {out}")
    return rates, per_view, prefill, outcomes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", default="arm_b")
    parser.add_argument("--pseudo", choices=("on", "off"), default="off")
    parser.add_argument("--out", help="output folder (default <runs>/report_old_vs_new)")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    write(cfg, args.arm, args.pseudo, args.out)


if __name__ == "__main__":
    main()
