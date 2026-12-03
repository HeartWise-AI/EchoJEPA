# evals/view_classifier/classes.py

"""The view classes: the current classifier's 20 (`OLD_CLASSES`, in its output order) and the 23 the human labels use
(`NEW_CLASSES`, the options of the view review form `configs/radar/labelbox/view_review_v1.json` without `unsure`).

Every new class has one parent among the old classes (`PARENT`): itself when the name is kept, `PSAX` for the three
PSAX levels and `PLAX_ZOOM` for `PLAX_ZOOM_AV`. Collapsing a new label to its parent compares a new prediction with
the old classifier at the old granularity.

An old class can give pseudo-labels only when exactly one new class descends from it (`pseudo_label_classes`): the old
classifier's `PSAX` cannot say which level, and its `PLAX_ZOOM` cannot tell a zoom on the aortic valve from another one.

The label project's live form has six more options than `view_review_v1.json` (`FORM_EXTRAS`, with the parent each is
given here). A run's class list and parents come from its config (`from_config`): a `classes` mapping
{new class: old parent}, in output order; without one, `NEW_CLASSES` and `PARENT`.

A config may also merge label names into its classes (`label_merge`, {label: class}, read by `label_merge`): a merged
name is not an output of the model; its labels count as the target class wherever labels are read (the export, the
folds table, the pseudo-labels), and its form option is accepted. Without `label_merge` nothing is merged.

A config may set `train_min_support` (an integer; absent in s1-s4, so nothing changes for them): every class of
`classes` then needs at least that many usable human labels (after `label_merge`) before folds are written or a model
is trained (`check_support`). A class below it stops the run with the counts and the `label_merge` line that would fold
it into its parent; nothing is merged automatically, so the class list a model outputs is always the config's.

A config may block classes (`blocked_classes`, a list; read by `blocked_classes`): a blocked class stays in `classes`
and in every output (its `p_<class>` column, in order), but arm B masks its logit in training, validation and
inference, so its probability is exactly 0 and it is never the top view. Its human labels are trained (and scored) as
its parent, which must be another, unblocked class of the list whose own parent is that same old class
(`label_map` = `label_merge` plus {blocked: parent}); so every old class keeps an unmasked output. The support gate
skips blocked classes, and so does `pseudo_label_classes`. Used to keep a view in the output list before it has
enough labels.
"""

import json

OLD_CLASSES = (
    "PSAX", "OTHER", "A4C", "PLAX_ZOOM", "A5C", "PLAX", "A2C", "A4C_ZOOM", "A3C_LV", "PLAX_DEEP",
    "SUBCOSTAL", "A3C", "RVINF", "A2C_LV", "A4C_LV", "A5C_ZOOM", "SUPRASTERNAL", "A3C_ZOOM", "A2C_ZOOM", "PSAX_AV",
)

NEW_CLASSES = (
    "A2C", "A2C_LV", "A2C_ZOOM", "A3C", "A3C_LV", "A3C_ZOOM", "A4C", "A4C_LV", "A4C_ZOOM", "A5C", "A5C_ZOOM",
    "PLAX", "PLAX_DEEP", "PLAX_ZOOM", "PLAX_ZOOM_AV", "PSAX_BASAL", "PSAX_MID", "PSAX_APICAL", "PSAX_AV",
    "RVINF", "SUBCOSTAL", "SUPRASTERNAL", "OTHER",
)

SPLIT_CLASSES = {"PSAX_BASAL": "PSAX", "PSAX_MID": "PSAX", "PSAX_APICAL": "PSAX", "PLAX_ZOOM_AV": "PLAX_ZOOM"}
PARENT = {c: SPLIT_CLASSES.get(c, c) for c in NEW_CLASSES}

# Options added to the label project's form after view_review_v1.json (seen in the export of 2026-11-17), with the
# parent proposed for each: the old class that held such clips. To confirm with the reviewers (DESIGN.md).
FORM_EXTRAS = {"A4C_RV": "A4C", "PLAX_ZOOM_MV": "PLAX_ZOOM", "RVOT": "PSAX", "AORTA_ASC": "OTHER",
               "SUBCOSTAL_4C": "SUBCOSTAL", "SUBCOSTAL_IVC": "SUBCOSTAL"}

# Other spellings of a class that a label export or a document may use.
ALIASES = {"PLAX_AV_ZOOM": "PLAX_ZOOM_AV", "PLAX_ZOOM_AOV": "PLAX_ZOOM_AV"}
UNSURE = "unsure"


def check_classes(old=OLD_CLASSES, new=NEW_CLASSES, parent=None):
    """Raise ValueError unless every new class has a parent among the old ones and every old class has a child."""
    parent = PARENT if parent is None else parent
    if len(set(old)) != len(old) or len(set(new)) != len(new):
        raise ValueError("A class is listed twice.")
    missing = [c for c in new if parent.get(c) not in old]
    if missing:
        raise ValueError(f"New classes without an old parent: {missing}.")
    orphans = sorted(set(old) - {parent[c] for c in new})
    if orphans:
        raise ValueError(f"Old classes no new class descends from: {orphans}.")


def read_old_mapping(path):
    """The classifier's classes in output order, from `view_classifier_class_mapping.json` ({"index": "name"}).
    Refuses a mapping that differs from `OLD_CLASSES`, which the rest of the code assumes."""
    with open(path) as f:
        mapping = json.load(f)
    order = tuple(mapping[str(i)] for i in range(len(mapping)))
    if order != OLD_CLASSES:
        raise ValueError("The class mapping differs from OLD_CLASSES: update classes.py before using these weights.")
    return order


def children(old_class, new=NEW_CLASSES, parent=None):
    parent = PARENT if parent is None else parent
    return [c for c in new if parent[c] == old_class]


def pseudo_label_classes(old=OLD_CLASSES, new=NEW_CLASSES, parent=None, exclude=(), blocked=()):
    """{old class: new class} for the old classes with exactly one descendant, which is then their pseudo-label;
    `exclude` removes more old classes (for example `OTHER`). `blocked` (`blocked_classes`) are not counted as
    descendants: their labels are trained as their parent, so they do not split the old class."""
    out = {}
    blocked = set(blocked)
    for o in old:
        kids = [c for c in children(o, new, parent) if c not in blocked]
        if len(kids) == 1 and o not in set(exclude):
            out[o] = kids[0]
    return out


def canonical(name, aliases=None):
    """A label as the class list spells it: stripped, `unsure` in lower case, aliases resolved; '' when empty."""
    if name is None:
        return ""
    text = str(name).strip()
    if text.lower() in ("", "nan", "none"):
        return ""
    if text.lower() == UNSURE:
        return UNSURE
    aliases = ALIASES if aliases is None else aliases
    return aliases.get(text, aliases.get(text.upper(), text))


def collapse(names, parent=None):
    """The old-class parent of each new class name."""
    parent = PARENT if parent is None else parent
    return [parent[n] for n in names]


def head_rows(old=OLD_CLASSES, new=NEW_CLASSES, parent=None, blocked=()):
    """For each new class, (row of the old head it starts from, bias offset). An old class whose probability is shared
    by k new classes gives each of them its row and its bias minus log(k), so the summed probability of the k classes
    equals the old class's probability before any training. Blocked classes (`blocked_classes`, masked to probability
    0) are not counted in k, so the masked model's summed probability still equals the old one; their rows copy the
    parent's but never reach the output."""
    import math
    parent = PARENT if parent is None else parent
    blocked = set(blocked)
    share = {o: max(1, len([c for c in children(o, new, parent) if c not in blocked])) for o in old}
    return [(old.index(parent[c]), -math.log(share[parent[c]])) for c in new]


def form_classes(path):
    """The class names of a Labelbox form export (`view_labels.form.json`): the `value`s of the `view` question's
    options, `unsure` aside, in form order."""
    with open(path) as f:
        form = json.load(f)
    views = [c for c in form.get("classifications", []) if c.get("name") == "view"]
    if len(views) != 1:
        raise ValueError("The form has no single `view` question.")
    return tuple(str(o["value"]) for o in views[0].get("options", []) if str(o["value"]).lower() != UNSURE)


def check_against_form(names, form_path, merge=None):
    """Raise when the live form offers a view the run's class list lacks and `merge` does not map (its labels could
    not be used); return the run's classes the form does not offer (kept as outputs, but no reviewer can give
    them)."""
    offered = form_classes(form_path)
    merge = merge or {}
    missing = [c for c in offered if c not in names and c not in merge]
    if missing:
        raise ValueError(f"The label form offers views the config's `classes` lacks: {missing}. Add them with a parent "
                         "or merge them (`label_merge`).")
    given = set(offered) | {merge[c] for c in offered if c in merge}
    return [c for c in names if c not in given]


def from_config(cfg):
    """(class names in output order, {class: old parent}) of a run: its config's `classes` mapping, checked, or the
    defaults."""
    mapping = cfg.get("classes") if isinstance(cfg, dict) else None
    if not mapping:
        return NEW_CLASSES, dict(PARENT)
    if not isinstance(mapping, dict):
        raise ValueError("`classes` must map each class to its parent among the current classifier's classes.")
    names, parent = tuple(mapping), {str(k): str(v) for k, v in mapping.items()}
    if UNSURE in {n.lower() for n in names}:
        raise ValueError("`unsure` is not a class.")
    check_classes(OLD_CLASSES, names, parent)
    return names, parent


def label_merge(cfg, names=None):
    """{label name: class} of a config's `label_merge` (empty without one), checked against its class list: every
    target is a class, no merged name is itself a class, and no target is merged again."""
    merge = cfg.get("label_merge") if isinstance(cfg, dict) else None
    if not merge:
        return {}
    if not isinstance(merge, dict):
        raise ValueError("`label_merge` must map each merged label name to one of the config's classes.")
    names = from_config(cfg)[0] if names is None else names
    merge = {canonical(k): canonical(v) for k, v in merge.items()}
    bad_target = sorted(v for v in merge.values() if v not in names)
    if bad_target:
        raise ValueError(f"`label_merge` targets that are not classes: {bad_target}.")
    bad_source = sorted(k for k in merge if k in names or k.lower() == UNSURE or not k)
    if bad_source:
        raise ValueError(f"`label_merge` names that are classes (or unsure / empty): {bad_source}.")
    return merge


def merge_labels(labels, merge):
    """Label names with `merge` applied (a name not in `merge` is kept)."""
    return [merge.get(n, n) for n in labels]


def blocked_classes(cfg, names=None, parent=None):
    """The config's `blocked_classes`, checked, in output order (empty without the key). A blocked class must be a
    class of the list whose parent is another class of the list, not blocked itself (its labels train that class)."""
    blocked = cfg.get("blocked_classes") if isinstance(cfg, dict) else None
    if not blocked:
        return ()
    if isinstance(blocked, (str, dict)) or not isinstance(blocked, (list, tuple)):
        raise ValueError("`blocked_classes` must be a list of class names.")
    if names is None or parent is None:
        names, parent = from_config(cfg)
    blocked = [canonical(b) for b in blocked]
    if len(set(blocked)) != len(blocked):
        raise ValueError("`blocked_classes` lists a class twice.")
    unknown = sorted(b for b in blocked if b not in names)
    if unknown:
        raise ValueError(f"`blocked_classes` names that are not classes: {unknown}.")
    bad = sorted(b for b in blocked if parent[b] == b or parent[b] not in names or parent[b] in blocked
                 or parent[parent[b]] != parent[b])
    if bad:
        raise ValueError(f"`blocked_classes` {bad}: a blocked class needs a parent that is another, unblocked "
                         "class of the list and descends from that same old class (its labels are trained as that "
                         "class, which keeps the old class's probability once the blocked logit is masked).")
    return tuple(c for c in names if c in set(blocked))


def blocked_targets(cfg, names=None, parent=None):
    """{blocked class: the class its labels count as (its parent)}."""
    if names is None or parent is None:
        names, parent = from_config(cfg)
    return {b: parent[b] for b in blocked_classes(cfg, names, parent)}


def label_map(cfg, names=None):
    """{label name: training class}: `label_merge`, then each blocked class to its parent (a merge onto a blocked
    class goes on to the parent). This is how every reader of labels for training or scoring turns names into
    targets; the folds table keeps the names as labelled."""
    names_, parent = from_config(cfg)
    names = names_ if names is None else names
    targets = blocked_targets(cfg, names, parent)
    out = {k: targets.get(v, v) for k, v in label_merge(cfg, names).items()}
    out.update(targets)
    return out


def blocked_with_support(cfg, counts):
    """Blocked classes that have at least `train_min_support` labels (could be trained: a warning, not an error)."""
    minimum = cfg.get("train_min_support") if isinstance(cfg, dict) else None
    if minimum is None:
        return []
    return [b for b in blocked_classes(cfg) if int(counts.get(b, 0)) >= int(minimum)]


class SupportError(ValueError):
    """A class of the config has fewer usable human labels than its `train_min_support`."""


def support_gate(cfg, counts):
    """(the config's `train_min_support` or None, the trainable classes of `classes` below it, in output order).
    `counts`: {class: usable human labels as trained, i.e. after `label_map`} (a missing class counts 0). Blocked
    classes are never trained, so they are skipped."""
    minimum = cfg.get("train_min_support") if isinstance(cfg, dict) else None
    if minimum is None:
        return None, []
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
        raise ValueError(f"`train_min_support` must be a positive integer, got {minimum!r}.")
    names, _ = from_config(cfg)
    blocked = set(blocked_classes(cfg))
    return minimum, [c for c in names if c not in blocked and int(counts.get(c, 0)) < minimum]


def support_message(cfg, counts):
    """The lines that explain a failed `support_gate`: each class below the minimum with its count, and what to change
    in the config (fold it into its parent with `label_merge`, label more clips, or lower the minimum)."""
    minimum, below = support_gate(cfg, counts)
    names, parent = from_config(cfg)
    lines = [f"{len(below)} of {len(names)} classes have fewer than train_min_support = {minimum} usable human "
             "labels:"]
    for c in below:
        target = parent[c] if parent[c] != c and parent[c] in names else None
        fix = (f"to fold it into its parent, remove `{c}` from `classes` and add `{c}: {target}` to `label_merge`; "
               f"or keep it as an untrained output: add it to `blocked_classes` (its labels then train {target})"
               if target else "no parent class to fold it into: label more clips or lower the minimum")
        lines.append(f"  {c}: {int(counts.get(c, 0))} ({fix})")
    lines.append("Nothing is merged automatically: edit the config (a new class list is a decision to record), "
                 "or label more clips and export again.")
    return "\n".join(lines)


def check_support(cfg, counts):
    """Raise SupportError when a class is below the config's `train_min_support` (no-op when it is unset)."""
    _, below = support_gate(cfg, counts)
    if below:
        raise SupportError(support_message(cfg, counts))
