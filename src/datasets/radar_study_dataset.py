# src/datasets/radar_study_dataset.py

"""Study items for RADAR structure alignment, read from cached frozen tokens.

Inputs:

- `clips`: one row per clip of the final eligible manifest of one split, with `study_id`, `clip_id`, `view` (a view
  class name) and `acquisition` (for example `bmode`). Identifiers are text.
- `captions`: one row per (study, structure) that has a training caption: `study_id`, `structure`, `caption`,
  `caption_id` (signed 64-bit, from the caption builder) and `normality` (normal, abnormal or unknown). A missing
  row means no caption; rows of untrained structures are ignored. The builder's provenance columns are not read here.
- `routing` (`src.models.radar.routing`) and a `TokenCache` holding every clip.

Each item is one study: at most `num_clips` of its clips, chosen by `src.datasets.study_bags`, which the matched
baseline shares: view-balanced (round robin over the study's view families in a random order, a random clip of each
family per round) or at random. A view's family comes from the routing registry's `view_families`, the only place that
map lives, and is the view class itself when the map does not name it: A4C_LV and A4C_ZOOM count as A4C, so a small
budget covers more of the heart, while PSAX_AV stays apart from PSAX as the pulmonic valve's only view. Families only
steer the choice: routing eligibility uses each clip's own view class.
The choice depends only on (seed, epoch, study) in training and on (eval_seed, eval_bag_index, study) at evaluation:
never on the rank, the worker, or the clip table's row order (a study's clips are sorted by clip id first), so a global
batch holds the same clips however many processes read it. Slots beyond the study's clips are padded with zeros.

`StudyBatchSampler` cuts one seeded permutation of the studies into global batches (dropping the last partial one)
and gives each rank every `world_size`-th study of each global batch: the union over ranks of step k's batches is
the single-process batch k. `collate` stacks items and tokenizes every (study, structure) caption slot, a missing
caption as the empty string.

Doppler stills (optional, `stills`: a `src.datasets.radar_stills.StillSource`): each item also holds the study's
still stream, a study with stills but no clip becomes an item of its own (its B-mode structures have no input), and a
caption table with a `scope` column (`build_radar_captions.py --doppler-captions`) gives a structure its `full`
caption (B-mode and Doppler statements) when the study's bag holds a clip and a still of it, its `doppler` caption
(Doppler statements only) when it holds stills alone, its `bmode` caption otherwise (`_scope`). A structure whose
only input is a still and that has no Doppler caption gets none: B-mode statements are never trained against stills
alone.
Without `stills`, `full` rows are never read and items are those of v0.

Colour-flow captions (optional, `color_flow_captions`, off by default): rows of scope `color_flow`
(`build_radar_captions_merged.py --regurgitation-grade-valves`: a valve's B-mode sentences and its regurgitation
grade) are read. A structure whose bag holds a colour-flow clip routed to it (`acquisition` = `color_flow`, a view
of its routing) gets its `color_flow` caption where it would get its `bmode` one; without such a clip, or without such
a row, it keeps the `bmode` caption. A regurgitation grade is thus trained only against a bag that can show the jet.
Off, `color_flow` rows are refused as before (a table built with the option needs it on).

View prefix (optional, `view_prefix`: a `src.models.radar.view_prefix.ViewPhrases`; clip-only runs): each caption
slot holds the caption after the prefix naming the views of the bag's clips that feed the structure ("Apical
four-chamber view. <caption>"), and its caption id is that of (prefix, caption), so exact-caption positives need the
same views and the same caption. A structure that no clip of the bag feeds (never a trained row) keeps its caption
unprefixed. `view_prefixes(index)` gives the prefixes of an item without reading its tokens (zero-shot prompts are
prefixed with them) and `prefixed_texts()` every text an item can hold (a frozen caption encoder encodes them before
training). Without it, items are unchanged.

Structure masks (optional, `masks`: a `src.datasets.radar_masks.StructureMaskSource`): each item also holds
`clip_mask` [C, L, S] (per-token coverage of each trained structure's mask) and `clip_mask_valid` [C, S] (the clip has
a QC-passing mask of the structure), zero and False for padded slots and clips without masks. Captions and bags are
unchanged: masks are an extra training signal beside the caption, never part of it.
"""

import hashlib
import json
import os
import random

import pandas as pd
import torch

from src.datasets.radar_stills import STILL_ITEM_KEYS
from src.datasets.study_bags import bag_record, check_study_ids, choose_bag, evaluation_rng, training_rng
from src.models.radar.routing import evidence_scope, finding_scope
from src.models.radar.view_prefix import prefixed, prefixed_caption_id

NORMALITY = ("normal", "abnormal", "unknown")
SCOPES = ("bmode", "full", "doppler")
COLOR_FLOW = "color_flow"      # the clip table's acquisition class and the caption scope of `color_flow_captions`


class RadarStudyDataset(torch.utils.data.Dataset):

    def __init__(self, clips, captions, routing, cache, num_clips=12, selection="view_balanced", training=True,
                 seed=0, eval_seed=0, eval_bag_index=0, acquisition_classes=("bmode", "color_flow"),
                 normal_fraction=1.0, stills=None, view_prefix=None, color_flow_captions=False, masks=None):
        if not 0.0 < normal_fraction <= 1.0:
            raise ValueError(f"normal_fraction must be in (0, 1], got {normal_fraction}.")
        self.normal_fraction = float(normal_fraction)
        self.routing = routing
        self.structures = [s.name for s in routing.trained]
        self.cache = cache
        self.num_clips = int(num_clips)
        self.selection = selection
        self.training = training
        self.seed = seed
        self.eval_seed = eval_seed
        self.eval_bag_index = eval_bag_index
        self.epoch = 0
        self.acquisition_classes = tuple(acquisition_classes)
        self.color_flow_captions = bool(color_flow_captions)
        for column in ("study_id", "clip_id", "view", "acquisition"):
            if column not in clips.columns:
                raise ValueError(f"clips needs a {column!r} column.")
        check_views(clips, routing)
        check_study_ids(clips.study_id)
        missing = [c for c in clips.clip_id.astype(str) if c not in cache]
        if missing:
            raise ValueError(f"{len(missing)} clips are not in the token cache.")
        if clips.clip_id.astype(str).duplicated().any():
            raise ValueError("A clip appears twice in the clip table.")
        self.stills = stills
        self.masks = masks
        if masks is not None and masks.L != cache.shape[0]:
            raise ValueError(f"The mask cache has {masks.L} tokens per clip, the token cache {cache.shape[0]}.")
        if view_prefix is not None and stills is not None:
            raise ValueError("view_prefix names the views of a bag's clips; it is defined for clip-only runs.")
        self.view_prefix = view_prefix
        by_study = {study_id: sorted(zip(rows.clip_id.astype(str), rows.view.astype(str),
                                         rows.acquisition.astype(str)))
                    for study_id, rows in clips.groupby(clips.study_id.astype(str), sort=True)}
        if stills is not None:
            for study_id in stills.studies - set(by_study):
                by_study[study_id] = []
        self.studies = sorted(by_study.items())
        known = {s for s, _ in self.studies}
        captions = captions[captions.structure.isin(self.structures)]
        if "scope" not in captions.columns:
            captions = captions.assign(scope="bmode")
        scopes = SCOPES + ((COLOR_FLOW,) if self.color_flow_captions else ())
        bad_scope = {s for s in set(captions.scope) - set(scopes)
                     if not str(s).startswith(("ev:", "full:", "doppler:"))}
        if bad_scope:
            raise ValueError(f"scope must be one of {SCOPES}, got {sorted(bad_scope)}.")
        self.no_views = {s.name for s in routing.structures if not s.views}
        self.structured = {s.name for s in routing.structures if s.caption_source == "structured"}
        self.by_finding = {s.name for s in routing.structures if s.finding_support}
        if stills is None:
            captions = captions[captions.scope.isin(("bmode", COLOR_FLOW))]
        if captions.duplicated(["study_id", "structure", "scope"]).any():
            raise ValueError("A (study, structure) has more than one caption.")
        unknown = set(captions.study_id.astype(str)) - known
        if unknown:
            raise ValueError(f"{len(unknown)} captioned studies have no clip in this split.")
        bad = set(captions.normality) - set(NORMALITY)
        if bad:
            raise ValueError(f"normality must be one of {NORMALITY}, got {sorted(bad)}.")
        if captions.caption.map(lambda v: not isinstance(v, str) or not v.strip()).any():
            raise ValueError("A caption row is empty; leave the row out instead.")
        self.captions = {(str(r.study_id), r.structure, r.scope): (r.caption, int(r.caption_id), r.normality)
                         for r in captions.itertuples()}

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _left_out(self, study_id, structure, normality):
        """Whether a normal caption sits out this epoch (training only). The draw depends on (seed, epoch, study,
        structure) alone, so every rank and every worker makes the same choice; abnormal and unknown captions are
        never left out. Only the caption sits out: the study's clips and its other structures are unchanged."""
        if not self.training or self.normal_fraction >= 1.0 or normality != "normal":
            return False
        return random.Random(f"normal:{self.seed}:{self.epoch}:{study_id}:{structure}").random() >= self.normal_fraction

    def __len__(self):
        return len(self.studies)

    def _rng(self, study_id):
        if self.training:
            return training_rng(self.seed, self.epoch, study_id)
        return evaluation_rng(self.eval_seed, self.eval_bag_index, study_id)

    def bag_record(self):
        """What fixes this split's bags (`study_bags.bag_record`)."""
        candidates = [(study, clip, view) for study, clips in self.studies for clip, view, _ in clips]
        return bag_record(candidates, self.routing.sha256, self.selection, self.num_clips,
                          self.seed if self.training else self.eval_seed)

    def _scope(self, name, has_clip, has_still):
        """The caption scope that says no more than the bag's inputs of a structure can show: `full` with a clip and
        a still, `doppler` with stills alone (`full` for a structure without views, whose caption has no B-mode
        statement), `bmode` with clips alone."""
        if not has_still:
            return "bmode"
        return "full" if has_clip or name in self.no_views else "doppler"

    def _still_tags(self, still, s):
        """The tags of the bag's stills that feed structure `s`."""
        usable = still["still_eligible"][s] & still["still_valid"]
        return {self.routing.still_tags[int(i)] for i in still["still_tag_ids"][usable] if int(i) >= 0}

    def _finding_scope(self, name, has_clip, still, s):
        """The scope of a report caption with finding support: the Doppler clauses of the findings that the bag's
        stills of the structure show (`Structure.supported_findings`), after the B-mode statement when the bag has
        a clip of the structure. Stills that show none of its findings add no clause: `bmode` with a clip, else
        None."""
        findings = self.routing.structure(name).supported_findings(self._still_tags(still, s))
        if not findings:
            return "bmode" if has_clip else None
        return finding_scope("full" if has_clip else "doppler", findings)

    def _evidence_scope(self, name, still, s):
        """The scope of a structured caption (Hemo): the fields that the bag's stills of the structure support
        (`Structure.supported_fields`), or None when they support none. The caption then states exactly those."""
        fields = self.routing.structure(name).supported_fields(self._still_tags(still, s))
        return evidence_scope(fields) if fields else None

    def _choose(self, clips, rng):
        """The bag: (clip_id, view, acquisition) of the chosen clips, in slot order."""
        by_id = {clip[0]: clip for clip in clips}
        return [by_id[c] for c in choose_bag([(c, v) for c, v, _ in clips], self.num_clips, self.selection, rng,
                                             self.routing.view_families)]

    def _prefixes(self, chosen, eligible):
        """Per trained structure, the prefix naming the views of the bag's clips that feed it (`eligible` [S, C])."""
        return [self.view_prefix.prefix(chosen[c][1] for c in range(len(chosen)) if bool(eligible[s, c]))
                for s in range(len(self.structures))]

    def view_prefixes(self, index):
        """The view prefix of each trained structure in item `index`'s bag (this epoch, or this evaluation bag),
        without reading tokens; "" for a structure that no clip of the bag feeds."""
        if self.view_prefix is None:
            raise ValueError("This dataset has no view_prefix.")
        study_id, clips = self.studies[index]
        chosen = self._choose(clips, self._rng(study_id))
        view_ids = torch.full((self.num_clips,), -1, dtype=torch.long)
        clip_valid = torch.zeros(self.num_clips, dtype=torch.bool)
        for slot, (_, view, _) in enumerate(chosen):
            view_ids[slot], clip_valid[slot] = self.routing.view_index(view), True
        eligible = self.routing.clip_eligibility(view_ids[None], clip_valid[None], self.structures)[0]
        return self._prefixes(chosen, eligible)

    def prefixed_texts(self):
        """Every caption text an item of this split can hold, in any epoch: each caption after every prefix its
        study's bags can give the structure (`ViewPhrases.possible_prefixes`), and as written (the slot of a
        structure that no clip of the bag feeds keeps its caption unprefixed; that row is never trained, but its
        text is still tokenized)."""
        if self.view_prefix is None:
            raise ValueError("This dataset has no view_prefix.")
        views = {name: self.routing.structure(name).views for name in self.structures}
        texts = set()
        for study_id, clips in self.studies:
            clip_views = [v for _, v, _ in clips]
            for name in self.structures:
                for scope in ("bmode", COLOR_FLOW):
                    entry = self.captions.get((study_id, name, scope))
                    if entry is None:
                        continue
                    texts.add(entry[0])
                    for prefix in self.view_prefix.possible_prefixes(clip_views, views[name], self.num_clips,
                                                                     self.selection):
                        texts.add(prefixed(prefix, entry[0]))
        return texts

    def __getitem__(self, index):
        study_id, clips = self.studies[index]
        rng = self._rng(study_id)
        chosen = self._choose(clips, rng)
        C, S = self.num_clips, len(self.structures)
        L, D = self.cache.shape
        tokens = torch.zeros(C, L, D)
        clip_valid = torch.zeros(C, dtype=torch.bool)
        view_ids = torch.full((C,), -1, dtype=torch.long)
        acquisition_ids = torch.full((C,), -1, dtype=torch.long)
        mask_items = {}
        if self.masks is not None:
            mask_items = {"clip_mask": torch.zeros(C, L, S), "clip_mask_valid": torch.zeros(C, S, dtype=torch.bool)}
        for slot, (clip_id, view, acquisition) in enumerate(chosen):
            tokens[slot] = self.cache.load(clip_id)
            if mask_items:
                mask_items["clip_mask"][slot], mask_items["clip_mask_valid"][slot] = self.masks.item(clip_id)
            clip_valid[slot] = True
            view_ids[slot] = self.routing.view_index(view)
            acquisition_ids[slot] = (self.acquisition_classes.index(acquisition)
                                     if acquisition in self.acquisition_classes else -1)
        eligible = self.routing.clip_eligibility(view_ids[None], clip_valid[None], self.structures)[0]
        color = torch.tensor([acquisition == COLOR_FLOW for _, _, acquisition in chosen]
                             + [False] * (C - len(chosen)), dtype=torch.bool)
        color_eligible = (eligible & color[None, :]).any(dim=1)
        still = self.stills.item(study_id, rng) if self.stills is not None else {}
        has_still = still["still_eligible"].any(dim=-1) if still else torch.zeros(S, dtype=torch.bool)
        prefixes = self._prefixes(chosen, eligible) if self.view_prefix is not None else [""] * S
        texts, ids = [""] * S, torch.zeros(S, dtype=torch.long)
        has_caption = torch.zeros(S, dtype=torch.bool)
        normal, abnormal = torch.zeros(S, dtype=torch.bool), torch.zeros(S, dtype=torch.bool)
        for s, name in enumerate(self.structures):
            if name in self.structured:
                scope = self._evidence_scope(name, still, s) if still and has_still[s] else None
            elif name in self.by_finding and still and has_still[s]:
                scope = self._finding_scope(name, bool(eligible[s].any()), still, s)
            else:
                scope = self._scope(name, bool(eligible[s].any()), bool(has_still[s]))
            entry = None
            if scope == "bmode" and self.color_flow_captions and color_eligible[s]:
                entry = self.captions.get((study_id, name, COLOR_FLOW))
            if entry is None:
                entry = self.captions.get((study_id, name, scope))
            if entry is None and eligible[s].any():
                entry = self.captions.get((study_id, name, "bmode"))
            if entry is not None and self._left_out(study_id, name, entry[2]):
                entry = None
            if entry is not None:
                texts[s], ids[s] = prefixed(prefixes[s], entry[0]), prefixed_caption_id(entry[1], prefixes[s])
                has_caption[s] = True
                normal[s], abnormal[s] = entry[2] == "normal", entry[2] == "abnormal"
        return {"study_id": study_id, "clip_ids": [c for c, _, _ in chosen], "tokens": tokens,
                "clip_valid": clip_valid, "view_ids": view_ids, "acquisition_ids": acquisition_ids,
                "eligible": eligible, "captions": texts, "caption_ids": ids, "has_caption": has_caption,
                "normal": normal, "abnormal": abnormal, **still, **mask_items}


def collate(items, tokenizer):
    """Stack study items; tokenize every caption slot into `text_ids` / `text_mask` [B, S, length]."""
    batch = {key: torch.stack([item[key] for item in items])
             for key in ("tokens", "clip_valid", "view_ids", "acquisition_ids", "eligible", "caption_ids",
                         "has_caption", "normal", "abnormal")}
    for key in STILL_ITEM_KEYS + ("clip_mask", "clip_mask_valid"):
        if key in items[0]:
            batch[key] = torch.stack([item[key] for item in items])
    batch["study_id"] = [item["study_id"] for item in items]
    batch["clip_ids"] = [item["clip_ids"] for item in items]
    B, S = batch["caption_ids"].shape
    ids, mask = tokenizer([text for item in items for text in item["captions"]])
    batch["text_ids"] = ids.reshape(B, S, -1)
    batch["text_mask"] = mask.reshape(B, S, -1)
    return batch


class StudyBatchSampler(torch.utils.data.Sampler):
    """Global batches of studies from one seeded permutation; each rank reads its share of every global batch."""

    def __init__(self, n_studies, global_batch, rank=0, world_size=1, seed=0, shuffle=True):
        if global_batch % world_size:
            raise ValueError("global_batch must be a multiple of world_size.")
        if n_studies < global_batch:
            raise ValueError(f"{n_studies} studies do not fill one global batch of {global_batch}.")
        self.n_studies, self.global_batch = n_studies, global_batch
        self.rank, self.world_size = rank, world_size
        self.seed, self.shuffle, self.epoch = seed, shuffle, 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n_studies // self.global_batch

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(self.n_studies, generator=torch.Generator().manual_seed(self.seed + self.epoch))
            order = order.tolist()
        else:
            order = list(range(self.n_studies))
        for k in range(len(self)):
            yield order[k * self.global_batch:(k + 1) * self.global_batch][self.rank::self.world_size]


def read_table(path, id_columns=("study_id", "clip_id")):
    """A CSV with its identifier columns as text, and every cell as written: `NA` in a caption stays those letters."""
    return pd.read_csv(path, dtype={c: str for c in id_columns}, keep_default_na=False)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_views(clips, routing):
    """Refuse a clip table with a blank view or a view the registry does not know: such a clip is eligible for no
    structure, so a misspelled view would silently take clips from every structure it should reach."""
    unknown = sorted(set(clips.view.fillna("").astype(str)) - set(routing.view_classes))
    if unknown:
        raise ValueError(f"The clip table has views the routing registry does not know: {unknown}.")


def check_caption_build(captions_path, routing, clips_path, split):
    """`build_info.json` of the caption table, after checking that the table is the file the builder wrote, for this
    registry, clip table and split. Readers need this: nothing in the table itself says what it was built from."""
    info_path = os.path.join(os.path.dirname(os.path.abspath(captions_path)), "build_info.json")
    if not os.path.exists(info_path):
        raise ValueError(f"No build_info.json beside {captions_path}: rebuild the captions.")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    problems = [what for what, same in (
        ("the file has changed since it was built", info.get("captions_sha256") == file_sha256(captions_path)),
        ("another routing registry", info.get("routing_sha256") == routing.sha256),
        ("another clip table", info.get("clips_sha256") == file_sha256(clips_path)),
        (f"another split than {split!r}", info.get("split") == split)) if not same]
    if problems:
        raise ValueError(f"The caption table does not belong to this run: {'; '.join(problems)}. Rebuild it.")
    return info
