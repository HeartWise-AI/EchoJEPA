# data/derive_report_labels.py

"""Per-patient bicuspid aortic valve and 3-class pericardial effusion labels for the cleaned DeepECHO report export.

Rules: Robert Avram, 2026-12-10 and 2026-12-11 (Notion "DeepECHO report labels: bicuspid aortic valve + pericardial
effusion"). The prompts and the scrubbing are those of the 2026-12-10 calibration labels (`report_label_prompts.py`).

Bicuspid aortic valve (BAV), per patient:
- a report is BAV evidence when the judge calls it bicuspid (definite) or the aortic valve unicuspid or quadricuspid;
- a patient with at least one such report is BAV, and so is every study of that patient that has aortic valve
  findings or a conclusion (the same eligibility as a negative, so no era carries only positives);
- a replaced valve is a prosthesis: the report that describes an aortic prosthesis and every later study of the patient
  are masked; a patient whose only statements are hedged ("possible", "probable") is masked;
- every other study with aortic valve findings or a conclusion is negative. BAV patients with a tricuspid or denied
  report are kept positive and flagged in `bav_patient_conflict`.

Pericardial effusion, per study, 3 classes (`pe_class3`): 0 no effusion, 1 effusion present but not significant,
2 significant by Robert's rule (moderate or severe, largest measurement over 10 mm, or a haemodynamic effect).
Reports whose pericardial statements are all plain negatives ("Pas d'épanchement péricardique") are 0 without the
judge; reports with no pericardium findings and no pericardial sentence in the conclusion stay empty.

Steps (outputs hold report text and patient identifiers: keep them on the NAS, outside the repository):

    python data/derive_report_labels.py effusion-inputs --reports <clean.parquet> --work-dir <dir>
    ANTHROPIC_API_KEY=... python data/derive_report_labels.py judge effusion --reports <clean.parquet> --work-dir <dir>
    ANTHROPIC_API_KEY=... python data/derive_report_labels.py judge morph --reports <clean.parquet> --work-dir <dir>
    python data/derive_report_labels.py assemble --bicuspid-reports <clean_bicuspid.parquet> \
        --bicuspid-judge-dir <dir with the 2026-12-10 bicuspid inputs.parquet and judge_run{1,2,3}.jsonl> \
        --work-dir <dir> --out <clean_labels_v2.parquet>

`judge morph` covers the unicuspid and quadricuspid reports that the 2026-12-10 bicuspid run's pattern skipped.

Labels v2.1 (`assemble --mask-ross-transplant`, Robert 2026-12-16; off by default, and then the output is labels v2
exactly): a Ross procedure (the pulmonary autograft replaces the aortic valve) and a heart transplant (the native valve
is gone) are masked like a prosthesis: the report that states one and every later study of the patient. They are found
by sentence patterns (no judge) over the report's narrative fields (`ROSS_TRANSPLANT_FIELDS`, the indication
included); a planned or discussed procedure, a relative's, a denied one, another organ's transplant and a vascular
graft do not count. `bav_label_reason` is then `prosthesis`, else `ross`, else `transplant` (in this order when
several apply); `av_replaced` covers the three. A tricuspid or denied report inside a Ross or transplant window is not
counted against a BAV patient (`bav_patient_conflict`); a bicuspid report there still makes the patient BAV. The new
columns are `av_ross_report`, `heart_transplant_report` (the report states it) and `av_ross_window`,
`heart_transplant_window` (that report or a later one). `--summary-dir` writes the summary files elsewhere than the
work dir (default: the work dir).
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report_label_prompts as P  # noqa: E402

VERSION = "2026-12-11 labels v2 (per-patient BAV, 3-class effusion)"
VERSION_V2_1 = "2026-12-16 labels v2.1 (labels v2 + Ross procedure and heart transplant masked like a prosthesis)"
MODEL = "claude-haiku-5-5"
AV, CONCL, PERI, IND = "Aortic valve findings", "Report conclusions findings", "Pericardium findings", "MHI Indications cliniques findings"

SPLIT = re.compile(r"//|(?<=[.;!?])\s+|\n")
PERICARDIAL = re.compile(r"p[ée]ricard|tamponn?ade|h[ée]mop[ée]ricard", re.I)
EFFUSION_WORD = re.compile(r"[ée]panchement|d[ée]collement|collection|h[ée]matome|caillot", re.I)
PLAIN_NEGATIVE = re.compile(
    r"^\W*(pas\s+d['’]\s*|absence\s+d['’]\s*|aucun\s+)[ée]panchement\s+p[ée]ricardique"
    r"(\s+(visualis[ée]|liquidien|r[ée]siduel|post-?op[ée]?r?a?t?o?i?r?e?|d[ée]cel[ée]|vu|actuel(lement)?|ce\s+jour))?\W*$"
    r"|^\W*p[ée]ricarde\s+(normal|sec)\W*$|^\W*pas\s+d['’]\s*anomalie\s+(significative\s+)?du\s+p[ée]ricarde\W*$", re.I)
BICUSPID_PATTERN = r"[bv]i\s?-?cusp|morpholog"  # the 2026-12-10 bicuspid run
MORPH_PATTERN = r"unicusp|monocusp|quadricusp|quadri-cusp"


def text(df, col, separators=True):
    """Column as stripped text; `separators` turns the export's _x000B_ line breaks into " // " (the 2026-12-10
    bicuspid run kept them raw, so the uni/quadricuspid inputs do too and their text ids match that run's)."""
    if col not in df:
        return pd.Series("", index=df.index)
    s = df[col].astype(object).where(df[col].notna(), "").astype(str)
    return (s.str.replace("_x000B_", " // ", regex=False) if separators else s).str.strip()


def text_id(t):
    return hashlib.sha256(t.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- effusion inputs

def effusion_input(pericardium, conclusion):
    """(route, judge text): route is "judge", "none" (plain negatives only) or "not_stated"."""
    peri = [x.strip() for x in SPLIT.split(pericardium) if x.strip()]
    concl = [x.strip() for x in SPLIT.split(conclusion) if x.strip() and PERICARDIAL.search(x)]
    if not peri and not concl:
        return "not_stated", ""
    statements = [x for x in peri if PERICARDIAL.search(x) or EFFUSION_WORD.search(x)] + concl
    if all(PLAIN_NEGATIVE.match(x) for x in statements):
        return "none", ""
    parts = ([f"Pericardium findings: {' // '.join(peri)}"] if peri else []) + \
            ([f"Conclusion (pericardial sentences): {' // '.join(concl)}"] if concl else [])
    return "judge", P.scrub("\n".join(parts))


def effusion_inputs(reports):
    routed = [effusion_input(p, c) for p, c in zip(text(reports, PERI), text(reports, CONCL))]
    d = pd.DataFrame({"row": np.arange(len(reports)), "shortcut": [r for r, _ in routed], "judge_input": [t for _, t in routed]})
    d["text_id"] = d.judge_input.map(lambda t: text_id(t) if t else "")
    return d


def morph_inputs(reports):
    ind, av, co = (text(reports, c, separators=False) for c in (IND, AV, CONCL))
    hit = lambda pat: av.str.contains(pat, case=False) | co.str.contains(pat, case=False)
    m = (hit(MORPH_PATTERN) & ~hit(BICUSPID_PATTERN)).to_numpy()
    build = lambda i, a, o: "\n".join(([f"Indication (context only): {P.scrub(i)}"] if i else []) +
                                      [f"Aortic valve findings: {P.scrub(a) or '(empty)'}", f"Conclusion: {P.scrub(o) or '(empty)'}"])
    d = pd.DataFrame({"row": np.flatnonzero(m), "judge_input": [build(i, a, o) for i, a, o in zip(ind[m], av[m], co[m])]})
    d["text_id"] = d.judge_input.map(text_id)
    return d


# ---------------------------------------------------------------- judge

def run_judge(texts, system, schema, prefix, out_prefix, runs=(1, 2, 3), threads=8):
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=10)
    lock = threading.Lock()

    def one(run, t_id, fh):
        try:
            r = client.messages.create(model=MODEL, max_tokens=600,
                                       system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                       messages=[{"role": "user", "content": prefix + texts[t_id]}],
                                       extra_body={"output_config": {"format": {"type": "json_schema", "schema": schema}},
                                                   "thinking": {"type": "disabled"}})
            raw = "".join(b.text for b in r.content if b.type == "text")
            rec = {"text_id": t_id, "run": run, "stop": r.stop_reason, "raw": raw,
                   "usage": [r.usage.input_tokens, r.usage.output_tokens, r.usage.cache_read_input_tokens or 0,
                             r.usage.cache_creation_input_tokens or 0]}
            try:
                rec["out"] = json.loads(raw)
            except ValueError:
                rec["out"] = None
        except Exception as e:  # recorded, retried on the next attempt
            rec = {"text_id": t_id, "run": run, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    for attempt in range(3):
        for run in runs:
            path = Path(f"{out_prefix}_judge_run{run}.jsonl")
            done = {json.loads(x)["text_id"] for x in path.open() if json.loads(x).get("out") is not None} if path.exists() else set()
            todo = [t for t in texts if t not in done]
            print(time.strftime("%H:%M:%S"), f"attempt {attempt} run {run}: {len(todo)} to do", flush=True)
            if todo:
                with path.open("a") as fh, ThreadPoolExecutor(threads) as pool:
                    list(pool.map(lambda t: one(run, t, fh), todo))


def majority(pattern):
    """`pattern` has "{}" for the run number (".../effusion_judge_run{}.jsonl"). text_id -> majority answer of the judge runs (one answer per run; the first answer of the majority label gives
    the evidence and the measurement)."""
    runs, seen = defaultdict(list), defaultdict(set)
    for k in (1, 2, 3):
        path = Path(str(pattern).format(k))
        if not path.exists():
            continue
        for line in path.open():
            x = json.loads(line)
            if x.get("out") is not None and k not in seen[x["text_id"]]:
                seen[x["text_id"]].add(k)
                runs[x["text_id"]].append(x["out"])
    out = {}
    for t, rr in runs.items():
        top = lambda f: Counter(str(r[f]) for r in rr).most_common(1)[0][0]
        label = top("label")
        first = next(r for r in rr if str(r["label"]) == label)
        out[t] = {**{f: top(f) for f in rr[0] if f not in ("evidence", "max_size_mm")}, "label": label,
                  "evidence": first["evidence"], "max_size_mm": first.get("max_size_mm"),
                  "runs": "|".join(str(r["label"]) for r in rr), "n_runs": len(rr)}
    return out


# ---------------------------------------------------------------- labels

def effusion_class(answer):
    """0 no effusion, 1 present but not significant, 2 significant (Robert's rule)."""
    if answer["label"] == "1":
        return 2.0
    return 1.0 if answer["effusion_present"] == "yes" else 0.0


def prosthesis_regex(av, concl):
    s_av, s_co = P._sentences(av), P._sentences(concl)
    return any(P._PROSTH.search(x) and not P._NOT_AV.search(x) for x in s_av) or \
        any(P._PROSTH.search(x) and re.search(r"aort|TAVI|TAVR|RVA", x, re.I) and not P._NOT_AV.search(x) for x in s_co)


# ---------------------------------------------------------------- Ross procedure and heart transplant (labels v2.1)

# Narrative fields the Ross and transplant patterns read (a transplant is often stated in the indication or in a
# chamber's findings only). Not read: the referring clinic, the physician, the technical quality, the graded columns.
ROSS_TRANSPLANT_FIELDS = (
    IND, CONCL, AV, "Pulmonary valve findings", "Aorta findings", "Left ventricule findings", "Left atrial findings",
    "Right Atrial findings", "Right ventricule findings", "Mitral valve findings", "Tricuspid valve findings",
    "Inter-atrial septum findings", "Ventricular septum findings", "Pericardium findings", "Other findings",
    "Report recommendations findings", "Left atrial appendage findings", "Pulmonary arteries findings",
    "Pulmonary veins findings", "Hepatic veins findings", "Inferior vena cava findings")
_CANDIDATE = re.compile(r"ross|greff|transpl|\bh?tx\b|rejet|heart|\boht\b", re.I)   # cheap pre-filter of a field
# A relative's procedure or a donor's heart is not the patient's.
_RELATIVE = re.compile(r"\bp[èe]re\b|\bm[èe]re\b|\bfr[èe]re|\bs(?:oe|œ)urs?\b|\bfils\b|\bfilles?\b|\bfamil|\bcousin|"
                       r"\boncles?\b|\btantes?\b|\bparents?\b|donneu|\bdonor", re.I)
# Ross: the word, or the pulmonary autograft in aortic position. A pulmonary homograft alone (also used for other
# repairs) and a Konno alone are not a Ross.
ROSS = re.compile(r"\bross\b|\bauto-?\s?greffe\s+(?:de\s+la\s+valve\s+)?pulmonaire|\bauto-?\s?greffe\s+en\s+position\s+aortique", re.I)
# Done: these words win over a planning word in the same sentence ("redo", "statut post", the autograft described).
ROSS_DONE = re.compile(r"\bs/?p\b|\bpost\b|post-|statut|status|\bredo\b|auto-?\s?greffe|homo-?\s?greffe|\bpo\b|\bj\s?\d|"
                       r"jour\s+\d|op[ée]r[ée]|\bsubi|ATCD|ant[ée]c[ée]dent", re.I)
# Planned, discussed or one option among others: not (yet) a Ross.
ROSS_PLANNED = re.compile(
    r"pr[ée][- ]?op|\bpr[ée]\b|\bp[ée]-?op\b|pr[ée][- ]?ross|attente|pourrait|propos|sugg[ée]r|recommand|protocole|"
    r"pr[ée]vue?s?\b|pr[ée]vision|[àa]\s+venir|candidat|envisag|planifi|annul(?!o)|"
    r"refus|\bvs\.?\b|versus|\bou\s+(?:une?\s+)?(?:RVA|PVA|Bentall|TAVI|bio|m[ée]ca|plastie|Yacoub|David)|possib|discussion|"
    r"discut|consid[ée]r|r[ée]f[ée]r|[ée]valuation\s+pr[ée]|bilan\s+pr[ée]|en\s+vue|\bross\s*\?|futur|[ée]ventuel|\bavant\b", re.I)
# Heart transplant, explicit ("greffe cardiaque", "coeur greffé", "transplantation cardiaque", "Tx cardiaque", English).
TRANSPLANT_HEART = re.compile(
    r"(?:greff(?:e|[ée]e?s?)|transplant\w*|\bH?Tx)\s+(?:combin[ée]e\s+)?(?:de\s+|du\s+)?(?:cardiaque|cardique|c(?:oe|œ)ur|"
    r"cardio-?pulmonaire)|c(?:oe|œ)ur\s+(?:greff|transplant)|heart\s+transplant|\bOHT\b|\bHTx\b", re.I)
# A graft or transplant without the organ ("greffé en ...", "suivi greffe", "rejet", "fonction du greffon"); an
# auto-, homo-, allo- or xenograft is not one.
TRANSPLANT_ANY = re.compile(
    r"(?<!auto-)(?<!homo-)(?<!allo-)(?<!xéno-)(?<!xeno-)(?<!auto )(?<!homo )\bgreff(?:e|[ée]e?s?)\b|\bre-?greffe\b|"
    r"\btransplant(?:ation|[ée]e?s?)?\b|\brejets?\b|fonction\s+(?:du\s+)?greffon|\bgreffon\s+cardiaque", re.I)
# Done, about the transplant itself (a "post" about something else does not count).
TRANSPLANT_DONE = re.compile(r"post[- ]?\s?(?:greff|transpl|tx\b)|\bs/?p\s+(?:\w+\s+){0,2}?(?:greff|transpl|tx\b)|statut\s+post|"
                             r"status\s+post|\bredo\b|re-?greffe|fonction\s+(?:du\s+)?greffon|"
                             r"greff[ée]e?s?\s+(?:cardiaque\s+)?(?:depuis|en|le|il\s+y\s+a|\d)\b", re.I)
TRANSPLANT_PLANNED = re.compile(
    r"pr[ée][- ]?(?:greff|transpl|tx)|\bpr[ée]\b\s*-?\s*(?:\w+\s*/\s*)?(?:greff|transpl|L?VAD|HM\s?\d|heart\s?mate)|attente|"
    r"candidat|\bliste|[ée]ligib|refus|contre-?\s?indi|pont\s+(?:[àa]\s+)?(?:la\s+)?(?:greff|transpl)|bridge|en\s+vue|"
    r"[ée]val\w*\s+(?:pour\s+|de\s+)?(?:la\s+)?(?:greff|transpl)|possib|discussion|discut|envisag|futur|"
    r"indication\s+de\s+(?:greff|transpl)|\bL?VAD\b|\bHM\s?[23I]|heart\s?mate|\bDAV\b|\bLVD\b|consid[ée]r|\blist[ée]e?s?\b|"
    r"\bou\s+(?:une?\s+)?(?:greff|transpl)", re.I)
TRANSPLANT_DENIED = re.compile(r"(?:pas\s+de|sans|aucune?|non)\s+(?:\w+\s+){0,2}?(?:greff|transpl)", re.I)
_ORGAN = (r"(?:r[ée]nale?s?|reins?|h[ée]patiques?|foie|pulmonaires?|poumons?|bi-?pulmonaires?|moelles?|cellules?\s+souches|"
          r"h[ée](?:pa|ap)tiques?|h[ée]matopo\w*|corn[ée]es?|osseuses?|cutan[ée]es?|peau|pancr[ée]a\w*|intestin\w*|ilots?|"
          r"kidney|liver|lung|marrow|CSH|GCSH)")
TRANSPLANT_OTHER_ORGAN = re.compile(
    r"(?:greff\w*|transplant\w*|\bTx)\s+(?:combin[ée]e\s+)?(?:de\s+(?:la\s+|l['’]\s*)?|du\s+|d['’]\s*|des\s+)?(?:\w+\s+)?"
    + _ORGAN + r"\b|\b" + _ORGAN + r"\s+(?:greff|transpl)|allogreff|autogreffe\s+de\s+(?:moelle|cell)|\bGVHD?\b|allog[ée]n|"
    r"chimio|radioth|lymphom|leuc[ée]mi|my[ée]lom", re.I)
TRANSPLANT_CLINIC = re.compile(r"clinique\s+(?:de\s+)?(?:greff|transpl)|vu\s+en\s+greffe|[ée]quipe\s+de\s+(?:greff|transpl)", re.I)
TRANSPLANT_VASCULAR = re.compile(
    r"\bgreffons?\s+(?:\w+\s+)?(?:aort|ao\b|veineu|mammaire|marginal|coronar|prot|vasc|tube|dacron|#)|"
    r"greff\w*\s+(?:de\s+(?:l['’]\s*)?|d['’]\s*)?(?:aort|aorte|valv|veine|veineu|mammaire|saph|coronar|vasc|AMI)", re.I)
TRANSPLANT_GRAFT_FUNCTION = re.compile(r"(?:fonction|fct|dysfonction\w*|dysfct)\s+(?:\w+\s+)?(?:du\s+)?greffon(?!\s+aort)|\brejets?\b", re.I)


def ross_sentence(s):
    """True when the sentence states that the patient had a Ross procedure (not planned, discussed or a relative's)."""
    if not ROSS.search(s) or _RELATIVE.search(s):
        return False
    return bool(ROSS_DONE.search(s)) or not ROSS_PLANNED.search(s)


def transplant_sentence(s):
    """True when the sentence states that the patient had a heart transplant. Without the organ named, another
    organ's transplant, a transplant clinic visit and a vascular graft do not count."""
    heart = TRANSPLANT_HEART.search(s)
    if not (heart or TRANSPLANT_ANY.search(s)):
        return False
    done = TRANSPLANT_DONE.search(s)
    if (TRANSPLANT_DENIED.search(s) and not done) or _RELATIVE.search(s) or (TRANSPLANT_PLANNED.search(s) and not done):
        return False
    if heart:
        return True
    if TRANSPLANT_OTHER_ORGAN.search(s) or (TRANSPLANT_CLINIC.search(s) and not done):
        return False
    return not (TRANSPLANT_VASCULAR.search(s) and not TRANSPLANT_GRAFT_FUNCTION.search(s))


def ross_transplant_reports(rep, fields=ROSS_TRANSPLANT_FIELDS):
    """Per report: (states a Ross procedure, states a heart transplant), from the sentences of `fields`."""
    ross, transplant = np.zeros(len(rep), bool), np.zeros(len(rep), bool)
    for col in fields:
        for i, t in enumerate(text(rep, col)):
            if t and (not ross[i] or not transplant[i]) and _CANDIDATE.search(t):
                for x in P._sentences(t):
                    ross[i] = ross[i] or ross_sentence(x)
                    transplant[i] = transplant[i] or transplant_sentence(x)
    return pd.Series(ross, index=rep.index), pd.Series(transplant, index=rep.index)


def from_first(patient, date, flag):
    """The reports that are flagged, or dated on or after the patient's first flagged report."""
    k = pd.DataFrame({"pid": patient, "date": date, "flag": flag})
    first = pd.Series(k[k.flag].groupby("pid").date.min().reindex(patient.to_numpy()).to_numpy(), index=patient.index)
    return flag | (first.notna() & (date >= first))


def patient_bav_labels(patient, date, definite, uncertain, contra, prosthesis, has_text, ross=None, transplant=None):
    """Per-study BAV label (1, 0 or NaN) and reason from per-report evidence; all inputs are aligned Series. `ross` and
    `transplant` (labels v2.1; None: labels v2) mask like `prosthesis`, and contra evidence in their windows is not
    counted."""
    k = pd.DataFrame({"pid": patient, "date": date, "bav": definite, "unc": uncertain, "contra": contra, "prosth": prosthesis})
    g = k.groupby("pid")
    bav = patient.map(g.bav.any()).astype(bool)
    uncertain_only = ~bav & patient.map(g.unc.any()).astype(bool)
    first = pd.Series(k[k.prosth].groupby("pid").date.min().reindex(patient.to_numpy()).to_numpy(), index=patient.index)
    replaced = prosthesis | (first.notna() & (date >= first))
    masks, names = [replaced], ["prosthesis"]
    if ross is not None or transplant is not None:
        none = pd.Series(False, index=patient.index)
        ross_window = from_first(patient, date, none if ross is None else ross.astype(bool))
        transplant_window = from_first(patient, date, none if transplant is None else transplant.astype(bool))
        k["contra"] = contra & ~ross_window & ~transplant_window
        masks, names = [replaced, ross_window, transplant_window], ["prosthesis", "ross", "transplant"]
        replaced = replaced | ross_window | transplant_window
    conflict = bav & patient.map(k.groupby("pid").contra.any()).astype(bool)
    reason = pd.Series(np.select(masks + [~has_text, bav, uncertain_only],
                                 names + ["no_av_text", "bav_patient", "uncertain_only"], "negative"), index=patient.index)
    label = reason.map({"bav_patient": 1.0, "negative": 0.0})
    return label, reason, bav, conflict, replaced


def assemble(rep, bic_rows, bic, mor_rows, mor, eff_rows, eff, allow_missing=False, mask_ross_transplant=False):
    rep = rep.copy()
    av, co = text(rep, AV), text(rep, CONCL)
    date = pd.to_datetime(rep["StudyDate"], errors="coerce")
    idx = rep.index

    morph, vstat, stmt = (pd.Series("", index=idx) for _ in range(3))
    for rows, res in ((bic_rows, bic), (mor_rows, mor)):
        for row, t in zip(rows.row, rows.text_id):
            if t in res:
                i = idx[row]
                morph[i], vstat[i], stmt[i] = res[t]["morphology_stated"], res[t]["valve_status"], res[t]["bicuspid_statement"]
    judged = vstat != ""
    prx = pd.Series([prosthesis_regex(a, c) for a, c in zip(av, co)], index=idx)
    prosthesis = prx.where(~judged, vstat != "native").astype(bool)
    tri = pd.Series([any(P._TRI_AV.search(x) for x in P._sentences(a) + P._sentences(c)) for a, c in zip(av, co)], index=idx)

    cat = rep["bicuspid_category"].astype(str)
    other_morph = morph.isin(["unicuspid", "quadricuspid"])
    definite = (stmt == "definite") | other_morph | (cat == "bicuspid")
    uncertain = (cat == "uncertain") | (stmt == "uncertain")
    contra = ((cat == "not_bicuspid") & ~other_morph) | (tri & ~definite & ~uncertain)
    has_text = (av != "") | (co != "")
    extra = {}
    if mask_ross_transplant:
        ross, transplant = ross_transplant_reports(rep)
        extra = {"ross": ross, "transplant": transplant}
    label, reason, bav, conflict, replaced = patient_bav_labels(rep["Dossier"], date, definite, uncertain, contra, prosthesis,
                                                                has_text, **extra)

    rep["av_morphology_report"] = np.select(
        [prosthesis & ~definite, morph.eq("unicuspid"), morph.eq("quadricuspid"), definite, uncertain, contra],
        ["prosthesis", "unicuspid", "quadricuspid", "bicuspid", "uncertain", "tricuspid_or_denied"], "not_stated")
    rep["av_prosthesis_report"] = prosthesis
    rep["av_replaced"] = replaced
    if mask_ross_transplant:
        rep["av_ross_report"], rep["heart_transplant_report"] = ross, transplant
        rep["av_ross_window"] = from_first(rep["Dossier"], date, ross)
        rep["heart_transplant_window"] = from_first(rep["Dossier"], date, transplant)
    rep["bav_patient"] = bav
    rep["bav_patient_conflict"] = conflict
    rep["bav_label"] = label
    rep["bav_label_reason"] = reason

    cls = pd.Series(np.nan, index=idx)
    present, grade, hemo, ev, runs = (pd.Series("", index=idx) for _ in range(5))
    mm = pd.Series(np.nan, index=idx)
    src = pd.Series("not_stated", index=idx)
    missing = 0
    for row, route, t in zip(eff_rows.row, eff_rows.shortcut, eff_rows.text_id):
        i = idx[row]
        if route == "none":
            cls[i], src[i] = 0.0, "rule_plain_negative"
        elif route == "judge":
            a = eff.get(t)
            if a is None:
                missing += 1
                src[i] = "not_judged"
                continue
            cls[i], src[i] = effusion_class(a), "judge"
            present[i], grade[i], hemo[i], ev[i], runs[i] = a["effusion_present"], a["grade_stated"], a["haemodynamic_effect"], a["evidence"], a["runs"]
            mm[i] = a["max_size_mm"] if a["max_size_mm"] not in (None, "None") else np.nan
    if missing and not allow_missing:
        raise SystemExit(f"{missing} effusion reports are not judged yet")
    rep["pe_class3"] = cls
    rep["pe_significant"] = cls.map({0.0: 0.0, 1.0: 0.0, 2.0: 1.0})
    rep["pe_present"] = cls.map({0.0: 0.0, 1.0: 1.0, 2.0: 1.0})
    rep["pe_grade_stated"], rep["pe_max_size_mm"], rep["pe_haemodynamic_effect"] = grade, mm, hemo
    rep["pe_evidence"], rep["pe_judge_runs"], rep["pe_source"] = ev, runs, src
    rep["labels_v2_version"] = VERSION_V2_1 if mask_ross_transplant else VERSION
    checks = {"prosthesis_regex_judge_agreement": float((prx[judged] == (vstat[judged] != "native")).mean()),
              "judged_av_rows": int(judged.sum()), "effusion_not_judged": missing}
    if mask_ross_transplant:
        checks.update({"ross_reports": int(ross.sum()), "heart_transplant_reports": int(transplant.sum()),
                       "ross_reports_judged": int((ross & judged).sum()),
                       "ross_reports_judged_native": int((ross & judged & (vstat == "native")).sum())})
    return rep, checks


def summary(rep):
    pts = rep.drop_duplicates("Dossier")
    out = {"reports": len(rep), "patients": len(pts), "bav_patients": int(pts.bav_patient.sum()),
           "bav_patients_conflict": int(pts.bav_patient_conflict.sum()),
           "bav_label_reason": rep.bav_label_reason.value_counts().to_dict(),
           "av_morphology_report": rep.av_morphology_report.value_counts().to_dict(),
           "pe_class3": {str(k): int(v) for k, v in rep.pe_class3.value_counts(dropna=False).items()},
           "pe_source": rep.pe_source.value_counts().to_dict(),
           "pe_grade_stated_judged": rep.pe_grade_stated[rep.pe_source == "judge"].value_counts().to_dict(),
           "pe_haemodynamic_effect_present": int((rep.pe_haemodynamic_effect == "present").sum())}
    for c in ("av_ross_report", "heart_transplant_report", "av_ross_window", "heart_transplant_window"):
        if c in rep:
            out[c] = {"reports": int(rep[c].sum()), "patients": int(rep.Dossier[rep[c]].nunique())}
    year = rep.groupby("StudyDate_Year").agg(
        reports=("bav_label", "size"), bav_1=("bav_label", lambda x: int((x == 1).sum())), bav_0=("bav_label", lambda x: int((x == 0).sum())),
        pe_0=("pe_class3", lambda x: int((x == 0).sum())), pe_1=("pe_class3", lambda x: int((x == 1).sum())), pe_2=("pe_class3", lambda x: int((x == 2).sum())))
    return out, year


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("effusion-inputs")
    a.add_argument("--reports", required=True)
    a.add_argument("--work-dir", required=True)
    j = sub.add_parser("judge")
    j.add_argument("task", choices=["effusion", "morph"])
    j.add_argument("--reports", required=True)
    j.add_argument("--work-dir", required=True)
    j.add_argument("--runs", default="1,2,3", help="Comma-separated run numbers; separate processes may run different runs.")
    j.add_argument("--threads", type=int, default=8)
    s = sub.add_parser("assemble")
    s.add_argument("--bicuspid-reports", required=True, help="df_report_..._clean_bicuspid.parquet (2026-12-10).")
    s.add_argument("--bicuspid-judge-dir", required=True)
    s.add_argument("--work-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--allow-missing", action="store_true", help="Dry run while the effusion judge is still running.")
    s.add_argument("--mask-ross-transplant", action="store_true",
                   help="Labels v2.1: mask a Ross procedure and a heart transplant like a prosthesis (default: labels v2).")
    s.add_argument("--summary-dir", help="Where the summary JSON and the counts by year go (default: --work-dir).")
    args = p.parse_args(argv)
    os.umask(0o077)
    w = Path(args.work_dir)
    if args.cmd == "effusion-inputs":
        effusion_inputs(pd.read_parquet(args.reports, columns=[PERI, CONCL])).to_parquet(w / "effusion_inputs.parquet", index=False)
    elif args.cmd == "judge":
        runs = tuple(int(x) for x in args.runs.split(","))
        if args.task == "effusion":
            d = pd.read_parquet(w / "effusion_inputs.parquet")
            d = d[d.shortcut == "judge"]
            system, schema, prefix = P.EFFUSION, P.EFFUSION_SCHEMA, "Report: "
        else:
            d = morph_inputs(pd.read_parquet(args.reports, columns=[IND, AV, CONCL]))
            d.to_parquet(w / "morph_inputs.parquet", index=False)
            system, schema, prefix = P.BICUSPID, P.BICUSPID_SCHEMA, "Report:\n"
        texts = dict(zip(d.text_id, d.judge_input))
        print(args.task, "reports", len(d), "distinct texts", len(texts), flush=True)
        run_judge(texts, system, schema, prefix, w / args.task, runs, args.threads)
    else:
        if os.path.abspath(args.out) == os.path.abspath(args.bicuspid_reports):
            raise SystemExit("--out must differ from --bicuspid-reports")
        b = Path(args.bicuspid_judge_dir)
        rep, checks = assemble(pd.read_parquet(args.bicuspid_reports),
                               pd.read_parquet(b / "inputs.parquet"), majority(b / "judge_run{}.jsonl"),
                               pd.read_parquet(w / "morph_inputs.parquet"), majority(w / "morph_judge_run{}.jsonl"),
                               pd.read_parquet(w / "effusion_inputs.parquet"), majority(w / "effusion_judge_run{}.jsonl"), args.allow_missing,
                               args.mask_ross_transplant)
        out, year = summary(rep)
        print(json.dumps({**checks, **out}, indent=1, default=str))
        print(year.to_string())
        if not args.allow_missing:
            tmp = args.out + ".tmp"
            rep.to_parquet(tmp, index=False)
            os.replace(tmp, args.out)
            d = Path(args.summary_dir) if args.summary_dir else w
            year.to_csv(d / "labels_v2_counts_by_year.csv")
            (d / "labels_v2_summary.json").write_text(json.dumps({**checks, **out}, indent=1, default=str))


if __name__ == "__main__":
    main()
