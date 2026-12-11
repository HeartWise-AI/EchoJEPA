# data/report_label_prompts.py

"""LLM-judge prompts, JSON schemas, text scrubbing and regex helpers for the DeepECHO report labels
(bicuspid aortic valve, pericardial effusion). Verbatim from the 2026-12-10 calibration labels
(CardioAgent clinical_bench mhi_echo_calib v3, Robert's rules); used by data/derive_report_labels.py."""

import re



EFFUSION_NOTION = """You are a cardiologist labelling the pericardium section of French-language transthoracic echocardiogram reports from the Montreal Heart Institute. Sentences in a report may be separated by " // ".

Task: decide whether the report describes a MODERATE OR LARGE PERICARDIAL EFFUSION, using exactly the rule below. Judge only what the text says.

Step 1 - extract:
- effusion_present: "yes" if a pericardial effusion (épanchement péricardique, décollement péricardique, liquide/collection péricardique, hémopéricarde, organised effusion, clot or haematoma in the pericardial space) is currently present. "no" if it is denied ("Pas d'épanchement péricardique"), resolved, drained with nothing residual, or not mentioned. Pleural effusion (épanchement pleural), ascites and epicardial fat (graisse épicardique) are NOT pericardial effusions.
- grade_stated: the size grade the report itself gives to the pericardial effusion: "minimal" (minime, trace, physiologique, discret, millimétrique, non significatif), "mild" (léger, petit, faible), "moderate" (modéré, moyen), "severe" (sévère, important, large, abondant, volumineux, massif), or "none" if no grade word is used. If a range is given, use the higher grade ("léger à modéré" -> "moderate"). If different locations have different grades, use the highest.
- max_size_mm: the largest measurement of the pericardial effusion in millimetres (convert cm to mm; for a range such as "9-17 mm" or "16 à 21 mm" use the upper value). null if no measurement is given. Ignore measurements of anything else (pericardial thickness, fat, vena cava, percentages of respiratory variation).
- haemodynamic_effect: "present" if the report affirms tamponade, pre-tamponade, compression or collapse of a cardiac chamber (even partial), haemodynamic compromise/repercussion, or SIGNIFICANT respiratory variation of mitral/tricuspid flow attributed to the effusion. "absent" if these are explicitly denied ("pas de signes de compression", "sans répercussion hémodynamique", "non compressif", "variations respiratoires non significatives"). "not_mentioned" otherwise.

Step 2 - label:
label = 1 if effusion_present is "yes" AND at least one of:
  (a) grade_stated is "moderate" or "severe";
  (b) max_size_mm is strictly greater than 10;
  (c) haemodynamic_effect is "present".
Otherwise label = 0. In particular: no effusion -> 0; a minimal, physiological, mild or unqualified effusion with no measurement above 10 mm and no haemodynamic effect -> 0; exactly 10 mm -> 0; a past tamponade that has been drained with no residual effusion -> 0. A measurement above 10 mm makes the label 1 even if the report calls the effusion minimal or mild.

Examples:
- "Pas d'épanchement péricardique" -> effusion_present no, label 0
- "Épanchement péricardique minime" -> yes, minimal, null, not_mentioned, label 0
- "Minime épanchement péricardique de 7 mm en regard de l'oreillette droite sans compromis hémodynamique" -> yes, minimal, 7, absent, label 0
- "Épanchement péricardique mesurant 16 à 21 mm, localisé en regard du VD. Pas de compression du VD." -> yes, none, 21, absent, label 1
- "Épanchement péricardique circonférentiel modéré mesurant 9-17 mm" -> yes, moderate, 17, not_mentioned, label 1
- "Épanchement péricardique loculé sévère mesuré à 30mm en regard de l'OD avec compression partielle des cavités droites" -> yes, severe, 30, present, label 1
- "Pas d'épanchement péricardique. // Présence d'épanchement pleural droit" -> no, label 0

Answer with one JSON object only, with the keys effusion_present, grade_stated, max_size_mm, haemodynamic_effect, label, evidence. "evidence" is the short phrase quoted from the report that decided the label (empty string if there is no effusion)."""

EFFUSION_RULINGS = """

Additional rulings from the reviewing cardiologist (they refine the rule above; apply them):
- Respiratory variation counts as haemodynamic effect only when BOTH the mitral and the tricuspid respiratory variation are significant: the report calls both significant, or makes one statement of significant respiratory variation that is not limited to one valve. Variation that is significant at only one valve, "limite", given only as percentages without being called significant, or said not to be explained by the effusion is NOT haemodynamic effect.
- A pericardial haematoma or clot measured above 10 mm is positive (effusion_present "yes", max_size_mm its size), even when the word "épanchement" is not used.
- Signs of constriction (éléments constrictifs, bouncing septal, annulus reversus, flot veineux hépatique expiratoire renversé) are NOT haemodynamic effect. They make no difference to the label: only an effusion that is itself moderate, severe or above 10 mm is positive."""

EFFUSION = EFFUSION_NOTION + EFFUSION_RULINGS

EFFUSION_SCHEMA = {"type": "object", "additionalProperties": False,
    "required": ["effusion_present", "grade_stated", "max_size_mm", "haemodynamic_effect", "label", "evidence"],
    "properties": {"effusion_present": {"type": "string", "enum": ["yes", "no"]},
                   "grade_stated": {"type": "string", "enum": ["none", "minimal", "mild", "moderate", "severe"]},
                   "max_size_mm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                   "haemodynamic_effect": {"type": "string", "enum": ["present", "absent", "not_mentioned"]},
                   "label": {"type": "integer", "enum": [0, 1]},
                   "evidence": {"type": "string"}}}

BICUSPID = """You are a cardiologist labelling French-language transthoracic echocardiogram reports from the Montreal Heart Institute. Sentences may be separated by " // ". Each report gives up to three parts: "Indication" (the clinical question, CONTEXT ONLY), "Aortic valve findings" and "Conclusion".

Task: decide whether the report states that the patient's AORTIC valve is BICUSPID, using exactly the rule below. Judge only what the text says.

Step 1 - extract:
- valve_status: "mechanical" if the aortic valve is a mechanical prosthesis (prothèse mécanique, RVA mécanique, St-Jude, On-X, CarboMedics, ATS...). "bioprosthetic" if it is a biological or transcatheter prosthesis (bioprothèse, TAVI/TAVR/RVAP, prothèse trans-cathéter, valve-in-valve, Sapien, CoreValve/Evolut, Inspiris, Trifecta, Magna, Perceval, homogreffe, Ross autograft). "native" otherwise, including a repaired native valve (plastie, Yacoub, David, réimplantation) and when nothing is said. Use only the Aortic valve findings and Conclusion.
- morphology_stated: the morphology of the AORTIC valve stated in the Aortic valve findings or Conclusion: "bicuspid", "tricuspid", "unicuspid", "quadricuspid", or "not_stated". "Valve tricuspide", "insuffisance tricuspidienne" or "régurgitation tricuspide" alone describe the TRICUSPID valve, not the aortic valve: they are not an aortic morphology. "Valve aortique de structure normale" without a cusp count is "not_stated".
- bicuspid_statement: what the Aortic valve findings or Conclusion say about an aortic bicuspid valve. Any spelling counts: bicuspidie, bicuspide, bicuspid, "bicusp", vicuspidie, bicuspdie, bicuspedie, BIcuspidie, bicuspidisation, and type descriptions (raphé, fusion des feuillets droit et gauche / droit et non-coronarien, ouverture en "fish-mouth" attributed to a bicuspid valve).
  - "definite": affirmed without hedging, including "connue", "(connu)", "type 1", "avec raphé", "bicuspidisation", a known bicuspid valve described today.
  - "uncertain": hedged: possible, probable, suspectée, "suggestive de", "à exclure", "ne peut être exclue", "vs", "?", "morphologie difficile à préciser, possiblement bicuspide".
  - "denied": explicitly negated: "pas de bicuspidie", "bicuspidie exclue", "bicuspidie non vue", "sans évidence de bicuspidie", "valve aortique tricuspide (pas de bicuspidie)".
  - "not_mentioned": no statement about bicuspidy in the Aortic valve findings or Conclusion.
- in_indication_only: true if bicuspidy is mentioned in the Indication but neither in the Aortic valve findings nor in the Conclusion; false otherwise.

Step 2 - label:
- "prosthesis" if valve_status is "mechanical" or "bioprosthetic" (whatever the native valve was);
- else "bicuspid" if bicuspid_statement is "definite";
- else "uncertain" if bicuspid_statement is "uncertain";
- else "not_bicuspid" if bicuspid_statement is "denied", or morphology_stated is "tricuspid", "unicuspid" or "quadricuspid";
- else "unknown".
If the findings say "tricuspide" but the conclusion affirms a bicuspid valve (or the reverse), the bicuspid statement wins unless it is itself negated. A mention in the Indication alone never makes the label "bicuspid" or "uncertain"; it only sets in_indication_only.

Examples:
- Aortic valve findings: "Valve aortique tricuspide. // Pas d'insuffisance aortique" -> native, tricuspid, not_mentioned, false, label not_bicuspid
- Aortic valve findings: "Bicuspidie aortique avec raphé entre les feuillets droit et gauche. // Insuffisance aortique légère" -> native, bicuspid, definite, false, label bicuspid
- Aortic valve findings: "Valve aortique calcifiée, de morphologie difficile à préciser. Possible bicuspidie." -> native, not_stated, uncertain, false, label uncertain
- Conclusion: "Bicuspidie probable, à confirmer par ETO" -> native, not_stated, uncertain, false, label uncertain
- Aortic valve findings: "Valve aortique tricuspide, pas de bicuspidie" -> native, tricuspid, denied, false, label not_bicuspid
- Indication: "Bicuspidie connue, suivi" ; Aortic valve findings: "Pas d'insuffisance aortique" -> native, not_stated, not_mentioned, true, label unknown
- Indication: "Bicuspidie" ; Aortic valve findings: "Valve aortique bicuspide (connu). Trace d'insuffisance aortique" -> native, bicuspid, definite, false, label bicuspid
- Aortic valve findings: "Prothèse valvulaire aortique trans-cathéter (Sapien 3 26 mm) sur valve bicuspide" -> bioprosthetic, bicuspid, definite, false, label prosthesis
- Aortic valve findings: "Prothèse valvulaire aortique mécanique (St-Jude #23)" -> mechanical, not_stated, not_mentioned, false, label prosthesis
- Aortic valve findings: "Valve aortique de structure et de fonction normales" ; Conclusion: "Insuffisance tricuspidienne légère" -> native, not_stated, not_mentioned, false, label unknown
- Aortic valve findings: "Bicuspidie aortique. // Statut post Yacoub" -> native, bicuspid, definite, false, label bicuspid

Answer with one JSON object only, with the keys valve_status, morphology_stated, bicuspid_statement, in_indication_only, label, evidence. "evidence" is the short phrase quoted from the report that decided the label (empty string if nothing is said about the aortic valve morphology or a prosthesis)."""

BICUSPID_SCHEMA = {"type": "object", "additionalProperties": False,
    "required": ["valve_status", "morphology_stated", "bicuspid_statement", "in_indication_only", "label", "evidence"],
    "properties": {"valve_status": {"type": "string", "enum": ["native", "mechanical", "bioprosthetic"]},
                   "morphology_stated": {"type": "string", "enum": ["bicuspid", "tricuspid", "unicuspid", "quadricuspid", "not_stated"]},
                   "bicuspid_statement": {"type": "string", "enum": ["definite", "uncertain", "denied", "not_mentioned"]},
                   "in_indication_only": {"type": "boolean"},
                   "label": {"type": "string", "enum": ["bicuspid", "uncertain", "not_bicuspid", "prosthesis", "unknown"]},
                   "evidence": {"type": "string"}}}



_MONTHS = r"janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre|janv|f[ée]vr?|sept|oct|nov|d[ée]c"
_SCRUB = [
    (re.compile(r"\b\d{4}[/.-]\d{1,2}[/.-]\d{1,2}\b"), "[date]"),
    (re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"), "[date]"),
    (re.compile(rf"\b(?:\d{{1,2}}(?:er)?\s+)?(?:{_MONTHS})\.?\s+\d{{2,4}}\b", re.I), "[date]"),
    (re.compile(r"\b\d{1,2}[/-](?:19|20)\d{2}\b"), "[date]"),
    (re.compile(r"\b(?:19|20)\d{2}\b"), "[date]"),
    (re.compile(r"\b\d{6,}\b"), "[num]"),
    (re.compile(r"\b(?:Dre?|Docteure?)\.?\s+[A-ZÉÈ][\w'-]+(?:\s+[A-ZÉÈ][\w'-]+)?"), "[name]"),
    (re.compile(r"\bPar\s+[A-ZÉÈ][\w'-]+(?:\s+[A-ZÉÈ][\w'-]+){0,2}\s*,?\s*R\d"), "[name]"),
]


def scrub(t: str) -> str:
    for p, r in _SCRUB:
        t = p.sub(r, t)
    return t


def _sentences(t: str):
    return [s for s in re.split(r"//|(?<=[.;!?])\s+|\n", t or "") if s.strip()]


_BIC = re.compile(r"\b[bv]i\s?-?cusp\w*", re.I)
_BIC_NEG = re.compile(r"(?:pas\s+d[e']|sans|absence\s+d[e']|aucune?)\s*(?:\w+\s+){0,3}?[bv]icusp|[bv]icusp\w*\s+(?:est\s+)?(?:exclue?|[ée]cart[ée]e|non\s+(?:vue|visualis[ée]e|retrouv[ée]e|d[ée]montr[ée]e))", re.I)
_BIC_UNC = re.compile(r"possib|probab|suspect|sugg[eè]r|[àa]\s+exclure|ne\s+peut\s+[êe]tre\s+exclu|pas\s+exclu|\bvs\.?\b|versus|\?|douteu|pourrait|[àa]\s+confirmer|semble", re.I)
_PROSTH = re.compile(r"proth[eè]|prosth|\bTAVI|\bTAVR|\bRVAo?\b|\bRVAP|trans-?\s?cath|valve[- ]in[- ]valve|\bViV\b|percutan|sapien|corevalve|evolut|inspiris|resilia|trifecta|magna|perceval|navitor|carbo-?m[ée]dic|st-?\s?jude|on-?x\b|homogreffe|autogreffe|\bross\b|m[ée]canique", re.I)
_TRI_AV = re.compile(r"(?:valve\s+)?aortique\s+(?:\w+\s+){0,2}?tricuspide|tricuspidie\s+aortique", re.I)
_NOT_AV = re.compile(r"mitral|tricuspidien|pulmon(?!aire \(proc|aire\)? ?\(?proc)", re.I)


def bicuspid_regex(av: str, concl: str) -> dict:
    """label in bicuspid / uncertain / not_bicuspid / prosthesis / unknown, from the AV findings and conclusion only."""
    av_s, co_s = _sentences(av), _sentences(concl)
    prosth = any(_PROSTH.search(s) and not _NOT_AV.search(s) for s in av_s) or \
        any(_PROSTH.search(s) and re.search(r"aort|TAVI|TAVR|RVA", s, re.I) and not _NOT_AV.search(s) for s in co_s)
    definite = uncertain = denied = False
    for s in av_s + co_s:
        if not _BIC.search(s):
            continue
        if _BIC_NEG.search(s):
            denied = True
        elif _BIC_UNC.search(s):
            uncertain = True
        else:
            definite = True
    tri = any(_TRI_AV.search(s) for s in av_s) or any(_TRI_AV.search(s) for s in co_s)
    tri = tri or any(re.search(r"\btricuspide\b", s, re.I) and not _NOT_AV.search(s) and not re.search(r"valve\s+tricuspide", s, re.I) for s in av_s)
    if prosth:
        lab = "prosthesis"
    elif definite:
        lab = "bicuspid"
    elif uncertain:
        lab = "uncertain"
    elif denied or tri:
        lab = "not_bicuspid"
    else:
        lab = "unknown"
    return {"label": lab, "mention": definite or uncertain}


# Robert's effusion rule as a regex (cheap comparator; the reads.py regex is the one in targets_v1v2)
_EFF = re.compile(r"[ée]pa?n?c?h?ement\s+p[ée]ricard|d[ée]collement\s+p[ée]ricard|h[ée]mop[ée]ricard|(?:h[ée]matome|caillot|collection)\b[^.]*p[ée]ricard|p[ée]ricard[^.]*(?:h[ée]matome|caillot)|[ée]panchement\s+(?:\w+\s+){0,3}organis", re.I)
_EFF_NEG = re.compile(r"^\s*(?:pas\s+d['e]|sans|absence\s+d['e]|aucun)", re.I)
_LARGE = re.compile(r"mod[ée]r[ée]|\bimportant|volumineux|abondant|s[ée]v[eè]re|\blarge\b|massif|tamponn?ade|pr[ée]-?tamponn?ade|collapsus|compression\s+(?:partielle\s+)?d", re.I)
_NEG_HD = re.compile(r"(?:pas\s+de|sans|aucun\w*|absence\s+de)\s+(?:\w+\s+){0,2}?(?:signes?\s+de\s+)?(?:compression|tamponn?ade|collapsus|compromis|r[ée]percussion)|non[- ]compressi", re.I)
_MM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm)\b", re.I)


def effusion_regex(t: str):
    if not (t or "").strip():
        return None
    ss = _sentences(t)
    present = False
    for s in ss:
        if not _EFF.search(s) or _EFF_NEG.search(s):
            continue
        if re.search(r"pleur|graisse", s, re.I) and not re.search(r"p[ée]ricard", s, re.I):
            continue
        present = True
        body = _NEG_HD.sub(" ", s)
        if re.search(r"en\s+moyenne|moyenn[ée]", body, re.I):
            body = re.sub(r"en\s+moyenne|moyenn[ée]", " ", body, flags=re.I)
        if _LARGE.search(body) and not re.search(r"pleur", body, re.I):
            return 1
        for v, u in _MM.findall(s):
            mm = float(v.replace(",", ".")) * (10 if u.lower() == "cm" else 1)
            if mm > 10 and not re.search(r"graisse|VCI|veine cave", s, re.I):
                return 1
    return 0
