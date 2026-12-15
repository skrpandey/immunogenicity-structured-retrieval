"""Recompute the reference answers from the source records with a second implementation of the stated rules.

Usage: python scripts/check_reference.py RECORDS_DIR [--original]
RECORDS_DIR holds dailymed/<set id>.xml, clinicaltrials/<NCT>.json and europepmc/<PMC>.json
(see data/source_manifest.jsonl). Writes results/analysis/reference_check.json.

Corrected key: trial outcomes follow data/ada_outcomes.yaml; for label percentages, which were read and not computed, the
script only checks that each accepted value stands in the Immunogenicity section. With --original it applies the rules used
before the correction to data/questions_original_key.jsonl (reference_check_original_key.json). Those rules shared the errors
of the original key, so this check had not revealed them.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(sys.argv[1])
ORIGINAL = "--original" in sys.argv
NS = "{urn:hl7-org:v3}"

ref = yaml.safe_load((ROOT / "data" / "drugs.yaml").read_text())
coll = json.loads((ROOT / "data" / "collection.json").read_text())
drugs = {d["id"]: d for d in ref["drugs"]}
RULES = yaml.safe_load((ROOT / "data" / "ada_outcomes.yaml").read_text())
names = {i: [i, d["brand"], *d.get("aliases", [])] for i, d in drugs.items()}
ADA_TERMS = re.compile(
    r"anti-?drug antibod|antidrug antibod|\bADAs?\b|immunogenicity|neutrali[sz]ing antibod|\bNAbs?\b"
    r"|anti-?therapeutic antibod|\bHACA\b|\bHAHA\b|\bHAMA\b|human anti-(?:chimeric|human|mouse) antibod", re.I)


def word_rx(terms):
    return re.compile("|".join(r"(?<![\w])" + re.escape(t) + r"(?![\w])" for t in terms), re.I)


NAME_RX = {i: word_rx(n) for i, n in names.items()}


def anti_drug(text, linked):
    return any(re.search(rf"anti-{re.escape(n)}\s+antibod|antibod\w*\s+(?:to|against)\s+{re.escape(n)}", text, re.I)
               for d in linked for n in names[d])


def has(patterns, text):
    return any(re.search(p, text, re.I) for p in patterns)


def ada_outcome(nct, measure, description, linked):
    text = f"{measure} {description}"
    if ORIGINAL:
        return bool(ADA_TERMS.search(text)) or anti_drug(text, linked)
    if any(nct in ids for ids in RULES["not_ada"].values()):
        return False
    if nct in RULES["also_ada"] and measure.strip().lower() == RULES["also_ada"][nct].strip().lower():
        return True
    return has(RULES["explicit"], text) or anti_drug(text, linked) or \
        (has(RULES["generic"], text) and not has([RULES["vaccine_context"]], text))


def trial(nct):
    st = json.loads((RAW / "clinicaltrials" / f"{nct}.json").read_text())
    p = st["protocolSection"]
    ivs = [x for iv in p.get("armsInterventionsModule", {}).get("interventions") or []
           for x in [iv.get("name", ""), *(iv.get("otherNames") or [])]]
    linked = [d for d in drugs if any(NAME_RX[d].search(x) for x in ivs)]
    om = p.get("outcomesModule", {})
    outcomes = [(o.get("measure", ""), o.get("description") or "")
                for k in ("primaryOutcomes", "secondaryOutcomes", "otherOutcomes") for o in om.get(k) or []]
    mesh = [m["term"] for m in st.get("derivedSection", {}).get("conditionBrowseModule", {}).get("meshes") or []]
    mesh = [f"{t.split(',')[1].strip()} {t.split(',')[0].strip()}" if t.count(",") == 1 else t for t in mesh]
    return {"drugs": linked, "ada": any(ada_outcome(nct, m, x, linked) for m, x in outcomes),
            "conds": set(mesh or p.get("conditionsModule", {}).get("conditions") or []),
            "p3": "PHASE3" in (p.get("designModule", {}).get("phases") or []),
            "sponsor": p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "")}


def section_text(sec):
    out = []
    for el in sec.iter():
        if el.tag == NS + "tr":
            out.append(" | ".join(" ".join("".join(c.itertext()).split()) for c in el if c.tag in (NS + "td", NS + "th")))
        elif el.tag in (NS + "paragraph", NS + "item", NS + "caption") and el.find(f".//{NS}tr") is None:
            out.append(" ".join("".join(el.itertext()).split()))
    return "\n".join(out)


def label(set_id):
    root = ET.parse(RAW / "dailymed" / f"{set_id}.xml").getroot()
    imm, moa = [], []
    for sec in root.iter(NS + "section"):
        t = sec.find(NS + "title")
        title = "" if t is None else " ".join("".join(t.itertext()).split())
        if re.search(r"immunogenicity", title, re.I):
            imm.append(section_text(sec))
        if re.search(r"mechanism of action|description", title, re.I):
            moa.append(section_text(sec))
    return "\n".join(imm), "\n".join(moa)


def sentences(text):
    return [s for s in re.split(r"(?<=[.;])\s+|\n", text) if s.strip()]


trials = {n: trial(n) for n in sorted({n for v in coll["trials"].values() for n in v})}
papers = {d: set() for d in drugs}
for pm in sorted({p for v in coll["papers"].values() for p in v}):
    r = json.loads((RAW / "europepmc" / f"{pm}.json").read_text())
    for d in drugs:
        if NAME_RX[d].search(f"{r.get('title', '')} {r.get('abstractText', '')}"):
            papers[d].add(pm)
labels = {d: label(s) for d, s in coll["labels"].items()}

mine = {}
for d in coll["drugs"]:
    imm, moa = labels[d]
    mine[f"target:{d}"] = all(re.search(ref["targets"][t]["check"], moa, re.I) for t in drugs[d]["targets"])
    pcts = set()
    for s in sentences(imm):
        if " | " in s:
            if not re.search(r"neutrali", s, re.I):
                pcts |= set(re.findall(r"(\d+(?:\.\d+)?)\s?%", s))
        elif re.search(r"antibod|\bADA", s, re.I):
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s?%", s):
                after = s[m.end():m.end() + 60]
                if not re.match(r"[^\d]*?neutrali", after, re.I):
                    pcts.add(m.group(1))
    mine[f"label_ada:{d}"] = pcts
    mine[f"count:{d}"] = sum(1 for t in trials.values() if d in t["drugs"] and t["ada"])
for c in ref["classes"]:
    ms = [d for d in coll["drugs"] if drugs[d]["class"] == c]
    ct = [t for t in trials.values() if set(t["drugs"]) & set(ms)]
    ada = {m for m in ms if any(m in t["drugs"] and t["ada"] for t in trials.values())}
    mine[f"class_trials:{c}"] = ada
    mine[f"class_conditions:{c}"] = {x for t in ct for x in t["conds"]}
    mine[f"class_sponsors_p3:{c}"] = {t["sponsor"] for t in ct if t["p3"] and t["sponsor"]}
    mine[f"class_cross:{c}"] = {m for m in ada if papers[m]}
    mine[f"class_label_nab:{c}"] = {m for m in ms if any(re.search(r"neutrali[sz]", s, re.I) and re.search(r"\d", s)
                                                         for s in sentences(labels[m][0]))}

rows = []
for line in (ROOT / "data" / ("questions_original_key.jsonl" if ORIGINAL else "questions.jsonl")).read_text().splitlines():
    q = json.loads(line)
    g, v = q["gold"], mine[q["id"]]
    if q["category"] == "lookup_target":
        ok = v
    elif q["category"] == "count_trials":
        ok = v == g
    elif q["category"] == "lookup_label_ada" and not ORIGINAL:
        imm = labels[q["id"].split(":", 1)[1]][0]
        v = {x for x in g if re.search(rf"(?<![\d.]){re.escape(x)}(?![\d]|\.\d)", imm)}
        ok = v == set(g)
    else:
        ok = v == set(g)
    row = {"id": q["id"], "split": q["split"], "category": q["category"], "match": bool(ok)}
    if not ok and isinstance(v, set):
        row["only_reference"], row["only_check"] = sorted(set(g) - v), sorted(v - set(g))
    rows.append(row)
out = ROOT / "results" / "analysis" / ("reference_check_original_key.json" if ORIGINAL else "reference_check.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=1))
for split in ("test", "dev"):
    r = [x for x in rows if x["split"] == split]
    print(f"{split}: {sum(x['match'] for x in r)} of {len(r)} reference answers reproduced;",
          "differ:", [x["id"] for x in r if not x["match"]])
