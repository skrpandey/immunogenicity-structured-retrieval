"""Recompute the scores, paired differences and robustness summaries reported in the paper."""
import json
import random
import statistics
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import yaml

from score import score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODES = ["vector", "hybrid", "hybrid_long", "filtered", "cards", "cards_filtered", "graph", "cypher", "graphrag"]
CATEGORIES = {"single_label": ["lookup_target", "lookup_label_ada"],
              "cross_study": ["count_trials", "class_trials", "class_conditions", "class_sponsors_p3",
                              "class_cross_source"],
              "nab_reporting": ["class_label_nab"]}
MODELS = {"Llama 3.1 8B": "r2-llama8b", "gpt-oss-120b": "r2-gptoss120b"}
REPEATS = {"Llama 3.1 8B": ["r2-llama8b-test", "r2-llama8b-seed8-test", "r2-llama8b-seed9-test"],
           "gpt-oss-120b": ["r2-gptoss120b-test", "r2-gptoss120b-rep2-test", "r2-gptoss120b-rep3-test"]}
PAIRS = [("graph", "filtered"), ("graph", "cards"), ("graph", "cards_filtered"), ("graphrag", "graph")]

ref = yaml.safe_load((ROOT / "data" / "drugs.yaml").read_text())
DRUG_CLASS = {d["id"]: d["class"] for d in ref["drugs"]}


def r2(x, q="0.01"):
    return str(Decimal(repr(round(x, 9))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def drug_class(qid):
    key = qid.split(":", 1)[1]
    return key if key in ref["classes"] else DRUG_CLASS[key]


def paired_bootstrap(a, b, n=5000, seed=7):
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return statistics.fmean(diffs), means[int(0.025 * n)], means[int(0.975 * n)]


def cluster_bootstrap(diffs_by_cluster, n=5000, seed=7):
    rng = random.Random(seed)
    clusters = [d for d in diffs_by_cluster.values() if d]
    means = sorted(statistics.fmean([x for c in rng.choices(clusters, k=len(clusters)) for x in c])
                   for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def load(run):
    by = defaultdict(dict)
    for line in (RES / run / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        by[r["id"]][r["mode"]] = r
    return {q: d for q, d in by.items() if all(m in d for m in MODES)}


def judged(run):
    j = {}
    for line in (RES / run / "judgments.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x.get("judge_score") is not None:
            j[(x["id"], x["mode"])] = x["judge_score"]
    ids = [q for q in sorted({q for q, _ in j}) if all((q, m) in j for m in MODES)]
    return {q: {m: j[(q, m)] for m in MODES} for q in ids}


def mean(by, m, ids=None, key="score"):
    ids = list(by) if ids is None else ids
    return statistics.fmean(by[q][m][key] if key else by[q][m] for q in ids)


def diff(by, a, b, ids, key="score"):
    get = (lambda q, m: by[q][m][key]) if key else (lambda q, m: by[q][m])
    d, lo, hi = paired_bootstrap([get(q, a) for q in ids], [get(q, b) for q in ids])
    return f"{r2(d):>6} [{r2(lo)}, {r2(hi)}]"


def table(title, header, rows):
    print(f"\n{title}\n" + " | ".join(header))
    for row in rows:
        print(" | ".join(str(c) for c in row))


def check_scores():
    bad = n = 0
    for run in ["r2-llama8b-test", "r2-gptoss120b-test"]:
        gold = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "questions.jsonl").read_text().splitlines()}
        for line in (RES / run / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            n += 1
            bad += abs(score(gold[r["id"]], r["answer"])["score"] - r["score"]) > 1e-9
    print(f"Re-scored {n} stored answers: {bad} differ from the stored scores")


def main():
    check_scores()
    test = {name: load(f"{p}-test") for name, p in MODELS.items()}
    graded = {name: judged(f"{p}-test") for name, p in MODELS.items()}

    table("Table III. Mean answer score, 110 test questions", ["method"] + [f"{n}, {k}" for n in MODELS for k in
          ("rule-based", "LLM-graded")],
          [[m] + [v for n in MODELS for v in (r2(mean(test[n], m)), r2(mean(graded[n], m, key=None)))]
           for m in MODES])

    rows = []
    for a, b in PAIRS:
        rows.append([f"{a} - {b}"] + [diff(test[n], a, b, list(test[n])) for n in MODELS])
        if (a, b) == ("graph", "filtered"):
            rows.append(["graph - filtered, without counting questions"] +
                        [diff(test[n], a, b, [q for q in test[n] if test[n][q][a]["category"] != "count_trials"])
                         for n in MODELS])
            cls = []
            for n in MODELS:
                groups = defaultdict(list)
                for q in test[n]:
                    groups[drug_class(q)].append(test[n][q][a]["score"] - test[n][q][b]["score"])
                lo, hi = cluster_bootstrap(groups)
                cls.append(f"[{r2(lo)}, {r2(hi)}]")
            rows.append(["graph - filtered, class-level interval"] + cls)
    for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]:
        rows.append([f"{a} - {b}, LLM-graded"] + [diff(graded[n], a, b, list(graded[n]), key=None) for n in MODELS])
    table("Table IV. Paired differences [95% bootstrap interval]", ["comparison"] + list(MODELS), rows)

    for n in MODELS:
        by = test[n]
        cat = lambda q: by[q]["graph"]["category"]
        table(f"Category means (Fig. 2A), {n}", ["category", "n", "filtered", "cards_filtered", "graph"],
              [[c, len(ids), *(r2(mean(by, m, ids)) for m in ("filtered", "cards_filtered", "graph"))]
               for c, types in CATEGORIES.items() for ids in [[q for q in by if cat(q) in types]]])
        types = sorted({cat(q) for q in by})
        table(f"Supplementary Table S2, {n}", ["type", "n"] + MODES,
              [[t, len(ids)] + [r2(mean(by, m, ids)) for m in MODES]
               for t in types for ids in [[q for q in by if cat(q) == t]]])

    para = {n: load(f"{p}-para-test") for n, p in MODELS.items()}
    table("Supplementary Table S3. Original and paraphrased questions", ["method"] +
          [f"{n}, {k}" for n in MODELS for k in ("original", "paraphrased")],
          [[m] + [r2(mean(d[n], m)) for n in MODELS for d in (test, para)] for m in MODES])

    for n, runs in REPEATS.items():
        data = [load(r) for r in runs]
        ids = list(data[0])
        rows = []
        for m in MODES:
            means = [mean(d, m, ids) for d in data]
            same = sum(len({d[q][m]["answer"] for d in data}) == 1 for q in ids)
            changed = sum(len({d[q][m]["score"] for d in data}) > 1 for q in ids)
            rows.append([m, *(r2(x, "0.001") for x in means), r2(max(means) - min(means), "0.001"), same, changed])
        table(f"Supplementary Table S4, {n}", ["method", "run 1", "run 2", "run 3", "range", "same wording",
                                               "score changed"], rows)
        table(f"Repeat runs, paired differences, {n}", ["comparison", "run 1", "run 2", "run 3"],
              [[f"{a} - {b}"] + [diff(d, a, b, ids) for d in data]
               for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]])


if __name__ == "__main__":
    main()
