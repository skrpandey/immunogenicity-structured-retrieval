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
MODELS = {"Llama 3.1 8B": "r3-llama8b", "gpt-oss-120b": "r3-gptoss120b"}      # corrected answer key and rebuilt summaries
EARLIER = {"Llama 3.1 8B": "r2-llama8b", "gpt-oss-120b": "r2-gptoss120b"}     # before the correction (kept for comparison)
PRECOMPUTED = {"count_trials", "class_conditions", "class_sponsors_p3"}      # question types whose answer is a stored count or list
REPEATS = {"Llama 3.1 8B": ["r3-llama8b-test", "r3-llama8b-seed8-test", "r3-llama8b-seed9-test"],
           "gpt-oss-120b": ["r3-gptoss120b-test", "r3-gptoss120b-rep2-test", "r3-gptoss120b-rep3-test"]}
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
    for run in [f"{p}-test" for p in MODELS.values()]:
        gold = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data" / "questions.jsonl").read_text().splitlines()}
        for line in (RES / run / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            n += 1
            bad += abs(score(gold[r["id"]], r["answer"])["score"] - r["score"]) > 1e-9
    print(f"Re-scored {n} stored answers: {bad} differ from the stored scores")


def leave_one_class_out(test):
    rows = []
    for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]:
        row = [f"{a} - {b}"]
        for n in MODELS:
            by = test[n]
            classes = sorted({drug_class(q) for q in by})
            vals = [statistics.fmean(by[q][a]["score"] - by[q][b]["score"] for q in by if drug_class(q) != c)
                    for c in classes]
            row.append(f"{r2(min(vals))} to {r2(max(vals))}")
        rows.append(row)
    table("Leave-one-class-out paired differences (range over the eight omitted classes)",
          ["comparison"] + list(MODELS), rows)


def grader_disagreements(test):
    rows = []
    for n, prefix in MODELS.items():
        by = test[n]
        pairs = []
        for line in (RES / f"{prefix}-test" / "judgments.jsonl").read_text().splitlines():
            x = json.loads(line)
            if x.get("judge_score") is not None:
                r = by[x["id"]][x["mode"]]
                pairs.append((r["score"], x["judge_score"], r["category"]))
        rule_only = [c for r, j, c in pairs if r == 1.0 and j != 1.0]
        llm_only = [c for r, j, c in pairs if j == 1.0 and r != 1.0]
        single = sum(c in CATEGORIES["single_label"] for c in rule_only)
        rows.append([n, len(pairs), len(rule_only) + len(llm_only), len(rule_only), single, len(llm_only),
                     r2(statistics.fmean(j - r for r, j, _ in pairs), "0.001")])
    table("Disagreements between rule-based scoring and LLM grading on the maximum score",
          ["answering LLM", "graded answers", "disagreements", "rule-based maximum only", "of which single-label",
           "LLM-graded maximum only", "mean LLM-graded minus rule-based"], rows)


def without_findings():
    by = defaultdict(dict)
    for line in (RES / "r3-llama8b-nofindings-test" / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        by[r["id"]][r["mode"]] = r
    ids = sorted(by)
    rows = []
    for c, sub in [("all", ids)] + [(c, [q for q in ids if by[q]["graph"]["category"] in t])
                                    for c, t in CATEGORIES.items()]:
        d, lo, hi = paired_bootstrap([by[q]["graph_nofindings"]["score"] for q in sub],
                                     [by[q]["graph"]["score"] for q in sub])
        rows.append([c, len(sub), r2(mean(by, "graph", sub), "0.001"), r2(mean(by, "graph_nofindings", sub), "0.001"),
                     f"{r2(d, '0.001')} [{r2(lo)}, {r2(hi)}]"])
    primary = load("r3-llama8b-test")
    d, lo, hi = paired_bootstrap([by[q]["graph_nofindings"]["score"] for q in ids],
                                 [primary[q]["filtered"]["score"] for q in ids])
    rows.append(["graph without findings - filtered (primary run)", len(ids), "", "", f"{r2(d)} [{r2(lo)}, {r2(hi)}]"])
    with_findings = json.loads((RES / "analysis" / "findings_in_graph_context.json").read_text())
    same = sum(by[q]["graph"]["score"] == primary[q]["graph"]["score"] for q in ids)
    print(f"\nQuestions with findings in the graph-facts context: {len(with_findings)}; "
          f"graph facts scored as in the primary run: {same} of {len(ids)}")
    table("Graph facts with and without LLM-extracted findings, Llama 3.1 8B, same run",
          ["questions", "n", "graph", "graph without findings", "without - with [95% CI]"], rows)


def nab_questions(test):
    rows = []
    for r in json.loads((RES / "analysis" / "nab_questions.json").read_text()):
        ref_set = set(r["reference"])
        ctx = [len(ref_set & set(r[f"nab_in_context_{m}"])) for m in ("filtered", "cards_filtered", "graph")]
        scores = [r2(test[n][r["id"]][m]["score"]) for m in ("filtered", "cards_filtered", "graph") for n in MODELS]
        rows.append([r["id"].split(":", 1)[1], len(ref_set), len(ref_set & set(r["nab_figure_extracted"])), *ctx,
                     r["graph_summary_chars"], *scores])
    table("NAb questions: reference labels, extracted NAb figures, NAb statements in the context, scores",
          ["class", "reference labels", "NAb figure extracted", "in context: filtered", "filtered cards", "graph",
           "graph summary characters"] + [f"{m}, {n}" for m in ("filtered", "cards_filtered", "graph") for n in MODELS],
          rows)


def unaided(by):
    """Questions whose answer is not a stored count or list."""
    return [q for q in by if by[q]["graph"]["category"] not in PRECOMPUTED]


def questions(name="questions.jsonl"):
    return {q["id"]: q for q in map(json.loads, (ROOT / "data" / name).read_text().splitlines())}


def class_member_baseline():
    """Score of naming every member of the class, without retrieving anything."""
    gold, rows = questions(), []
    members = defaultdict(list)
    for d in ref["drugs"]:
        members[d["class"]].append(d["id"])
    for cat in ("class_trials", "class_cross_source", "class_label_nab"):
        qs = [q for q in gold.values() if q["category"] == cat and q["split"] == "test"]
        s = [score(q, "; ".join(members[q["id"].split(":", 1)[1]]))["score"] for q in qs]
        rows.append([cat, len(qs), r2(statistics.fmean(s)), sum(x == 1 for x in s)])
    table("Naming every member of the class, no retrieval", ["question type", "n", "mean score", "questions scored 1.00"], rows)


def condition_cards(test):
    """Did the class's condition summary reach the filtered fact-card context?"""
    rows = []
    for q in sorted(q for q in test["Llama 3.1 8B"] if test["Llama 3.1 8B"][q]["graph"]["category"] == "class_conditions"):
        c = q.split(":", 1)[1]
        present = [f"card:class:{c}:conditions" in test[n][q]["cards_filtered"]["sources"] for n in MODELS]
        rows.append([c, len(questions()[q]["gold"]), *present, *(r2(test[n][q]["cards_filtered"]["score"]) for n in MODELS),
                     *(r2(test[n][q]["graph"]["score"]) for n in MODELS)])
    table("Condition questions, filtered fact cards: was the class's condition summary in the context?",
          ["class", "reference conditions"] + [f"present, {n}" for n in MODELS] + [f"filtered cards, {n}" for n in MODELS] +
          [f"graph, {n}" for n in MODELS], rows)


def retrieval_recall(test):
    """Share of the reference trials of each counting question with a passage in the context (first Llama run)."""
    gold, by, rows = questions(), test["Llama 3.1 8B"], []
    ids = [q for q in by if by[q]["graph"]["category"] == "count_trials"]
    for m in ("vector", "hybrid", "hybrid_long", "filtered"):
        rec = [len(set(gold[q]["evidence"]) & set(by[q][m]["sources"])) / gold[q]["gold"] for q in ids]
        rows.append([m, len(ids), r2(statistics.fmean(rec)), r2(statistics.median(rec)), sum(x == 1 for x in rec)])
    table("Counting questions: share of the reference trials with a passage in the context",
          ["method", "questions", "mean recall", "median", "complete"], rows)


def by_type_equal_weight(test):
    rows = []
    for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]:
        row = [f"{a} - {b}"]
        for n in MODELS:
            t = defaultdict(list)
            for q, d in test[n].items():
                t[d["graph"]["category"]].append(d[a]["score"] - d[b]["score"])
            v = [statistics.fmean(x) for x in t.values()]
            row.append(f"{r2(statistics.fmean(v))} (range over types {r2(min(v))} to {r2(max(v))})")
        rows.append(row)
    table("Mean difference with each question type weighted equally", ["comparison"] + list(MODELS), rows)


def key_correction():
    """Stored answers of the earlier runs under the original and the corrected key (no model was rerun for this)."""
    new, rows = questions(), []
    for n, p in EARLIER.items():
        by = load(f"{p}-test")
        for m in MODES:
            s = [score(new[q], by[q][m]["answer"])["score"] for q in by]
            rows.append([n, m, r2(mean(by, m)), r2(statistics.fmean(s)), sum(x != by[q][m]["score"] for q, x in zip(by, s))])
    table("Earlier runs (before the correction): original key, corrected key, answers scored differently",
          ["model", "method", "original key", "corrected key", "answers changed"], rows)
    a = json.loads((ROOT / "audit" / "summary.json").read_text())
    print("\nAnswer-key audit:", json.dumps(a["labels"]), json.dumps(a["trials"]), json.dumps(a["attribution_evaluation_links"]))


def main():
    check_scores()
    test = {name: load(f"{p}-test") for name, p in MODELS.items()}
    graded = {name: judged(f"{p}-test") for name, p in MODELS.items()}

    table("Table 3. Mean answer score, 110 test questions", ["method"] + [f"{n}, {k}" for n in MODELS for k in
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
            rows.append(["graph - filtered, without counts, conditions and sponsors"] +
                        [diff(test[n], a, b, unaided(test[n])) for n in MODELS])
            cls = []
            for n in MODELS:
                groups = defaultdict(list)
                for q in test[n]:
                    groups[drug_class(q)].append(test[n][q][a]["score"] - test[n][q][b]["score"])
                lo, hi = cluster_bootstrap(groups)
                cls.append(f"[{r2(lo)}, {r2(hi)}]")
            rows.append(["graph - filtered, class-level interval"] + cls)
    rows.append(["graph - cards_filtered, without condition questions"] +
                [diff(test[n], "graph", "cards_filtered", [q for q in test[n] if test[n][q]["graph"]["category"] != "class_conditions"])
                 for n in MODELS])
    cls = []
    for n in MODELS:
        groups = defaultdict(list)
        for q in test[n]:
            groups[drug_class(q)].append(test[n][q]["graph"]["score"] - test[n][q]["cards_filtered"]["score"])
        cls.append("[{}, {}]".format(*(r2(x) for x in cluster_bootstrap(groups))))
    rows.append(["graph - cards_filtered, class-level interval"] + cls)
    for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]:
        rows.append([f"{a} - {b}, LLM-graded"] + [diff(graded[n], a, b, list(graded[n]), key=None) for n in MODELS])
    for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]:
        para = {n: load(f"{p}-para-test") for n, p in MODELS.items()}
        rows.append([f"{a} - {b}, reworded questions"] + [diff(para[n], a, b, list(para[n])) for n in MODELS])
    table("Table 4. Paired differences [95% bootstrap interval]", ["comparison"] + list(MODELS), rows)

    for n in MODELS:
        by = test[n]
        cat = lambda q: by[q]["graph"]["category"]
        table(f"Category means (Fig. 2A), {n}", ["category", "n", "filtered", "cards_filtered", "graph"],
              [[c, len(ids), *(r2(mean(by, m, ids)) for m in ("filtered", "cards_filtered", "graph"))]
               for c, types in CATEGORIES.items() for ids in [[q for q in by if cat(q) in types]]])
        types = sorted({cat(q) for q in by})
        table(f"Supplementary Table S1, {n}", ["type", "n"] + MODES,
              [[t, len(ids)] + [r2(mean(by, m, ids)) for m in MODES]
               for t in types for ids in [[q for q in by if cat(q) == t]]])

    para = {n: load(f"{p}-para-test") for n, p in MODELS.items()}
    table("Original and reworded questions, mean scores", ["method"] +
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
        table(f"Repeat runs, mean scores, {n}", ["method", "run 1", "run 2", "run 3", "range", "same wording",
                                               "score changed"], rows)
        table(f"Repeat runs, paired differences, {n}", ["comparison", "run 1", "run 2", "run 3"],
              [[f"{a} - {b}"] + [diff(d, a, b, ids) for d in data]
               for a, b in [("graph", "filtered"), ("graph", "cards_filtered")]])

    leave_one_class_out(test)
    grader_disagreements(test)
    without_findings()
    nab_questions(test)
    class_member_baseline()
    condition_cards(test)
    retrieval_recall(test)
    by_type_equal_weight(test)
    key_correction()


if __name__ == "__main__":
    main()
