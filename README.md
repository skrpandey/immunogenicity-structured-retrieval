# Structured retrieval for answering immunogenicity questions with large language models

Data and analysis scripts for the manuscript "Evaluating Structured Retrieval for Answering Immunogenicity Questions with Large Language Models".

| Folder | Contents |
|---|---|
| `data/` | Questions with reference answers, paraphrased questions, the 31 drugs (class, target, aliases), pinned DailyMed labels, graph schema, the rule for ADA outcome measures (`ada_outcomes.yaml`), the label percentages accepted as ADA incidence (`label_ada_reference.yaml`), the reference answers used before the correction (`questions_original_key.jsonl`), the records in the collection, source record manifest (URL, retrieval date, SHA-256, licence) |
| `audit/` | Audit of the reference answers: every label percentage with its sentence and category, every trial outcome decision, and the answers on which rule-based scoring and LLM grading disagreed. The `author_check` columns record a manual check (2026-12-17) of every percentage and of the 51 trial decisions changed by the correction |
| `prompts/` | Answering, query-generation, extraction and paraphrase prompts; grading and extraction-audit rubrics |
| `results/` | Every stored answer with its rule-based score and LLM grade, for test, tuning, paraphrased and repeat runs; graph facts without extracted findings; `analysis/` reference check and NAb question analysis |
| `extraction/` | Every proposed finding with its acceptance or rejection reason, and the field-level audit |
| `scripts/` | `score.py` (scoring rules), `reproduce.py` (tables and additional analyses), `make_figures.py` (Figures 1-3), `check_reference.py` (second implementation of the reference answers; needs the source records) |

```
pip install -r requirements.txt
python scripts/reproduce.py
python scripts/make_figures.py
python scripts/check_reference.py RECORDS_DIR            # add --original for the rules used before the correction
```

**Correction, December 2026.** The first version of the reference answers (runs `r2-*`) accepted some neutralizing antibody
percentages as ADA incidences and counted some trials whose outcomes concerned vaccines, biomarkers or an infection. The
reference answers and the structured summaries were corrected, and all methods were rerun (runs `r3-*`). The manuscript
reports the `r3-*` runs; the `r2-*` runs are kept with their original scores.

Run names: `*-llama8b-*` Llama 3.1 8B, `*-gptoss120b-*` gpt-oss-120b; `para` paraphrased questions, `rep` and `seed` repeat
runs, `dev` tuning questions. Method names: `vector` similarity search,
`hybrid`, `hybrid_long` triple context, `filtered` filtered passage search, `cards`, `cards_filtered`, `graph` graph
facts, `cypher` LLM-generated queries, `graphrag` queries with graph facts,
`graph_nofindings` graph facts without the LLM-extracted findings.

Source documents (DailyMed, ClinicalTrials.gov, Europe PMC) are not redistributed;
`data/source_manifest.jsonl` identifies each record. The retrieval and graph-building code is in a separate repository,
https://github.com/skrpandey/immunogenicity-structured-retrieval-code, which will be made public on acceptance of the manuscript.

Code: MIT licence.
