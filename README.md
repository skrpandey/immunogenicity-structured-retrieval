# Structured retrieval for LLM question answering in immunogenicity assessment

Data and analysis scripts for the manuscript "Evaluating Structured Retrieval for LLM-Based Question Answering
in Immunogenicity Assessment".

| Folder | Contents |
|---|---|
| `data/` | Questions with reference answers, paraphrased questions, the 31 drugs (class, target, aliases), pinned DailyMed labels, graph schema and ADA outcome terms, source record manifest (URL, retrieval date, SHA-256, licence) |
| `prompts/` | Answering, query-generation, extraction and paraphrase prompts; grading and extraction-audit rubrics |
| `results/` | Every stored answer with its rule-based score and LLM grade, for test, tuning, paraphrased and repeat runs |
| `extraction/` | Every proposed finding with its acceptance or rejection reason, and the field-level audit |
| `scripts/` | `score.py` (scoring rules), `reproduce.py` (tables), `make_figures.py` (Figures 1-4) |

```
pip install -r requirements.txt
python scripts/reproduce.py
python scripts/make_figures.py
```

Run names: `r2-llama8b-*` Llama 3.1 8B, `r2-gptoss120b-*` gpt-oss-120b. Method names: `vector` similarity search,
`hybrid`, `hybrid_long` triple context, `filtered` filtered passage search, `cards`, `cards_filtered`, `graph` graph
facts, `cypher` LLM-generated queries, `graphrag` queries with graph facts.

Source documents (DailyMed, ClinicalTrials.gov, Europe PMC; retrieved 6 December 2026) are not redistributed;
`data/source_manifest.jsonl` identifies each record. The retrieval and graph-building code is available from the
author on request.

Code: MIT licence.
