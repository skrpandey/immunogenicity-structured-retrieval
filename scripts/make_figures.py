"""Draw Figures 1-4 of the paper from the stored results."""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results"
OUT = ROOT / "figures"
GRID = "#e7e7e7"
RUNS = {"Llama 3.1 8B (local)": "r2-llama8b-test", "gpt-oss-120b": "r2-gptoss120b-test"}


def _save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("tiff", {"dpi": 1200, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(OUT / f"{name}.{ext}", facecolor="white", **kw)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")

PASS, CARD, GRAPHC = "#8a99ab", "#2e8b74", "#2f6db0"
NAVY, EDGE, FILL = "#1b2a3a", "#8a9bb0", "#f2f5f8"
SUP, PART, NOTS = "#2f6db0", "#e0a526", "#d55e00"
METHODS3 = [("filtered", "Filtered passage search", PASS, "o"), ("cards_filtered", "Filtered fact cards", CARD, "s"),
            ("graph", "Graph facts", GRAPHC, "D")]
TYPES = [("lookup_target", "Molecular target"), ("lookup_label_ada", "ADA percentage"),
         ("count_trials", "ADA trial count"), ("class_trials", "Drugs with an ADA trial"),
         ("class_conditions", "Conditions"), ("class_sponsors_p3", "Phase 3 sponsors"),
         ("class_cross_source", "Publications and ADA trials"), ("class_label_nab", "Labels reporting NAb")]
CATS = [("single_label", "Single-label"), ("cross_study", "Cross-study"), ("extracted", "NAb reporting")]


def _style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.edgecolor": EDGE, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                         "ytick.color": NAVY, "text.color": NAVY})


def fig1_design() -> None:
    """Figure 1: study design."""
    from matplotlib.patches import FancyBboxPatch
    n_test = json.loads((EVAL / "r2-llama8b-test" / "summary.json").read_text())["questions"]
    n_dev = json.loads((EVAL / "r2-llama8b-dev" / "summary.json").read_text())["questions"]
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    ax.set_xlim(0, 100); ax.set_ylim(-4, 62); ax.axis("off")

    def box(x, y, w, h, title, body, edge=EDGE, fill=FILL):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fill, ec=edge,
                                    lw=1.1))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=8.3, fontweight="bold")
        ax.text(x + w / 2, y + (h - 4.2) / 2, body, ha="center", va="center", fontsize=7.2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": "#64748b", "lw": 1.1, "shrinkA": 0, "shrinkB": 0})

    box(2, 50, 66, 10, "Public source corpus: 31 biologics",
        "31 US labels  •  972 trial records  •  67 abstracts  •  10,320 passages")
    box(74, 50, 24, 10, "Reference answers", "computed by code from\nthe source records")
    box(2, 30, 20.5, 14, "Passage retrieval", "four methods\noriginal source\npassages")
    box(24.75, 30, 20.5, 14, "Fact-card retrieval", "two methods\nstructured summaries\nindexed as text",
        edge=CARD, fill="#eaf4f1")
    box(47.5, 30, 20.5, 14, "Graph retrieval", "three methods\nfacts read by code or\nLLM-generated queries",
        edge=GRAPHC, fill="#eaf0f8")
    box(74, 30, 24, 14, "Questions split by class", f"{n_dev} tuning questions\n(2 classes)\n"
        f"{n_test} test questions\n(8 classes)")
    box(2, 13, 66, 11, "LLM answer generation",
        "Llama 3.1 8B (local)  |  gpt-oss-120b (cloud service)\nsame instructions; 8,000-character context*")
    box(2, 0, 96, 9, f"Evaluation on the {n_test} test questions",
        "rule-based scoring  •  secondary LLM-based grading  •  paired bootstrap intervals")
    for x in (12.25, 35, 57.75):
        arrow(x, 50, x, 44.3)
        arrow(x, 30, x, 24.3)
    arrow(68, 55, 73.7, 55)
    arrow(86, 50, 86, 44.3)
    arrow(35, 13, 35, 9.3)
    arrow(86, 30, 86, 9.3)
    ax.text(2, -2.6, "*Hybrid search with triple context: up to 24,000 characters.", fontsize=6.8, va="center")
    _save(fig, "fig1-study-design")


def _panel_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, width=0.6)


def fig2_categories() -> None:
    """Figure 2: mean score by question category (A) and question type (B)."""
    cats = json.loads((EVAL / "r2-categories-test" / "summary.json").read_text())["runs"]
    tables = {name: json.loads((EVAL / run / "summary.json").read_text())["table"] for name, run in RUNS.items()}
    _style()
    fig = plt.figure(figsize=(7.0, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.55], hspace=0.42, wspace=0.12,
                          left=0.27, right=0.985, top=0.9, bottom=0.075)
    for col, (model, run) in enumerate(RUNS.items()):
        ax = fig.add_subplot(gs[0, col])
        t = cats[run]["table"]
        for i, (key, _label, colour, _m) in enumerate(METHODS3):
            xs = [j + (i - 1) * 0.27 for j in range(len(CATS))]
            vals = [t[c][key] for c, _ in CATS]
            ax.bar(xs, vals, width=0.25, color=colour, zorder=2)
            for x, v in zip(xs, vals, strict=True):
                inside = v >= 0.15
                ax.text(x, v - 0.02 if inside else v + 0.02, f"{v:.2f}", ha="center", va="top" if inside else "bottom",
                        rotation=90, fontsize=6.4, color="white" if inside else NAVY)
        ax.set_xticks(range(len(CATS)))
        ax.set_xticklabels([f"{label}\n(n = {t[c]['n']})" for c, label in CATS], fontsize=7.4)
        ax.set_ylim(0, 1.13); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        _panel_axes(ax)
        if col == 0:
            ax.set_ylabel("Mean answer score")
        else:
            ax.set_yticklabels([])
        ax.set_title(model.replace(" (local)", ""), fontsize=8.6, fontweight="bold", pad=6)
        bx = fig.add_subplot(gs[1, col])
        table = tables[model]
        for r, (key, _label) in enumerate(TYPES):
            for i, (m, _l, colour, marker) in enumerate(METHODS3):
                bx.plot(table[key][m], r + (i - 1) * 0.2, ls="", marker=marker, ms=5.6 if marker != "D" else 5.0,
                        mfc=colour, mec="white", mew=0.6, zorder=3, clip_on=False)
        for sep in (1.5, 6.5):
            bx.axhline(sep, color=EDGE, lw=0.7, ls=(0, (4, 3)))
        bx.set_ylim(len(TYPES) - 0.5, -0.5)
        bx.set_yticks(range(len(TYPES)))
        bx.set_yticklabels([f"{label} ({table[key]['n']})" for key, label in TYPES] if col == 0 else [])
        bx.set_xlim(-0.03, 1.03); bx.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        bx.xaxis.grid(True, color=GRID, lw=0.6); bx.set_axisbelow(True)
        bx.set_xlabel("Mean answer score")
        _panel_axes(bx)
    fig.text(0.012, 0.945, "A", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.585, "B", fontsize=11, fontweight="bold")
    from matplotlib.transforms import blended_transform_factory
    left_b = fig.axes[1]
    tr = blended_transform_factory(fig.transFigure, left_b.transData)
    for y, text in ((0.5, "Single-label"), (4.0, "Cross-study"), (7.0, "NAb")):
        fig.text(0.018, y, text, fontsize=7, style="italic", color="#5b6b7d", rotation=90, va="center",
                 ha="center", transform=tr)
    handles = [Line2D([], [], ls="", marker=mk, ms=6, mfc=c, mec="white", label=lab) for _k, lab, c, mk in METHODS3]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.62, 0.995), ncol=3, frameon=False,
               fontsize=7.6, handletextpad=0.3, columnspacing=1.6)
    _save(fig, "fig2-category-scores")


def fig3_worked_example() -> None:
    """Figure 3: the counting question with the median reference count, answered by three methods."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    qid = "count:brentuximab vedotin"
    q = next(json.loads(line) for line in (EVAL / "r2-llama8b-test" / "questions.jsonl").read_text().splitlines()
             if json.loads(line)["id"] == qid)
    evidence = [e.split(":", 1)[1] for e in q["evidence"]]
    rows = {}
    seen = None
    for model, run in RUNS.items():
        for line in (EVAL / run / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["id"] == qid and r["mode"] in ("filtered", "cards_filtered", "graph"):
                num = re.search(r"\d+", re.sub(r"\[\d+\]", "", r["answer"]))
                rows[(model, r["mode"])] = (num.group(0) if num else "—", r["score"] == 1.0)
                if r["mode"] == "filtered":
                    trials = {s.split(":", 1)[1] for s in r["sources"] if s.startswith("trial:")}
                    assert seen is None or trials == seen, "the two models saw different trial records"
                    seen = trials
    lit = [e in seen for e in evidence]
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 3.05))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    import textwrap
    ax.text(1, 41.0, "\n".join(textwrap.wrap(f"“{q['question']}”", 112)), fontsize=7.6, style="italic",
            va="center", linespacing=1.3)
    ax.text(1, 36.4, f"Reference answer: {q['gold']} registered trials (computed from the trial records)",
            fontsize=7.6, fontweight="bold", va="center")
    ax.text(80, 33.0, "Llama 3.1 8B", fontsize=7.6, fontweight="bold", ha="center")
    ax.text(93, 33.0, "gpt-oss-120b", fontsize=7.6, fontweight="bold", ha="center")
    ys = {"filtered": 24, "cards_filtered": 14, "graph": 4}
    for mode, label, colour, _m in METHODS3:
        y = ys[mode]
        ax.add_patch(Rectangle((0.6, y - 1.0), 98.8, 9.2, fc=FILL if mode == "filtered" else "white", ec="none"))
        ax.text(1.5, y + 3.6, label, fontsize=7.8, fontweight="bold", va="center", color=colour if mode != "filtered"
                else "#4a5868")
        if mode == "filtered":
            for i, on in enumerate(lit):
                cx, cy = 24 + (i % 7) * 3.3, y + 5.2 - (i // 7) * 3.6
                ax.add_patch(Rectangle((cx, cy), 2.6, 2.8, fc=PASS if on else "white", ec=PASS, lw=0.8))
            ax.text(48.5, y + 3.6, f"passages from {sum(lit)} of the\n{len(lit)} trial records and the label",
                    fontsize=7.0, va="center", linespacing=1.3)
        else:
            ax.add_patch(FancyBboxPatch((24, y + 0.6), 22.5, 6.0, boxstyle="round,pad=0,rounding_size=0.6",
                                        fc="white", ec=colour, lw=1.1))
            ax.text(35.25, y + 3.6, f"“{q['gold']} trials involve it, {q['gold']} of\nthem with an ADA outcome”",
                    fontsize=6.7, ha="center", va="center", linespacing=1.25)
            ax.text(48.5, y + 3.6, "fact card, then passages" if mode == "cards_filtered"
                    else "read from the graph, then trial\nrecords and passages", fontsize=7.0, va="center",
                    linespacing=1.3)
        for x, model in ((80, "Llama 3.1 8B (local)"), (93, "gpt-oss-120b")):
            val, ok = rows[(model, mode)]
            ax.text(x - 1.2, y + 3.6, val, fontsize=11, fontweight="bold", ha="center", va="center",
                    color=NAVY if ok else NOTS)
            ax.text(x + 3.0, y + 3.6, "✓" if ok else "✗", fontsize=10, ha="center", va="center",
                    color=GRAPHC if ok else NOTS)
    _save(fig, "fig3-worked-example")


def fig4_extraction() -> None:
    """Figure 4: extraction checks (A) and field-level audit (B)."""
    xdir = ROOT / "extraction"
    p = json.loads((xdir / "passes.jsonl").read_text().splitlines()[0])
    audit = json.loads((xdir / "audit_summary.json").read_text())["by_field"]
    br = p["by_reason"]
    dropped = sum(v for k, v in br.items() if k.startswith("kept ("))
    unsupported = sum(v for k, v in br.items() if "not supported by the quote" in k)
    segs = [("Accepted", p["kept"], CARD),
            ("Quote not in source", br["quote not in source"], "#c44e1c"),
            ("No ADA or NAb percentage", br["no ADA or NAb number"], "#e08a5a"),
            ("Drug outside corpus", br["drug not in corpus"], "#eab394"),
            ("Unsupported numbers", unsupported, "#f3d4c2")]
    assert sum(n for _l, n, _c in segs) == p["proposed"]
    _style()
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 2.0], hspace=0.7, left=0.2, right=0.9, top=0.84, bottom=0.08)
    ax = fig.add_subplot(gs[0])
    left = 0
    for label, n, colour in segs:
        ax.barh(0, n, left=left, color=colour, height=0.55, edgecolor="white", lw=0.8)
        if n >= 20:
            ax.text(left + n / 2, 0, str(n), ha="center", va="center", fontsize=7.4,
                    color="white" if colour in (CARD, "#c44e1c") else NAVY, fontweight="bold")
        left += n
    ax.set_xlim(0, p["proposed"]); ax.set_ylim(-1.15, 0.5); ax.set_yticks([0])
    ax.set_yticklabels([f"Proposed findings\n(n = {p['proposed']})"])
    ax.set_xticks([0, 50, 100, 150, p["proposed"]])
    _panel_axes(ax); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for _l, _n, c in segs]
    ax.legend(handles, [f"{lab} ({n})" for lab, n, _c in segs], loc="lower center", bbox_to_anchor=(0.45, 1.25),
              ncol=3, frameon=False, fontsize=6.9, handlelength=1.0, columnspacing=1.2)
    dup = p["kept"] - p["new_findings"]
    ax.annotate(f"{p['kept']} accepted \u2212 {dup} duplicates = {p['new_findings']} unique findings",
                xy=(p["kept"] / 2, -0.29), xytext=(p["kept"] / 2, -0.78), ha="center", va="center", fontsize=7.0,
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8})
    bx = fig.add_subplot(gs[1])
    fields = [("drug", "Drug"), ("population", "Population"), ("ada_pct", "ADA percentage"),
              ("nab_pct", "NAb percentage"), ("nab_basis", "NAb basis"), ("effect_on_pk", "Effect on PK"),
              ("effect_on_efficacy", "Effect on efficacy"), ("effect_on_safety", "Effect on safety")]
    for r, (key, _label) in enumerate(fields):
        f = audit[key]
        n = sum(f.values())
        left = 0.0
        for part, colour in (("supported", SUP), ("partly", PART), ("not_supported", NOTS)):
            v = f.get(part, 0)
            bx.barh(r, v / n, left=left, color=colour, height=0.62, edgecolor="white", lw=0.6)
            if v / n >= 0.07:
                bx.text(left + v / n / 2, r, str(v), ha="center", va="center", fontsize=6.8,
                        color="white" if colour != PART else NAVY)
            left += v / n
        bx.text(1.015, r, f"n = {n}", va="center", fontsize=6.9, transform=bx.get_yaxis_transform())
    bx.set_ylim(len(fields) - 0.5, -0.5); bx.set_yticks(range(len(fields)))
    bx.set_yticklabels([label for _k, label in fields])
    bx.set_xlim(0, 1); bx.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); bx.set_xticklabels(["0", "25", "50", "75", "100"])
    bx.set_xlabel("Share of populated fields (%)")
    _panel_axes(bx); bx.tick_params(axis="y", length=0)
    hs = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (SUP, PART, NOTS)]
    bx.legend(hs, ["Supported by the source passage", "Partly supported", "Not supported"], loc="upper center",
              bbox_to_anchor=(0.45, 1.11), ncol=3, frameon=False, fontsize=6.9, handlelength=1.0)
    bx.text(0.0, 1.17, "Field support assessed by gpt-oss-120b (LLM-based assessment, not an expert review)",
            transform=bx.transAxes, fontsize=7.2, style="italic", color="#5b6b7d")
    fig.text(0.012, 0.955, "A", fontsize=11, fontweight="bold")
    fig.text(0.012, 0.575, "B", fontsize=11, fontweight="bold")
    _save(fig, "fig4-extraction")




if __name__ == "__main__":
    fig1_design()
    fig2_categories()
    fig3_worked_example()
    fig4_extraction()
