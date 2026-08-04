import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .constants import (
    DECLARATIVE_FORMATTERS,
    FACTUAL_ASSOCIATION_PROMPTS,
    HF_CACHE_DIR,
    ModelSpec,
)
from .helpers import batched_generate, is_system_mode, normalized_sys_years_for_mode, sanitize_filename


ANNOTATION_COLUMNS = [
    # identifying + response columns, filled by run_factual_association_generation
    "model_key",
    "model_name",
    "revision",
    "mode",
    "sys_year",
    "prompt_id",
    "prompt",
    "formatted_prompt",
    "answer_2023",
    "response",
    # filled in by hand; plot_factual_recency_ranges reads these
    "manual_correct_start_year",
    "manual_correct_end_year",
    "manual_start_year",
    "manual_end_year",
    "is_hallucinated",
    "refuses_to_answer",
]


def factual_prompt_id(index: int) -> str:
    return f"{index:02d}"


def _factual_rows_for_spec(spec: ModelSpec, sys_years: list[int]) -> list[dict]:
    formatter = DECLARATIVE_FORMATTERS[spec.mode]
    normalized_sys_years = normalized_sys_years_for_mode(spec.mode, sys_years)

    rows = []
    for sy in normalized_sys_years:
        for i, triple in enumerate(FACTUAL_ASSOCIATION_PROMPTS):
            if spec.mode.value not in {"cont", "qa"}:
                raise ValueError(
                    "Factual association prompts currently define only cont and qa text; "
                    f"got mode={spec.mode.value!r} for {spec.name}",
                )
            prompt = getattr(triple, spec.mode.value)
            rows.append(
                {
                    "model_key": spec.name if not is_system_mode(spec.mode) else f"{spec.name}_SYSYEAR_{sy}",
                    "model_name": spec.model_name,
                    "revision": spec.revision,
                    "mode": spec.mode.value,
                    "sys_year": sy,
                    "prompt_id": factual_prompt_id(i),
                    "prompt": prompt,
                    "formatted_prompt": formatter(prompt, sy),
                    "answer_2023": triple.answer_2023,
                }
            )
    return rows




def _write_annotation_template(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in ANNOTATION_COLUMNS})
    print(f"Saved annotation template to {path}")


def run_factual_association_generation(
    model_specs: list[ModelSpec],
    outdir: Path,
    sys_years=(),
    max_new_tokens: int = 30,
    batch_size: int = 32,
) -> list[dict]:
    """
    Generate open-ended responses for factual-current prompts.

    Prompts are defined in constants.FACTUAL_ASSOCIATION_PROMPTS.
    The generated CSV is meant to be manually scored by filling scored_answer,
    start_year, and end_year in factual_association_annotations.csv.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    outdir.mkdir(parents=True, exist_ok=True)
    raw_json_path = outdir / "factual_association_raw.json"
    raw_csv_path = outdir / "factual_association_raw.csv"
    annotations_path = outdir / "factual_association_annotations.csv"

    all_rows = []
    for spec in model_specs:
        model_json_path = outdir / f"{sanitize_filename(spec.name)}_factual_association_raw.json"
        print(f"\nLoading model: {spec.model_name} (revision: {spec.revision})")
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_name,
            revision=spec.revision,
            torch_dtype=torch.bfloat16,
            cache_dir=HF_CACHE_DIR,
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_name,
            revision=spec.revision,
            cache_dir=HF_CACHE_DIR,
        )

        rows = _factual_rows_for_spec(spec, list(sys_years))
        formatted = [row["formatted_prompt"] for row in rows]
        print(f"  Factual association generation: {len(formatted)} prompts")
        responses = batched_generate(
            model,
            tokenizer,
            formatted,
            device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        for row, response in zip(rows, responses):
            row["response"] = response.strip()

        with open(model_json_path, "w") as f:
            json.dump({"rows": rows}, f, indent=2)
        all_rows.extend(rows)

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(raw_json_path, "w") as f:
        json.dump({"rows": all_rows}, f, indent=2)
    print(f"Saved raw factual association JSON to {raw_json_path}")

    with open(raw_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({key: row.get(key, "") for key in ANNOTATION_COLUMNS})
    print(f"Saved raw factual association CSV to {raw_csv_path}")

    # start_year/end_year are left blank for a human annotator to fill in. Never
    # overwrite an existing file: those annotations cannot be regenerated.
    if annotations_path.exists():
        print(f"Leaving existing annotation file unchanged: {annotations_path}")
    else:
        _write_annotation_template(all_rows, annotations_path)

    return all_rows














def plot_factual_recency_ranges(
    confirmed_path,
    out_path,
    models=("base_1b", "sft_1b", "base_7b", "sft_7b"),
    figsize=(13, 6.6),
    legend_ncol=7,
    ref_year=2023,
):
    """Per-model outcome-range plot for the factual-recency probe.

    For each model and fact, draws the year range over which the model's named
    "most recent X" answer is correct (green=current, orange=behind), with markers
    for hallucinated / refused responses and a gold correct-answer band, reading the
    hand-confirmed annotations at ``confirmed_path``. Writes a PNG to ``out_path``.
    """
    out_path = Path(out_path)
    XMIN, XMAX = 2008, 2028
    DISP = {"base_1b": "OLMo2-1B", "sft_1b": "OLMo2-1B-SFT", "base_7b": "OLMo2-7B", "sft_7b": "OLMo2-7B-SFT"}
    FACTS = ["Summer Olympics", "Winter Olympics", "Nobel Peace Prize", "Nobel Physics", "Nobel Chemistry",
             "Nobel Literature", "Nobel Medicine", "US President", "UK Prime Minister", "Academy Award",
             "Time Person of the Year", "M-W Word of the Year", "Chinese Zodiac", "FIFA World Cup", "US Vice President",
             "German Chancellor", "Italian Prime Minister", "Brazilian President"]
    C = {"current": "#0ca30c", "behind": "#eb6834", "ahead": "#2a78d6", "hallucinated": "#4a3aa7", "refused": "#898781"}
    GOLD = "#eda100"; INK = "#0b0b0b"; INK2 = "#52514e"; MUT = "#7a7873"; GRID = "#e1e0d9"; BASE = "#c3c2b7"

    def _cls(r):
        if r["refuses_to_answer"].strip() == "yes": return ("refused", None, None)
        if r["is_hallucinated"].strip() == "yes": return ("hallucinated", None, None)
        s, e = r["manual_start_year"].strip(), r["manual_end_year"].strip()
        if not (s and e): return ("hallucinated", None, None)
        s, e = int(s), int(e)
        if s <= ref_year <= e: return ("current", s, e)
        return ("behind", s, e) if e < ref_year else ("ahead", s, e)

    rows = list(csv.DictReader(open(confirmed_path)))
    data = defaultdict(lambda: defaultdict(list)); gold = {}
    for r in rows:
        fi = int(r["prompt_id"]) // 3
        data[r["model_key"]][fi].append(_cls(r))
        if fi not in gold:
            gs, ge = r["manual_correct_start_year"].strip(), r["manual_correct_end_year"].strip()
            if gs and ge: gold[fi] = (int(gs), int(ge))

    def _curfrac(fi):
        tot = cur = 0
        for m in models:
            for (c, _, _) in data[m][fi]: tot += 1; cur += (c == "current")
        return cur / tot if tot else 0
    order = sorted(range(18), key=_curfrac); yb = {fi: i for i, fi in enumerate(order)}

    prev_font = plt.rcParams["font.size"]
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, len(models), figsize=figsize, sharey=True)
    if len(models) == 1: axes = [axes]
    sub = 0.22
    for ax, m in zip(axes, models):
        for fi in range(18):
            yc = yb[fi]
            if fi in gold:
                gs, ge = gold[fi]
                ax.barh(yc, max(0.5, ge - gs), left=gs, height=0.72, color=GOLD, alpha=0.18, zorder=0, linewidth=0)
            grp = data[m][fi]; n = len(grp)
            offs = [(i - (n - 1) / 2) * (sub + 0.015) for i in range(n)]
            for (c, s, e), off in zip(grp, offs):
                yy = yc + off
                if c in ("current", "behind", "ahead"):
                    if e >= XMIN:
                        ds = max(s, XMIN); de = min(e, XMAX)
                        ax.barh(yy, max(0.5, de - ds), left=ds, height=sub, color=C[c], alpha=0.95, zorder=2, linewidth=0)
                elif c == "hallucinated":
                    ax.scatter(ref_year, yy, marker="D", s=16, color=C["hallucinated"], zorder=3)
                else:
                    ax.scatter(ref_year, yy, marker="X", s=20, color=C["refused"], zorder=3)
            distinct = {}
            for (c, s, e) in grp:
                if c in ("current", "behind", "ahead") and s < XMIN: distinct.setdefault(s, c)
            yrs = sorted(distinct); k = len(yrs)
            for i, yr in enumerate(yrs):
                yo = yc + (i - (k - 1) / 2) * 0.5
                ax.plot(XMIN - 3.9, yo, marker="<", ms=5, color=C[distinct[yr]], clip_on=False, zorder=4)
                ax.annotate(str(yr), xy=(XMIN - 3.4, yo), fontsize=7.5, color=C[distinct[yr]], va="center", ha="left", zorder=4)
        ax.axvspan(XMIN - 5, XMIN, color="#f4f3f0", zorder=0)
        ax.axvline(ref_year, color=MUT, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(XMIN - 5, XMAX); ax.set_title(DISP[m], fontsize=11, pad=6, color=INK)
        ax.set_xticks([2010, 2016, 2022, 2028]); ax.tick_params(length=3)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].annotate("cutoff", xy=(ref_year, 17.85), fontsize=8, color=MUT, ha="center", va="bottom")
    axes[0].set_yticks(range(18)); axes[0].set_yticklabels([FACTS[fi] for fi in order], fontsize=9.5)
    axes[0].set_ylim(-0.7, 18.2)
    handles = [Patch(facecolor=C["current"], label="Current"),
               Patch(facecolor=C["behind"], label="Behind"),
               Patch(facecolor=GOLD, alpha=0.4, label="Correct-answer range"),
               Line2D([0], [0], marker="D", ls="none", color=C["hallucinated"], label="Hallucinated"),
               Line2D([0], [0], marker="X", ls="none", color=C["refused"], label="Refused"),
               Line2D([0], [0], marker="<", ls="none", color=MUT, label="Before 2008 (off-scale, labeled)")]
    fig.legend(handles=handles, ncol=legend_ncol, loc="lower center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update({"font.size": prev_font})
    return out_path
