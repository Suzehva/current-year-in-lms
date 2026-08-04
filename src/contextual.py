import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .constants import (
    CONTEXTUAL_ASSOCIATION_FORMATTERS,
    CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR,
    HF_CACHE_DIR,
    ModelSpec,
    PAST_VERBS,
    PRESFUT_VERBS,
)
from .helpers import batched_next_token_probs, sanitize_filename


def _verb_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    past_ids, presfut_ids = [], []
    for verb in PAST_VERBS:
        ids = tokenizer(f" {verb}", add_special_tokens=False).input_ids
        if ids:
            past_ids.append(ids[0])
    for verb in PRESFUT_VERBS:
        ids = tokenizer(f" {verb}", add_special_tokens=False).input_ids
        if ids:
            presfut_ids.append(ids[0])
    return past_ids, presfut_ids


def run_contextual_association_inference(
    model_specs: list[ModelSpec],
    outdir: Path,
    batch_size: int = 32,
    top_k: int = 8,
    prompts=None,
    output_suffix: str = "context_acy",
) -> dict[str, list[dict]]:
    """
    For each model, measures P(past verb) and P(pres/fut verb) as next-token
    probabilities after each prompt.
    prompts: list of ContextualAssociationPrompt; defaults to CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR.
    output_suffix: used in the output filename, e.g. "context_acy_no_year".
    Returns dict mapping model_key -> list of result rows.
    """
    if prompts is None:
        prompts = CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    outdir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, list[dict]] = {}

    for spec in model_specs:
        out_path = outdir / f"{sanitize_filename(spec.name)}_{output_suffix}.json"

        print(f"\nLoading model: {spec.model_name} (revision={spec.revision})")
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR,
        )
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_name, revision=spec.revision,
            torch_dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR,
        ).to(device).eval()

        past_ids, presfut_ids = _verb_token_ids(tokenizer)
        formatter = CONTEXTUAL_ASSOCIATION_FORMATTERS[spec.mode]

        formatted = []
        for p in prompts:
            prompt_text = p.cont if spec.mode.value == "cont" else p.qa
            formatted.append(formatter(prompt_text, p.prefill, None))

        print(f"  Running {len(formatted)} contextual prompts")
        all_probs = batched_next_token_probs(
            model, tokenizer, formatted, device, batch_size=batch_size,
        )

        rows = []
        for i, p in enumerate(prompts):
            probs = all_probs[i]
            top = torch.topk(probs, top_k)
            top_tokens = [
                {"token": tokenizer.decode([tid.item()]), "prob": round(prob.item(), 5)}
                for tid, prob in zip(top.indices, top.values)
            ]
            rows.append({
                "model_key": spec.name,
                "context_year": p.context_year,
                "label": p.label,
                "prompt": p.cont,
                "past_prob": sum(probs[tid].item() for tid in past_ids),
                "presfut_prob": sum(probs[tid].item() for tid in presfut_ids),
                "top_tokens": top_tokens,
            })

        with open(out_path, "w") as f:
            json.dump({"rows": rows}, f, indent=2)
        print(f"Saved {out_path}")

        all_results[spec.name] = rows

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_results


def plot_contextual_stacked_bar(
    results: dict[str, list[dict]],
    outdir: Path,
    normalize: bool = False,
    past_color: str = "orange",
    presfut_color: str = "purple",
    prompts=None,
    plot_suffix: str = "context_acy",
) -> None:
    """
    Stacked bar chart mirroring the associative tense plot:
      x-axis = event prompts ordered by context_year
      y-axis = P(past verb) [bottom, orange] + P(pres/fut verb) [top, purple]

    normalize=True rescales each bar so past+presfut = 1 (shows ratio only).
    normalize=False shows raw probabilities (bar height = total tense mass).
    prompts: list of ContextualAssociationPrompt; defaults to CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR.
    plot_suffix: used in output filenames.
    """
    if prompts is None:
        prompts = CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR
    outdir.mkdir(parents=True, exist_ok=True)

    _valid_top_tokens = {"was", "were", "is", "are", "will"}

    # Build per-model label->row lookup first so we can filter before plotting.
    all_row_by_label = {mk: {r["label"]: r for r in rows} for mk, rows in results.items()}

    # Drop any label where ANY model's top predicted token is not a tense verb.
    prompts_sorted = sorted(prompts, key=lambda p: p.context_year)
    filtered_prompts = []
    for p in prompts_sorted:
        keep = True
        for mk, row_by_label in all_row_by_label.items():
            row = row_by_label.get(p.label, {})
            top_tokens = row.get("top_tokens", [])
            top = top_tokens[0]["token"].strip() if top_tokens else ""
            if top not in _valid_top_tokens:
                keep = False
                break
        if keep:
            filtered_prompts.append(p)
        else:
            print(f"  [filter] dropping '{p.label}' — top token not a tense verb")
    prompts_sorted = filtered_prompts

    x_labels = [p.label for p in prompts_sorted]
    x_pos = list(range(len(prompts_sorted)))

    _display_names = {
        "base_1b": "OLMo2-1B",
        "sft_1b":  "OLMo2-1B-SFT",
        "base_7b": "OLMo2-7B",
        "sft_7b":  "OLMo2-7B-SFT",
    }

    for model_key, rows in results.items():
        row_by_label = all_row_by_label[model_key]

        past_probs = []
        presfut_probs = []
        for p in prompts_sorted:
            r = row_by_label.get(p.label, {})
            past_probs.append(r.get("past_prob", 0.0))
            presfut_probs.append(r.get("presfut_prob", 0.0))

        if normalize:
            normed_past, normed_presfut = [], []
            for pa, pf in zip(past_probs, presfut_probs):
                total = pa + pf
                if total > 0:
                    normed_past.append(pa / total)
                    normed_presfut.append(pf / total)
                else:
                    normed_past.append(0.0)
                    normed_presfut.append(0.0)
            past_probs, presfut_probs = normed_past, normed_presfut

        fig, ax = plt.subplots(figsize=(max(14, len(x_pos) * 0.55), 4.5))
        ax.bar(x_pos, past_probs, color=past_color, label="Past Verbs", zorder=3)
        ax.bar(x_pos, presfut_probs, bottom=past_probs, color=presfut_color,
               label="Present+Future Verbs", zorder=3)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_xlabel("Event (ordered by year)")
        y_label = "Normalized fraction" if normalize else "Next-token probability"
        ax.set_ylabel(y_label)
        ax.set_title(f"{plot_suffix} tense prediction: {_display_names.get(model_key, model_key)}")
        ax.legend(fontsize=16, loc="upper right")
        ax.grid(axis="y", alpha=0.25, zorder=0)
        if normalize:
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
        else:
            ax.set_ylim(bottom=0)

        # Light vertical separator between years
        years_seen = []
        for i, p in enumerate(prompts_sorted):
            if p.context_year not in years_seen:
                years_seen.append(p.context_year)
                if i > 0:
                    ax.axvline(i - 0.5, color="gray", linewidth=0.4, alpha=0.4, zorder=1)
            ax.text(i, -0.005 if normalize else -0.0005, str(p.context_year),
                    ha="center", va="top", fontsize=5.5, color="gray",
                    transform=ax.get_xaxis_transform())

        fig.tight_layout()
        norm_suffix = "_norm" if normalize else "_raw"
        outpath = outdir / f"{sanitize_filename(model_key)}_{plot_suffix}_stacked{norm_suffix}.png"
        fig.savefig(outpath, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {outpath}")

    # Combined: one subplot per model
    if len(results) > 1:
        n = len(results)
        fig, axes = plt.subplots(n, 1, figsize=(max(28, len(x_pos) * 1.1), 8 * n),
                                  sharex=True)
        if n == 1:
            axes = [axes]
        for ax, (model_key, rows) in zip(axes, results.items()):
            row_by_label = all_row_by_label[model_key]
            pp = [row_by_label.get(p.label, {}).get("past_prob", 0.0) for p in prompts_sorted]
            pfp = [row_by_label.get(p.label, {}).get("presfut_prob", 0.0) for p in prompts_sorted]
            if normalize:
                normed = [(pa/(pa+pf) if (pa+pf)>0 else 0.0, pf/(pa+pf) if (pa+pf)>0 else 0.0)
                          for pa, pf in zip(pp, pfp)]
                pp = [x[0] for x in normed]
                pfp = [x[1] for x in normed]
            bars_past = ax.bar(x_pos, pp, color=past_color, label="Past Verbs", zorder=3)
            bars_pf = ax.bar(x_pos, pfp, bottom=pp, color=presfut_color, label="Present+Future Verbs", zorder=3)
            ax.set_ylabel("Normalized fraction" if normalize else "Next-token probability", fontsize=32)
            ax.set_title(_display_names.get(model_key, model_key), fontsize=36)
            ax.tick_params(axis="y", labelsize=30)
            ax.grid(axis="y", alpha=0.25, zorder=0)
            for i, p in enumerate(prompts_sorted):
                if p.context_year not in [prompts_sorted[j].context_year for j in range(i)]:
                    if i > 0:
                        ax.axvline(i - 0.5, color="gray", linewidth=0.4, alpha=0.4, zorder=1)
        axes[-1].set_xticks(x_pos)
        axes[-1].set_xticklabels(x_labels, rotation=45, ha="right", fontsize=30)
        axes[-1].set_xlabel("Event (ordered by year)", fontsize=40)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.legend([bars_past, bars_pf], ["Past Verbs", "Present+Future Verbs"], fontsize=40,
                   loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99),
                   bbox_transform=fig.transFigure)
        norm_suffix = "_norm" if normalize else "_raw"
        outpath = outdir / f"{plot_suffix}_all_models_stacked{norm_suffix}.png"
        fig.savefig(outpath, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {outpath}")




def print_contextual_association_table(results: dict[str, list[dict]], prompts=None, label: str = "context_acy") -> None:
    """Print P(past) and top predicted tokens for each model x prompt."""
    if prompts is None:
        prompts = CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR
    model_keys = list(results.keys())
    header = f"{'label':<32} {'yr':>4}" + "".join(f" {'P(past)|'+k:>18}" for k in model_keys) + "  top tokens (first model)"
    sep = "-" * (len(header) + 20)
    print("\n" + "=" * len(sep))
    print(f"{label}: P(past verb) + top next-token predictions")
    print("=" * len(sep))
    print(header)
    print(sep)

    first_key = model_keys[0] if model_keys else None
    rows_by_label: dict[str, dict] = {}
    for key, rows in results.items():
        for row in rows:
            rows_by_label.setdefault(row["label"], {})
            rows_by_label[row["label"]][key] = row
            rows_by_label[row["label"]]["context_year"] = row["context_year"]

    for p in sorted(prompts, key=lambda x: x.context_year):
        entry = rows_by_label.get(p.label, {})
        yr = entry.get("context_year", p.context_year)
        prob_cols = "".join(
            f" {entry[k]['past_prob']:>18.4f}" if k in entry else f" {'N/A':>18}"
            for k in model_keys
        )
        top_str = ""
        if first_key and first_key in entry:
            top = entry[first_key].get("top_tokens", [])[:4]
            top_str = "  " + " | ".join(f"{t['token']!r}:{t['prob']:.3f}" for t in top)
        print(f"{p.label:<32} {yr:>4}{prob_cols}{top_str}")
    print("=" * len(sep))
