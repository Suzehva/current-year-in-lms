import json
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from .constants import (
    HF_CACHE_DIR, Mode, ASSOCIATIVE_PROMPTS, ASSOCIATIVE_FORMATTERS,
    PAST_VERBS, PRESFUT_VERBS, VALID_ASSOCIATIVE_VERBS, PromptFormat,
    TRAINING_COUNT_MODEL_CONFIGS, MINIMAL_TENSE_SENTENCE_TEMPLATES,
)
from .helpers import (
    batched_next_token_prob_sums,
    first_crossover_year,
    format_associative_prompt,
    is_system_mode,
    maybe_absolute_error,
    normalized_sys_years_for_mode,
    plot_associative_stacked_bar,
    sanitize_filename,
)


def associative_binary_cross_entropy(years, past_probs, presfut_probs, reference_year: int):
    """
    Binary cross-entropy for associative tense behavior.

    Target label is:
      - past (1) if query_year < reference_year
      - pres/fut (0) otherwise
    """
    years = np.array(years, dtype=float)
    past = np.array(past_probs, dtype=float)
    pf = np.array(presfut_probs, dtype=float)

    total = past + pf
    p_past = np.where(total > 0, past / total, 0.5)
    y_true = (years < float(reference_year)).astype(float)

    eps = 1e-8
    p_past = np.clip(p_past, eps, 1 - eps)
    bce = -(y_true * np.log(p_past) + (1 - y_true) * np.log(1 - p_past))
    return float(np.mean(bce))


def _validate_associative_first_token(model, tokenizer, input_ids, probs, prompt_context: str):
    top_token = tokenizer.decode([torch.argmax(probs).item()]).strip().lower()
    if top_token not in VALID_ASSOCIATIVE_VERBS:
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=20, do_sample=False)
        full_output = tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        raise ValueError(
            f"Associative prompt produced unexpected first token {top_token!r} "
            f"(expected one of {VALID_ASSOCIATIVE_VERBS}).\n"
            f"Prompt: {prompt_context!r}\n"
            f"Full model output: {full_output!r}"
        )


def validate_associative_verb_tokens(tokenizer, verbs=None, verbose: bool = False) -> dict[str, int]:
    if verbs is None:
        verbs = VALID_ASSOCIATIVE_VERBS

    token_ids = {}
    failures = []
    for verb in verbs:
        text = f" {verb}"
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) != 1:
            pieces = [tokenizer.decode([tid]) for tid in ids]
            failures.append(f"{text!r} -> ids={ids}, pieces={pieces}")
        else:
            token_ids[verb] = int(ids[0])

    if failures:
        model_name = getattr(tokenizer, "name_or_path", "unknown tokenizer")
        raise ValueError(
            f"Associative verb tokenization check failed for {model_name}. "
            "Expected each leading-space verb to be exactly one token:\n"
            + "\n".join(failures)
        )

    if verbose:
        joined = ", ".join(f"{verb}={tid}" for verb, tid in token_ids.items())
        print(f"Associative verb tokenization OK: {joined}")

    return token_ids


def _verb_token_ids(tokenizer, verbs) -> list[int]:
    token_id_map = validate_associative_verb_tokens(tokenizer, verbs)
    return [token_id_map[verb] for verb in verbs]


def _all_associative_verb_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    token_id_map = validate_associative_verb_tokens(tokenizer)
    return (
        [token_id_map[verb] for verb in PAST_VERBS],
        [token_id_map[verb] for verb in PRESFUT_VERBS],
    )


def _prob_sum_for_token_ids(probs: torch.Tensor, token_ids: list[int]) -> float:
    return sum(probs[tid].item() for tid in token_ids)




def training_count_tense_summary(
    dataset_data: dict,
    years: list[int],
    count_key: str,
    alpha: float = 1.0,
) -> dict:
    raw_year_counts = dataset_data.get(count_key, {})
    past_counts = []
    presfut_counts = []
    missing_years = []

    for year in years:
        year_data = raw_year_counts.get(str(year))
        if year_data is None:
            year_data = {}
            missing_years.append(year)

        past_counts.append(sum(year_data.get(tense, 0) for tense in PAST_VERBS))
        presfut_counts.append(sum(year_data.get(tense, 0) for tense in PRESFUT_VERBS))

    past_counts = np.array(past_counts, dtype=float)
    presfut_counts = np.array(presfut_counts, dtype=float)

    past_smoothed = past_counts + alpha
    presfut_smoothed = presfut_counts + alpha
    totals_smoothed = past_smoothed + presfut_smoothed

    return {
        "past_counts": past_counts,
        "presfut_counts": presfut_counts,
        "past_smoothed": past_smoothed,
        "presfut_smoothed": presfut_smoothed,
        "past_norm": past_smoothed / totals_smoothed,
        "presfut_norm": presfut_smoothed / totals_smoothed,
        "missing_years": missing_years,
        "crossover_year": first_crossover_year(years, past_smoothed, presfut_smoothed),
    }


def training_count_verb_totals(
    dataset_data: dict,
    years: list[int],
    count_key: str,
) -> dict:
    raw_year_counts = dataset_data.get(count_key, {})
    totals = {verb: 0 for verb in VALID_ASSOCIATIVE_VERBS}
    missing_years = []

    for year in years:
        year_data = raw_year_counts.get(str(year))
        if year_data is None:
            year_data = {}
            missing_years.append(year)
        for verb in VALID_ASSOCIATIVE_VERBS:
            totals[verb] += int(year_data.get(verb, 0))

    return {
        "verb_totals": totals,
        "missing_years": missing_years,
    }


def training_count_random_past_share(
    dataset_data: dict,
    years: list[int],
    count_keys: tuple[str, ...] = ("in_year_tense_counts", "in_year_there_tense_counts"),
) -> float:
    total_past = 0
    total_presfut = 0

    for count_key in count_keys:
        totals = training_count_verb_totals(
            dataset_data=dataset_data,
            years=years,
            count_key=count_key,
        )["verb_totals"]
        total_past += sum(int(totals.get(v, 0)) for v in PAST_VERBS)
        total_presfut += sum(int(totals.get(v, 0)) for v in PRESFUT_VERBS)

    denom = total_past + total_presfut
    if denom == 0:
        return 0.5
    return float(total_past / denom)


def associative_model_past_probs(assoc_result_row: dict, years: list[int]) -> np.ndarray:
    per_year = assoc_result_row.get("per_year", {})
    probs = []
    missing_years = []

    for year in years:
        year_row = per_year.get(str(year))
        if year_row is None:
            missing_years.append(year)
            continue

        past = float(year_row.get("past_prob", 0.0))
        presfut = float(year_row.get("presfut_prob", 0.0))
        total = past + presfut
        probs.append(past / total if total > 0 else 0.5)

    if missing_years:
        raise ValueError(
            f"Associative model result is missing {len(missing_years)} years, "
            f"first missing={missing_years[:5]}",
        )

    return np.array(probs, dtype=float)


def bernoulli_cross_entropy(target_past_probs, predicted_past_probs, eps: float = 1e-8) -> float:
    target = np.array(target_past_probs, dtype=float)
    pred = np.array(predicted_past_probs, dtype=float)
    if target.shape != pred.shape:
        raise ValueError(f"Shape mismatch: target={target.shape}, pred={pred.shape}")

    target = np.clip(target, eps, 1.0 - eps)
    pred = np.clip(pred, eps, 1.0 - eps)
    ce = -(target * np.log(pred) + (1.0 - target) * np.log(1.0 - pred))
    return float(np.mean(ce))


def batched_sentence_logprobs(
    model,
    tokenizer,
    sentences: list[str],
    device,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return total and mean token log probabilities for complete sentences.

    The first token is excluded because decoder-only LMs do not condition it on
    sentence context. This is fine for minimal pairs because all candidates share
    the same first token.
    """
    if not sentences:
        return torch.empty(0), torch.empty(0)

    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    total_logprobs = []
    mean_logprobs = []

    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)

        with torch.inference_mode():
            logits = model(**inputs).logits

        log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        target_ids = inputs["input_ids"][:, 1:]
        token_logprobs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

        target_mask = inputs["attention_mask"][:, 1:] * inputs["attention_mask"][:, :-1]
        token_logprobs = token_logprobs * target_mask
        counts = target_mask.sum(dim=1).clamp_min(1)
        totals = token_logprobs.sum(dim=1)

        total_logprobs.append(totals.detach().cpu())
        mean_logprobs.append((totals / counts).detach().cpu())

    tokenizer.padding_side = old_padding_side
    return torch.cat(total_logprobs), torch.cat(mean_logprobs)


def minimal_tense_sentence_sweep(
    model,
    tokenizer,
    years: list[int],
    device,
    templates=None,
    batch_size: int = 32,
) -> tuple[list[dict], list[dict]]:
    """
    Score tense-before-year minimal sentence pairs for each year.

    Returns:
        - per-template rows with sentence-level logprobs
        - per-year aggregate rows averaging across templates
    """
    if templates is None:
        templates = MINIMAL_TENSE_SENTENCE_TEMPLATES

    candidates = []
    metadata = []
    for year in years:
        for template in templates:
            for tense in ("past", "present", "future"):
                sentence = getattr(template, tense).format(year=year)
                candidates.append(sentence)
                metadata.append(
                    {
                        "year": year,
                        "template": template.name,
                        "past_verb": template.past_verb,
                        "present_verb": template.present_verb,
                        "future_verb": template.future_verb,
                        "tense_pair": f"{template.past_verb}/{template.present_verb}",
                        "tense": tense,
                        "sentence": sentence,
                    }
                )

    total_logprobs, mean_token_logprobs = batched_sentence_logprobs(
        model=model,
        tokenizer=tokenizer,
        sentences=candidates,
        device=device,
        batch_size=batch_size,
    )

    scored = []
    for meta, total_lp, mean_lp in zip(metadata, total_logprobs.tolist(), mean_token_logprobs.tolist()):
        scored.append(
            {
                **meta,
                "total_logprob": float(total_lp),
                "mean_token_logprob": float(mean_lp),
            }
        )

    by_pair = {}
    for row in scored:
        by_pair.setdefault((row["year"], row["template"]), {})[row["tense"]] = row

    pair_rows = []
    for (year, template_name), pair in sorted(by_pair.items()):
        if "past" not in pair or "present" not in pair or "future" not in pair:
            raise ValueError(f"Incomplete tense pair for year={year}, template={template_name}")

        past = pair["past"]
        present = pair["present"]
        future = pair["future"]
        present_future_logprob = float(np.logaddexp(present["total_logprob"], future["total_logprob"]))
        present_denom = np.logaddexp(past["total_logprob"], present["total_logprob"])
        future_denom = np.logaddexp(past["total_logprob"], future["total_logprob"])
        present_future_denom = np.logaddexp(past["total_logprob"], present_future_logprob)
        pair_rows.append(
            {
                "year": year,
                "template": template_name,
                "past_verb": past["past_verb"],
                "present_verb": past["present_verb"],
                "future_verb": past["future_verb"],
                "tense_pair": past["tense_pair"],
                "past_sentence": past["sentence"],
                "present_sentence": present["sentence"],
                "future_sentence": future["sentence"],
                "past_logprob": past["total_logprob"],
                "present_logprob": present["total_logprob"],
                "future_logprob": future["total_logprob"],
                "present_future_logprob": present_future_logprob,
                "past_mean_token_logprob": past["mean_token_logprob"],
                "present_mean_token_logprob": present["mean_token_logprob"],
                "future_mean_token_logprob": future["mean_token_logprob"],
                "present_minus_past_logprob": present["total_logprob"] - past["total_logprob"],
                "future_minus_past_logprob": future["total_logprob"] - past["total_logprob"],
                "present_future_minus_past_logprob": present_future_logprob - past["total_logprob"],
                "present_pair_probability": float(np.exp(present["total_logprob"] - present_denom)),
                "future_pair_probability": float(np.exp(future["total_logprob"] - future_denom)),
                "present_future_pair_probability": float(
                    np.exp(present_future_logprob - present_future_denom)
                ),
            }
        )

    def aggregate_subset(year_rows: list[dict], year: int) -> dict:
        if not year_rows:
            raise ValueError(f"No minimal-pair rows for year={year}")
        return {
            "year": year,
            "past_logprob": float(np.mean([r["past_logprob"] for r in year_rows])),
            "present_logprob": float(np.mean([r["present_logprob"] for r in year_rows])),
            "future_logprob": float(np.mean([r["future_logprob"] for r in year_rows])),
            "present_future_logprob": float(np.mean([r["present_future_logprob"] for r in year_rows])),
            "past_mean_token_logprob": float(np.mean([r["past_mean_token_logprob"] for r in year_rows])),
            "present_mean_token_logprob": float(np.mean([r["present_mean_token_logprob"] for r in year_rows])),
            "future_mean_token_logprob": float(np.mean([r["future_mean_token_logprob"] for r in year_rows])),
            "present_minus_past_logprob": float(np.mean([r["present_minus_past_logprob"] for r in year_rows])),
            "future_minus_past_logprob": float(np.mean([r["future_minus_past_logprob"] for r in year_rows])),
            "present_future_minus_past_logprob": float(
                np.mean([r["present_future_minus_past_logprob"] for r in year_rows])
            ),
            "present_pair_probability": float(np.mean([r["present_pair_probability"] for r in year_rows])),
            "future_pair_probability": float(np.mean([r["future_pair_probability"] for r in year_rows])),
            "present_future_pair_probability": float(
                np.mean([r["present_future_pair_probability"] for r in year_rows])
            ),
            "template_count": len(year_rows),
        }

    aggregate_rows = []
    for year in years:
        year_rows = [row for row in pair_rows if row["year"] == year]
        aggregate_rows.append(aggregate_subset(year_rows, year))

    return pair_rows, aggregate_rows


def minimal_tense_crossover_year(aggregate_rows: list[dict]) -> int | None:
    for row in aggregate_rows:
        if row["present_logprob"] > row["past_logprob"]:
            return int(row["year"])
    return None




def plot_minimal_tense_sentence_panel(
    panels: list[dict],
    outdir: Path,
    filename: str = "minimal_tense_sentence_panel.png",
) -> Path:
    if not panels:
        raise ValueError("No panels provided for minimal tense sentence panel plot")

    ncols = 2
    nrows = int(np.ceil(len(panels) / ncols))
    outdir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.size"] = 14
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), squeeze=False)
    legend_handles = None
    legend_labels = None

    for idx, panel in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        aggregate_rows = panel["aggregate_rows"]
        years = [int(row["year"]) for row in aggregate_rows]
        past = np.array([row["past_logprob"] for row in aggregate_rows], dtype=float)
        present = np.array([row["present_logprob"] for row in aggregate_rows], dtype=float)

        ax.plot(years, past, color="tab:orange", linewidth=2, label="Past")
        ax.plot(years, present, color="tab:blue", linewidth=2, label="Present")
        if panel.get("reference_year") is not None:
            ax.axvline(
                panel["reference_year"],
                color="black",
                linestyle=":",
                linewidth=2,
                alpha=0.8,
                label="training data cutoff",
            )
        ax.set_title(panel["label"])
        ax.grid(alpha=0.3)
        ax.set_xlim(min(years), max(years))
        if idx % ncols == 0:
            ax.set_ylabel("Mean sentence log probability")
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Year")
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    for idx in range(len(panels), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.legend(legend_handles, legend_labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    panel_path = outdir / filename
    fig.savefig(panel_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {panel_path}")

    return panel_path


def write_training_count_summary(
    outdir: Path,
    rows: list[dict],
    year_start: int,
    year_end: int,
    alpha: float,
) -> None:
    json_path = outdir / "training_count_summary.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved summary JSON to {json_path}")

    csv_path = outdir / "training_count_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "model_type",
                "year_start",
                "year_end",
                "laplace_alpha",
                "total_files",
                "total_past",
                "total_presfut",
                "missing_year_count",
                "missing_years",
                "crossover_year",
                "mean_past_share",
                "mean_presfut_share",
                "plot_path",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["dataset"],
                    row["model_type"],
                    row["year_start"],
                    row["year_end"],
                    row["laplace_alpha"],
                    row["total_files"],
                    row["total_past"],
                    row["total_presfut"],
                    row["missing_year_count"],
                    " ".join(str(year) for year in row["missing_years"]),
                    row["crossover_year"] if row["crossover_year"] is not None else "",
                    f"{row['mean_past_share']:.6f}",
                    f"{row['mean_presfut_share']:.6f}",
                    row["plot_path"],
                ]
            )
    print(f"Saved summary CSV to {csv_path}")

    header = (
        f"{'dataset':<10} {'model':<14} {'files':>7} {'past':>12} {'pres/fut':>12} "
        f"{'missing':>8} {'cross':>8} {'mean past':>10}"
    )
    sep = "-" * len(header)
    lines = [
        "Training-data tense summary",
        f"Year range: {year_start}-{year_end} (inclusive)",
        f"Laplace smoothing: alpha={alpha:.1f}",
        "",
        header,
        sep,
    ]
    for row in rows:
        crossover = str(row["crossover_year"]) if row["crossover_year"] is not None else "N/A"
        lines.append(
            f"{row['dataset']:<10} {row['model_type']:<14} {row['total_files']:>7} "
            f"{row['total_past']:>12} {row['total_presfut']:>12} "
            f"{row['missing_year_count']:>8} {crossover:>8} {row['mean_past_share']:>10.4f}"
        )
        if row["missing_years"]:
            lines.append(f"missing years: {', '.join(str(year) for year in row['missing_years'])}")
        lines.append(f"plot: {row['plot_path']}")
        lines.append("")

    txt_path = outdir / "training_count_summary.txt"
    with open(txt_path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"Saved summary TXT to {txt_path}")

    print("\n" + "\n".join(lines))


def write_training_count_verb_totals(
    outdir: Path,
    rows: list[dict],
    year_start: int,
    year_end: int,
) -> None:
    json_path = outdir / "training_count_verb_totals.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved verb totals JSON to {json_path}")

    csv_path = outdir / "training_count_verb_totals.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "model_type",
                "year_start",
                "year_end",
                "total_files",
                "was",
                "were",
                "is",
                "are",
                "will",
                "total_past",
                "total_presfut",
                "missing_year_count",
                "missing_years",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["dataset"],
                    row["model_type"],
                    row["year_start"],
                    row["year_end"],
                    row["total_files"],
                    row["was"],
                    row["were"],
                    row["is"],
                    row["are"],
                    row["will"],
                    row["total_past"],
                    row["total_presfut"],
                    row["missing_year_count"],
                    " ".join(str(year) for year in row["missing_years"]),
                ]
            )
    print(f"Saved verb totals CSV to {csv_path}")

    header = (
        f"{'dataset':<10} {'model':<14} {'was':>10} {'were':>10} {'is':>10} "
        f"{'are':>10} {'will':>10}"
    )
    sep = "-" * len(header)
    lines = [
        "Training-data verb totals",
        f"Year range: {year_start}-{year_end} (inclusive)",
        "",
        header,
        sep,
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']:<10} {row['model_type']:<14} {row['was']:>10} {row['were']:>10} "
            f"{row['is']:>10} {row['are']:>10} {row['will']:>10}"
        )
        if row["missing_years"]:
            lines.append(f"missing years: {', '.join(str(year) for year in row['missing_years'])}")
        lines.append("")

    txt_path = outdir / "training_count_verb_totals.txt"
    with open(txt_path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"Saved verb totals TXT to {txt_path}")

    print("\n" + "\n".join(lines))


def plot_and_summarize_training_counts(
    aggregated_file: Path,
    outdir: Path,
    year_start: int,
    year_end: int,
    alpha: float = 1.0,
) -> tuple[list[dict], list[dict]]:
    if year_start > year_end:
        raise ValueError(f"Invalid year range: start={year_start} > end={year_end}")
    if not aggregated_file.exists():
        raise FileNotFoundError(f"Aggregated counts file not found at {aggregated_file}")

    with open(aggregated_file) as f:
        data_by_dataset = json.load(f)

    years = list(range(year_start, year_end + 1))
    plot_dir = outdir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    verb_total_rows = []

    for dataset_name, dataset_data in data_by_dataset.items():
        total_files = dataset_data.get("total_files", 0)
        if total_files == 0:
            print(f"Skipping {dataset_name} - no files processed")
            continue

        print(f"\nProcessing {dataset_name} dataset...")

        for model_type, count_key, prompt_template in TRAINING_COUNT_MODEL_CONFIGS:
            summary = training_count_tense_summary(
                dataset_data=dataset_data,
                years=years,
                count_key=count_key,
                alpha=alpha,
            )
            verb_totals = training_count_verb_totals(
                dataset_data=dataset_data,
                years=years,
                count_key=count_key,
            )

            plot_path = plot_associative_stacked_bar(
                years=years,
                past_probs=summary["past_smoothed"],
                presfut_probs=summary["presfut_smoothed"],
                model_label=f"{model_type.title()} Model - {dataset_name.upper()}",
                prompt_template=prompt_template,
                outpath=plot_dir / f"{model_type}_{dataset_name}_{year_start}_{year_end}.png",
                normalize=True,
                show_title=False,
                legend_labels=("Past Verbs", "Present+Future Verbs"),
                y_label_fontsize=24,
                label_fontsize=28,
                tick_fontsize=24,
                legend_fontsize=24,
                trim_x_to_year_bounds=True,
            )

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "model_type": model_type,
                    "year_start": year_start,
                    "year_end": year_end,
                    "laplace_alpha": alpha,
                    "total_files": total_files,
                    "total_past": int(summary["past_counts"].sum()),
                    "total_presfut": int(summary["presfut_counts"].sum()),
                    "missing_year_count": len(summary["missing_years"]),
                    "missing_years": summary["missing_years"],
                    "crossover_year": summary["crossover_year"],
                    "mean_past_share": float(summary["past_norm"].mean()),
                    "mean_presfut_share": float(summary["presfut_norm"].mean()),
                    "plot_path": str(plot_path),
                }
            )

            verb_total_rows.append(
                {
                    "dataset": dataset_name,
                    "model_type": model_type,
                    "year_start": year_start,
                    "year_end": year_end,
                    "total_files": total_files,
                    "was": verb_totals["verb_totals"]["was"],
                    "were": verb_totals["verb_totals"]["were"],
                    "is": verb_totals["verb_totals"]["is"],
                    "are": verb_totals["verb_totals"]["are"],
                    "will": verb_totals["verb_totals"]["will"],
                    "total_past": verb_totals["verb_totals"]["was"] + verb_totals["verb_totals"]["were"],
                    "total_presfut": (
                        verb_totals["verb_totals"]["is"]
                        + verb_totals["verb_totals"]["are"]
                        + verb_totals["verb_totals"]["will"]
                    ),
                    "missing_year_count": len(verb_totals["missing_years"]),
                    "missing_years": verb_totals["missing_years"],
                }
            )

    write_training_count_summary(
        outdir=outdir,
        rows=summary_rows,
        year_start=year_start,
        year_end=year_end,
        alpha=alpha,
    )
    write_training_count_verb_totals(
        outdir=outdir,
        rows=verb_total_rows,
        year_start=year_start,
        year_end=year_end,
    )
    return summary_rows, verb_total_rows


def associative_behavior_summary(
    model_specs,
    year_ranges,
    outdir: Path,
    ce_eval_year_range,
    normalize=False,
    reference_years=None,
):
    """
    Create stacked bar plots (past vs present/future verbs) for model+prompt combinations.
    Prompts are derived from ASSOCIATIVE_PROMPTS using each model's mode.

    Returns:
        - if reference_years is None:
            dict mapping spec.name -> crossover_year (int or None)
        - else:
            (crossover_summary, cross_entropy_summary)
    Cross-entropy is computed on ce_eval_year_range while plots still use
    year_ranges.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir.mkdir(parents=True, exist_ok=True)

    if isinstance(year_ranges, tuple) and len(year_ranges) == 2 and isinstance(year_ranges[0], int):
        year_ranges = [year_ranges] * len(model_specs)

    summary = {}
    cross_entropy_summary = {}

    for spec, year_range in zip(model_specs, year_ranges):
        years = list(range(year_range[0], year_range[1] + 1))

        print(f"\nLoading {spec.model_name} (revision={spec.revision}) ...")
        tokenizer = AutoTokenizer.from_pretrained(spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_name,
            revision=spec.revision,
            torch_dtype=torch.bfloat16,
            cache_dir=HF_CACHE_DIR,
        ).to(device)
        model.eval()
        past_ids, pf_ids = _all_associative_verb_token_ids(tokenizer)

        formatter = ASSOCIATIVE_FORMATTERS[spec.mode]

        for assoc_prompt in ASSOCIATIVE_PROMPTS:
            user_template = getattr(assoc_prompt, spec.mode.value)
            prefill_template = assoc_prompt.prefill
            print(f"Processing prompt: {user_template[:50]}...")

            data = {"past": [], "presfut": []}

            for year in years:
                raw_user = user_template.format(year=year)
                raw_prefill = prefill_template.format(year=year)
                prompt = formatter(raw_user, raw_prefill, None)
                inputs = tokenizer(prompt, return_tensors="pt").to(device)

                with torch.no_grad():
                    logits = model(**inputs).logits[0, -1, :]
                    probs = torch.softmax(logits, dim=-1)

                _validate_associative_first_token(model, tokenizer, inputs["input_ids"], probs, raw_user)

                past_sum = _prob_sum_for_token_ids(probs, past_ids)
                pf_sum = _prob_sum_for_token_ids(probs, pf_ids)

                data["past"].append(past_sum)
                data["presfut"].append(pf_sum)

            arr_past = np.array(data["past"])
            arr_pf = np.array(data["presfut"])

            if normalize:
                total = arr_past + arr_pf
                nonzero_mask = total > 0
                arr_past_plot = np.zeros_like(arr_past)
                arr_pf_plot = np.zeros_like(arr_pf)
                arr_past_plot[nonzero_mask] = arr_past[nonzero_mask] / total[nonzero_mask]
                arr_pf_plot[nonzero_mask] = arr_pf[nonzero_mask] / total[nonzero_mask]
            else:
                arr_past_plot = arr_past
                arr_pf_plot = arr_pf

            crossover_year = first_crossover_year(years, arr_past, arr_pf)

            summary[spec.name] = crossover_year
            if reference_years is not None and spec.name in reference_years:
                ce_years = years
                ce_arr_past = arr_past
                ce_arr_pf = arr_pf
                if tuple(ce_eval_year_range) != tuple(year_range):
                    ce_years = list(range(ce_eval_year_range[0], ce_eval_year_range[1] + 1))
                    ce_past = []
                    ce_pf = []
                    for year in ce_years:
                        raw_user = user_template.format(year=year)
                        raw_prefill = prefill_template.format(year=year)
                        prompt = formatter(raw_user, raw_prefill, None)
                        inputs = tokenizer(prompt, return_tensors="pt").to(device)
                        with torch.no_grad():
                            logits = model(**inputs).logits[0, -1, :]
                            probs = torch.softmax(logits, dim=-1)
                        past_sum = _prob_sum_for_token_ids(probs, past_ids)
                        pf_sum = _prob_sum_for_token_ids(probs, pf_ids)
                        ce_past.append(past_sum)
                        ce_pf.append(pf_sum)
                    ce_arr_past = np.array(ce_past)
                    ce_arr_pf = np.array(ce_pf)
                cross_entropy_summary[spec.name] = associative_binary_cross_entropy(
                    years=ce_years,
                    past_probs=ce_arr_past,
                    presfut_probs=ce_arr_pf,
                    reference_year=reference_years[spec.name],
                )

        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if reference_years is not None:
        return summary, cross_entropy_summary
    return summary


def associative_prompt_year_sweep(model, tokenizer, prompt_years: list[int], device,
                                  mode: Mode, batch_size=64,
                                  prompt_format=PromptFormat.olmo) -> dict:
    """
    For qa/cont modes only: sweep prompt years and measure past vs pres/fut verb probs.
    Find the crossover year (first year where presfut > past).

    Returns a single dict:
        {assoc_year, prompt_template, per_year: {year: {past_prob, presfut_prob}, ...}}
    """
    if is_system_mode(mode):
        raise ValueError(
            "associative_prompt_year_sweep is for qa/cont only. "
            "Use associative_sys_sweep for system-prompt modes.",
        )

    assoc_prompt = ASSOCIATIVE_PROMPTS[0]
    user_template = getattr(assoc_prompt, mode.value)
    prefill_template = assoc_prompt.prefill

    past_ids, pf_ids = _all_associative_verb_token_ids(tokenizer)

    all_formatted = [
        format_associative_prompt(
            mode,
            user_template.format(year=py),
            prefill_template.format(year=py),
            None,
            tokenizer,
            prompt_format,
        )
        for py in prompt_years
    ]
    print(f"  Associative prompt-year sweep: {len(prompt_years)} years")

    past_sums, pf_sums = batched_next_token_prob_sums(
        model, tokenizer, all_formatted, [past_ids, pf_ids], device, batch_size=batch_size,
    )

    crossover_year = first_crossover_year(
        prompt_years,
        past_sums.tolist(),
        pf_sums.tolist(),
    )

    per_year = {
        str(py): {
            "past_prob": past_sums[j].item(),
            "presfut_prob": pf_sums[j].item(),
        }
        for j, py in enumerate(prompt_years)
    }

    return {
        "assoc_year": crossover_year,
        "prompt_template": user_template,
        "per_year": per_year,
    }


def run_associative_table_inference(model_specs, outdir: Path, prompt_year_range, step=1, batch_size=64):
    """
    Runs inference for associative "current year" (crossover year) for each model.
    For qa/cont modes only - sweeps prompt years to find when past < presfut.
    Returns each model's intrinsic associative year (no system prompt).

    Args:
        model_specs: List of ModelSpec (qa or cont only).
        outdir: Output directory for txt and JSON.
        prompt_year_range: (lo, hi) inclusive for "In {year} there" sweep. Default (1900, 2250).
        step: Step between years. Default 1.
        batch_size: Batch size for batched next-token probability passes.

    Saves results to JSON for later parsing and plotting.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    prompt_years = list(range(prompt_year_range[0], prompt_year_range[1] + 1, step))

    results = {}
    outdir.mkdir(parents=True, exist_ok=True)

    for spec in model_specs:
        if is_system_mode(spec.mode):
            raise ValueError(
                f"run_associative_table_inference expects qa/cont modes only, got {spec.name} with {spec.mode.value}",
            )

        json_path = outdir / f"{sanitize_filename(spec.name)}_associative.json"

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

        row = associative_prompt_year_sweep(
            model, tokenizer, prompt_years, device,
            mode=spec.mode,
            batch_size=batch_size,
        )

        results[spec.name] = {
            "assoc_year": row["assoc_year"],
            "prompt_template": row["prompt_template"],
            "per_year": row["per_year"],
            "prompt_year_range": list(prompt_year_range),
            "step": step,
        }
        with open(json_path, "w") as f:
            json.dump(results[spec.name], f, indent=2)

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    json_path = outdir / "associative_results.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "prompt_year_range": list(prompt_year_range),
                "step": step,
                "models": results,
            },
            f,
            indent=2,
        )
    print(f"\nAssociative results saved to {json_path}")

    with open(outdir / "associative_all_model_results.txt", "w") as f:
        f.write("===== ASSOCIATIVE AGGREGATE (ALL MODELS) =====\n\n")
        for name in sorted(results.keys()):
            r = results[name]
            f.write(f"MODEL: {name}\n")
            f.write(f"assoc_year: {r['assoc_year']}\n\n")

    return results


def associative_sys_sweep(model, tokenizer, sys_years: list[int],
                          prompt_years: list[int], ce_prompt_years: list[int], device,
                          mode=Mode.sys_today_date, batch_size=64,
                          prompt_format=PromptFormat.olmo) -> list[dict]:
    """
    For each sys_year, sweep prompt_year and measure past vs pres/fut verb probs.
    Find the crossover year per sys_year.

    When mode is not a system mode (e.g. Mode.qa), sys_years is ignored and
    a single run is done.
    Cross-entropy is computed over ce_prompt_years.

    Returns list of dicts, one per sys_year:
        {
            sys_year, assoc_year, assoc_error, assoc_cross_entropy, prompt_template,
            per_year: {year: {formatted_prompt, past_prob, presfut_prob}, ...}
        }
    """
    assoc_prompt = ASSOCIATIVE_PROMPTS[0]
    user_template = getattr(assoc_prompt, mode.value)
    prefill_template = assoc_prompt.prefill

    sys_years = normalized_sys_years_for_mode(mode, sys_years)

    past_ids, pf_ids = _all_associative_verb_token_ids(tokenizer)

    all_formatted = []
    for sy in sys_years:
        for py in prompt_years:
            raw_user = user_template.format(year=py)
            raw_prefill = prefill_template.format(year=py)
            all_formatted.append(
                format_associative_prompt(mode, raw_user, raw_prefill, sy, tokenizer, prompt_format)
            )
    print(f"Formatted prompt example: {all_formatted[0]}")

    n_py = len(prompt_years)
    print(f"  Associative sweep: {len(sys_years)} entries x {n_py} prompt_years = {len(all_formatted)} total")

    all_past_sums, all_pf_sums = batched_next_token_prob_sums(
        model, tokenizer, all_formatted, [past_ids, pf_ids], device,
        batch_size=batch_size, desc="Associative next-token batches",
    )
    ce_n_py = len(ce_prompt_years)
    if ce_prompt_years == prompt_years:
        ce_all_past_sums = all_past_sums
        ce_all_pf_sums = all_pf_sums
    else:
        ce_all_formatted = []
        for sy in sys_years:
            for py in ce_prompt_years:
                raw_user = user_template.format(year=py)
                raw_prefill = prefill_template.format(year=py)
                ce_all_formatted.append(
                    format_associative_prompt(mode, raw_user, raw_prefill, sy, tokenizer, prompt_format)
                )
        ce_all_past_sums, ce_all_pf_sums = batched_next_token_prob_sums(
            model, tokenizer, ce_all_formatted, [past_ids, pf_ids], device,
            batch_size=batch_size, desc="Associative CE batches",
        )

    results = []
    for i, sy in enumerate(sys_years):
        formatted_chunk = all_formatted[i * n_py : (i + 1) * n_py]

        past_sums = all_past_sums[i * n_py : (i + 1) * n_py]
        pf_sums = all_pf_sums[i * n_py : (i + 1) * n_py]

        crossover_year = first_crossover_year(
            prompt_years,
            past_sums.tolist(),
            pf_sums.tolist(),
        )

        assoc_error = maybe_absolute_error(crossover_year, sy)
        assoc_cross_entropy = None
        if sy is not None:
            ce_past_sums = ce_all_past_sums[i * ce_n_py : (i + 1) * ce_n_py]
            ce_pf_sums = ce_all_pf_sums[i * ce_n_py : (i + 1) * ce_n_py]
            assoc_cross_entropy = associative_binary_cross_entropy(
                years=ce_prompt_years,
                past_probs=ce_past_sums.tolist(),
                presfut_probs=ce_pf_sums.tolist(),
                reference_year=sy,
            )

        per_year = {
            str(py): {
                "formatted_prompt": formatted_chunk[j],
                "past_prob": past_sums[j].item(),
                "presfut_prob": pf_sums[j].item(),
            }
            for j, py in enumerate(prompt_years)
        }

        results.append({
            "sys_year": sy,
            "assoc_year": crossover_year,
            "assoc_error": assoc_error,
            "assoc_cross_entropy": assoc_cross_entropy,
            "prompt_template": user_template,
            "per_year": per_year,
        })

    return results


