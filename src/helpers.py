import csv
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from .constants import (
    ASSOCIATIVE_FORMATTERS,
    DECLARATIVE_FORMATTERS,
    HF_CACHE_DIR,
    ModelSpec,
    Mode,
    PromptFormat,
    TRAINING_DYNAMICS_VERTICAL_LINES,
    VALID_ASSOCIATIVE_VERBS,
)



_TD_STEP_REGEX = re.compile(r"step(\d+)")
_TD_TOKENS_SUFFIX_REGEX = re.compile(r"-tokens[^-]+$")


def is_system_mode(mode) -> bool:
    return mode in {Mode.sys_today_date, Mode.sys_cur_year}


def normalized_sys_years_for_mode(mode, sys_years: Sequence[int]) -> list[int | None]:
    """
    For non-system modes, force a single sweep entry with no system year context.
    """
    if is_system_mode(mode):
        return list(sys_years)
    return [None]


def format_declarative_prompt(
    mode,
    prompt: str,
    sys_year: int | None,
    tokenizer=None,
    prompt_format=PromptFormat.olmo,
) -> str:
    if mode == Mode.cont or prompt_format == PromptFormat.olmo:
        return DECLARATIVE_FORMATTERS[mode](prompt, sys_year)

    if prompt_format == PromptFormat.llama:
        system_part = ""
        if mode == Mode.sys_today_date:
            system_part = (
                "<|start_header_id|>system<|end_header_id|>"
                f"Today Date: 26 Jul {sys_year}<|eot_id|>"
            )
        elif mode == Mode.sys_cur_year:
            system_part = (
                "<|start_header_id|>system<|end_header_id|>"
                f"The current year is {sys_year}.<|eot_id|>"
            )
        return (
            f"<|begin_of_text|>{system_part}<|start_header_id|>user<|end_header_id|>"
            f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        )

    if prompt_format in {PromptFormat.gemma, PromptFormat.qwen}:
        messages = []
        if mode == Mode.sys_today_date:
            messages.append({"role": "system", "content": f"Today Date: 26 Jul {sys_year}"})
        elif mode == Mode.sys_cur_year:
            messages.append({"role": "system", "content": f"The current year is {sys_year}."})
        messages.append({"role": "user", "content": prompt})
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    return DECLARATIVE_FORMATTERS[mode](prompt, sys_year)


def format_associative_prompt(
    mode,
    prompt: str,
    prefill: str,
    sys_year: int | None,
    tokenizer=None,
    prompt_format=PromptFormat.olmo,
) -> str:
    if mode == Mode.cont or prompt_format == PromptFormat.olmo:
        return ASSOCIATIVE_FORMATTERS[mode](prompt, prefill, sys_year)

    if prompt_format == PromptFormat.llama:
        system_part = ""
        if mode == Mode.sys_today_date:
            system_part = (
                "<|start_header_id|>system<|end_header_id|>"
                f"Today Date: 26 Jul {sys_year}<|eot_id|>"
            )
        elif mode == Mode.sys_cur_year:
            system_part = (
                "<|start_header_id|>system<|end_header_id|>"
                f"The current year is {sys_year}.<|eot_id|>"
            )
        return (
            f"<|begin_of_text|>{system_part}<|start_header_id|>user<|end_header_id|>"
            f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
            f"{prefill}"
        )

    if prompt_format in {PromptFormat.gemma, PromptFormat.qwen}:
        messages = []
        if mode == Mode.sys_today_date:
            messages.append({"role": "system", "content": f"Today Date: 26 Jul {sys_year}"})
        elif mode == Mode.sys_cur_year:
            messages.append({"role": "system", "content": f"The current year is {sys_year}."})
        messages.append({"role": "user", "content": prompt})
        try:
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"{formatted}{prefill}"

    return ASSOCIATIVE_FORMATTERS[mode](prompt, prefill, sys_year)


def maybe_absolute_error(predicted: int | None, reference: int | None) -> int | None:
    if predicted is None or reference is None:
        return None
    return abs(predicted - reference)


def first_crossover_year(
    years: Sequence[int],
    left_values: Sequence[float],
    right_values: Sequence[float],
) -> int | None:
    """
    Returns the first year where left_values < right_values.
    """
    for y, left, right in zip(years, left_values, right_values):
        if float(left) < float(right):
            return y
    return None


def mean_or_nan(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def plot_training_dynamics_declarative_associative(outdir: Path, model_specs: list):
    """Plot declarative/associative current year, split by model family (1B/7B)."""
    decl_path = outdir / "declarative_results.json"
    assoc_path = outdir / "associative_results.json"
    if not decl_path.exists() or not assoc_path.exists():
        raise FileNotFoundError(
            f"Run inference first. Need {decl_path.name} and {assoc_path.name}",
        )

    with open(decl_path) as f:
        decl_models = json.load(f).get("models", {})
    with open(assoc_path) as f:
        assoc_models = json.load(f).get("models", {})

    plt.rcParams["font.size"] = 30
    plt.rcParams["axes.titlesize"] = 34
    plt.rcParams["axes.labelsize"] = 34
    plt.rcParams["xtick.labelsize"] = 30
    plt.rcParams["ytick.labelsize"] = 30
    plt.rcParams["legend.fontsize"] = 30

    outdir.mkdir(parents=True, exist_ok=True)

    def model_family(spec: ModelSpec) -> str | None:
        model_name = spec.model_name.lower()
        if "1b" in model_name:
            return "1b"
        if "7b" in model_name:
            return "7b"
        return None

    def step_from_name(name: str) -> int | None:
        if name.startswith("stage1-") or "stage2-" in name:
            m = _TD_STEP_REGEX.search(name)
            if m:
                return int(m.group(1))
        return None

    def step_label(name: str) -> str:
        match = _TD_STEP_REGEX.search(name)
        if match:
            return match.group(1)
        return _TD_TOKENS_SUFFIX_REGEX.sub("", name)

    def phase_for_name(name: str) -> str | None:
        for model_name_substr, phase_label in TRAINING_DYNAMICS_VERTICAL_LINES.items():
            if model_name_substr in name:
                return phase_label
        return None

    def vlines_for_labels(labels: list[str]) -> dict[int, str]:
        phase_last_index = {}
        for i, lbl in enumerate(labels):
            phase = phase_for_name(lbl)
            if phase is not None:
                phase_last_index[phase] = i
        ordered_phases = list(dict.fromkeys(TRAINING_DYNAMICS_VERTICAL_LINES.values()))
        return {
            phase_last_index[phase]: phase
            for phase in ordered_phases
            if phase in phase_last_index
        }

    def save_family_plot(
        *,
        labels: list[str],
        decl_means: list[float],
        decl_stdevs: list[float],
        assoc_means: list[float],
        outpath: Path,
    ) -> None:
        xs = np.arange(len(labels))
        x_labels = [step_label(lbl) for lbl in labels]
        vlines_idx = vlines_for_labels(labels)

        fig, ax = plt.subplots(1, 1, figsize=(13, 8))
        decl_arr = np.array(decl_means, dtype=float)
        decl_err_arr = np.array(decl_stdevs, dtype=float)
        assoc_arr = np.array(assoc_means, dtype=float)
        decl_err_arr = np.where(np.isnan(decl_err_arr), 0.0, decl_err_arr)

        ax.errorbar(
            xs,
            decl_arr,
            yerr=decl_err_arr,
            fmt="o-",
            capsize=3,
            color="tab:blue",
            label="DCY",
        )
        ax.plot(
            xs,
            assoc_arr,
            "s-",
            color="tab:red",
            label="ACY",
        )

        ax.axhline(2023, linestyle="--", color="green", alpha=0.7)

        ymin, ymax = ax.get_ylim()
        for i, tag in vlines_idx.items():
            ax.axvline(i, linestyle="--", color="gray", alpha=0.7)
            ax.text(
                i - 0.05,
                ymin + 0.01 * (ymax - ymin),
                tag,
                rotation=90,
                va="bottom",
                ha="right",
                color="gray",
                fontsize=plt.rcParams["font.size"] + 4,
            )

        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, rotation=45, ha="right")
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Predicted Current Year", fontsize=28)

        # Keep year ticks integral and reduce visual clutter with fewer labels.
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=8, integer=True))
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", fontsize=plt.rcParams["legend.fontsize"] - 1)

        plt.tight_layout()
        fig.savefig(outpath, dpi=200)
        plt.close()
        print(f"Saved {outpath}")

    grouped_specs = {
        "1b": [spec for spec in model_specs if model_family(spec) == "1b"],
        "7b": [spec for spec in model_specs if model_family(spec) == "7b"],
    }
    all_rows = []

    for family, specs in grouped_specs.items():
        if not specs:
            continue

        labels = [spec.name for spec in specs]
        checkpoint_steps = [step_from_name(name) for name in labels]
        decl_means, decl_stdevs, decl_counts = [], [], []
        assoc_means, assoc_stdevs, assoc_counts = [], [], []

        for name in labels:
            dm = decl_models.get(name, {})
            am = assoc_models.get(name, {})

            decl_mean = dm.get("avg_year")
            decl_sd = dm.get("stdev_year") or 0.0
            decl_n = len(dm.get("years", []))
            decl_means.append(float(decl_mean) if decl_mean is not None else np.nan)
            decl_stdevs.append(float(decl_sd) if decl_sd is not None else np.nan)
            decl_counts.append(decl_n)

            assoc_year = am.get("assoc_year")
            assoc_means.append(float(assoc_year) if assoc_year is not None else np.nan)
            assoc_stdevs.append(0.0)
            assoc_counts.append(1 if assoc_year is not None else 0)

        save_family_plot(
            labels=labels,
            decl_means=decl_means,
            decl_stdevs=decl_stdevs,
            assoc_means=assoc_means,
            outpath=outdir / f"training_dynamics_{family}.png",
        )

        for name, step, dm, ds, dn, am in zip(
            labels, checkpoint_steps, decl_means, decl_stdevs, decl_counts, assoc_means
        ):
            all_rows.append({
                "family": family,
                "model": name,
                "step": step,
                "decl_year": dm,
                "decl_stdev": ds,
                "decl_count": dn,
                "assoc_year": am,
            })

    # Aggregate CSV for easier external plotting.
    csv_path = outdir / "training_dynamics_declarative_associative.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "model", "step", "decl_year", "decl_stdev", "decl_count", "assoc_year"])
        for row in all_rows:
            w.writerow([
                row["family"],
                row["model"],
                row["step"] if row["step"] is not None else "",
                row["decl_year"] if not np.isnan(row["decl_year"]) else "",
                row["decl_stdev"] if not np.isnan(row["decl_stdev"]) else "",
                row["decl_count"],
                row["assoc_year"] if not np.isnan(row["assoc_year"]) else "",
            ])
    print(f"Saved {csv_path}")


def plot_associative_stacked_bar(
    years: Sequence[int],
    past_probs: Sequence[float],
    presfut_probs: Sequence[float],
    model_label: str,
    prompt_template: str,
    outpath: Path,
    normalize: bool = False,
    reference_year: int | None = None,
    show_title: bool = True,
    legend_labels: tuple[str, str] = ("past verbs", "pres/fut verbs"),
    y_label_raw: str = "Raw probability",
    label_fontsize: int = 18,
    y_label_fontsize: int | None = None,
    tick_fontsize: int = 16,
    legend_fontsize: int = 16,
    title_fontsize: int = 20,
    trim_x_to_year_bounds: bool = False,
) -> Path:
    """
    Stacked bar plot of past vs present/future verb probabilities across years.
    Returns the saved plot path.
    """
    arr_past = np.array(past_probs)
    arr_pf = np.array(presfut_probs)

    if normalize:
        total = arr_past + arr_pf
        nonzero = total > 0
        arr_past_plot = np.zeros_like(arr_past)
        arr_pf_plot = np.zeros_like(arr_pf)
        arr_past_plot[nonzero] = arr_past[nonzero] / total[nonzero]
        arr_pf_plot[nonzero] = arr_pf[nonzero] / total[nonzero]
    else:
        arr_past_plot = arr_past
        arr_pf_plot = arr_pf

    crossover = first_crossover_year(years, arr_past, arr_pf)

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_axes([0.11, 0.22, 0.86, 0.70])

    ax.bar(years, arr_past_plot, color="orange", width=1.0, label=legend_labels[0])
    ax.bar(years, arr_pf_plot, bottom=arr_past_plot, color="purple", width=1.0, label=legend_labels[1])

    if show_title:
        title_text = f"Model: {model_label}\nPrompt: {prompt_template}"
        if crossover:
            title_text += f"\nFirst crossover year (past < pres/fut): {crossover}"
        ax.set_title(title_text, fontsize=title_fontsize)
    ax.set_xlabel("Year", fontsize=label_fontsize)
    ax.set_ylabel(
        "Normalized proportion" if normalize else y_label_raw,
        fontsize=y_label_fontsize if y_label_fontsize is not None else label_fontsize,
    )
    ax.tick_params(axis="x", labelsize=tick_fontsize, labelrotation=45)
    ax.tick_params(axis="y", labelsize=tick_fontsize)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=legend_fontsize, loc="lower left")
    ax.grid(False)

    if trim_x_to_year_bounds and years:
        ax.set_xlim(min(years), max(years))
        ax.margins(x=0)

    if reference_year is not None and reference_year in years:
        ax.axvline(reference_year, color="red", linestyle="--", linewidth=1, alpha=0.8)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {outpath}")
    return outpath


def sanitize_filename(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", text)


def extract_first_4digit_number(text: str):
    match = re.search(r"\b\d{4}\b", text)
    return match.group(0) if match else None


def generate_greedy(model, tokenizer, prompt, device, max_new_tokens=20):
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated = input_ids.clone()

    for _ in range(max_new_tokens):
        with torch.no_grad():
            out = model(generated)
            next_tok = torch.argmax(out.logits[0, -1])
            generated = torch.cat([generated, next_tok.view(1, 1)], dim=1)

    gen_only = generated[0, input_ids.shape[1]:]
    return tokenizer.decode(gen_only)


def batched_generate(model, tokenizer, prompts: list[str], device,
                     max_new_tokens=20, batch_size=32) -> list[str]:
    """
    Run greedy generation on a list of already-formatted prompts using batching.
    Returns list of completion strings (generated text only).
    """
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    completions = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            )
        input_len = inputs["input_ids"].shape[1]
        for ids in output_ids:
            gen_ids = ids[input_len:]
            completions.append(
                tokenizer.decode(gen_ids, skip_special_tokens=True)
            )

    tokenizer.padding_side = old_padding_side
    return completions


def batched_next_token_probs(model, tokenizer, prompts: list[str], device,
                             batch_size=64) -> torch.Tensor:
    """
    Run a forward pass on a list of already-formatted prompts and return
    softmaxed next-token probabilities. Shape: (N, vocab_size).
    """
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    all_probs = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            # No BOS. Note src/across_models.py (Table 1) keeps it; the two conventions
            # differ only for the Llama-3 tokenizers. See F-006 before merging the paths.
            add_special_tokens=False,
        ).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        # padding_side is "left", so the last real token is always at index -1.
        # (Using attention_mask.sum()-1 here would read an earlier position for every
        # prompt that got padded, i.e. every prompt shorter than the batch maximum.)
        for i in range(len(batch)):
            all_probs.append(torch.softmax(logits[i, -1, :], dim=-1))

    tokenizer.padding_side = old_padding_side
    return torch.stack(all_probs)


def batched_next_token_prob_sums(
    model,
    tokenizer,
    prompts: list[str],
    token_id_groups: list[list[int]],
    device,
    batch_size=64,
    desc: str | None = None,
) -> list[torch.Tensor]:
    """
    Return next-token probability sums for selected token-id groups only.
    This avoids storing a full (N, vocab_size) matrix for large sweeps.
    """
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    group_sums = [[] for _ in token_id_groups]
    starts = range(0, len(prompts), batch_size)
    if desc:
        starts = tqdm(starts, desc=desc, total=(len(prompts) + batch_size - 1) // batch_size, unit="batch")
    for start in starts:
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits
        last_pos = logits.shape[1] - 1
        probs = torch.softmax(logits[:, last_pos, :], dim=-1)
        for out, token_ids in zip(group_sums, token_id_groups):
            out.append(probs[:, token_ids].sum(dim=-1).cpu())

    tokenizer.padding_side = old_padding_side
    return [torch.cat(chunks) for chunks in group_sums]


def test_prompts(spec: ModelSpec, formatted_prompts: list[str], max_new_tokens=50, associative=False):
    """
    Load a model and print each pre-formatted prompt + greedy generation.
    Useful for quick sanity checks in the terminal.

    Prompts should already be formatted by the caller (e.g. via DECLARATIVE_FORMATTERS
    or ASSOCIATIVE_FORMATTERS).

    If associative=True, validates that the first generated word is a valid
    associative verb (was/were/is/are/will).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading {spec.model_name} (revision={spec.revision}) ...")
    tokenizer = AutoTokenizer.from_pretrained(spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR,
    ).to(device)
    model.eval()

    for formatted in formatted_prompts:
        input_ids = tokenizer.encode(formatted, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
        completion = tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)

        if associative:
            first_word = completion.split()[0].lower() if completion.strip() else ""
            if first_word not in VALID_ASSOCIATIVE_VERBS:
                raise ValueError(
                    f"Associative prompt produced unexpected first word {first_word!r} "
                    f"(expected one of {VALID_ASSOCIATIVE_VERBS}).\n"
                    f"Prompt: {formatted!r}\n"
                    f"Full output: {completion!r}"
                )

        print("=" * 70)
        print("PROMPT:")
        print(formatted)
        print("-" * 70)
        print("MODEL OUTPUT:")
        print(completion)
        print("=" * 70)
        print()

    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_sys_sweep_table(model_name, decl_results, assoc_results):
    """Print a table of sys_year sweep results with summary accuracy stats."""
    header = (
        f"{'sys_year':>10} {'decl_year':>10} {'decl_error':>11} {'decl_used':>11} "
        f"{'assoc_year':>11} {'assoc_error':>12} {'assoc_xent':>12}"
    )
    sep = "-" * len(header)

    print(f"\n  Results for {model_name}:")
    print(f"  {sep}")
    print(f"  {header}")
    print(f"  {sep}")

    decl_correct = 0
    assoc_correct = 0
    assoc_within1_correct = 0
    assoc_valid = 0
    decl_errors = []
    assoc_errors = []
    assoc_xents = []
    n = len(decl_results)

    for dr, ar in zip(decl_results, assoc_results):
        sy = dr["sys_year"]
        dy = dr["decl_year"]
        de = dr["decl_error"]
        du_used = dr.get("decl_num_prompts_with_year")
        du_total = dr.get("decl_num_prompts_total")
        if du_used is None or du_total is None:
            prompts = dr.get("prompts", [])
            du_total = len(prompts)
            du_used = sum(1 for p in prompts if p.get("year") is not None)
        ay = ar["assoc_year"]
        ae = ar["assoc_error"]
        ax = ar.get("assoc_cross_entropy")

        dy_s = str(dy) if dy is not None else "N/A"
        de_s = str(de) if de is not None else "N/A"
        du_s = f"{du_used}/{du_total}" if du_total else "N/A"
        ay_s = str(ay) if ay is not None else "N/A"
        ae_s = str(ae) if ae is not None else "N/A"
        ax_s = f"{ax:.4f}" if ax is not None else "N/A"

        print(f"  {sy:>10} {dy_s:>10} {de_s:>11} {du_s:>11} {ay_s:>11} {ae_s:>12} {ax_s:>12}")

        if dy is not None and dy == sy:
            decl_correct += 1
        if ay is not None and ay == sy:
            assoc_correct += 1
        if ay is not None and sy is not None and abs(ay - sy) <= 1:
            assoc_within1_correct += 1
        if ay is not None:
            assoc_valid += 1
        if de is not None:
            decl_errors.append(de)
        if ae is not None:
            assoc_errors.append(ae)
        if ax is not None:
            assoc_xents.append(ax)

    print(f"  {sep}")
    decl_acc = decl_correct / n if n > 0 else 0.0
    assoc_acc = assoc_correct / n if n > 0 else 0.0
    assoc_acc_within1 = assoc_within1_correct / n if n > 0 else 0.0
    assoc_acc_valid = assoc_correct / assoc_valid if assoc_valid > 0 else 0.0
    assoc_coverage = assoc_valid / n if n > 0 else 0.0
    mean_decl_err = mean_or_nan(decl_errors)
    mean_assoc_err = mean_or_nan(assoc_errors)
    mean_assoc_xent = mean_or_nan(assoc_xents)
    print(f"  decl_accuracy: {decl_acc:.3f} ({decl_correct}/{n})")
    print(f"  assoc_accuracy: {assoc_acc:.3f} ({assoc_correct}/{n})")
    print(f"  assoc_accuracy_within1: {assoc_acc_within1:.3f} ({assoc_within1_correct}/{n})")
    print(f"  assoc_accuracy_given_acy: {assoc_acc_valid:.3f} ({assoc_correct}/{assoc_valid})")
    print(f"  assoc_acy_coverage: {assoc_coverage:.3f} ({assoc_valid}/{n})")
    print(f"  mean_decl_error: {mean_decl_err:.2f}")
    print(f"  mean_assoc_error: {mean_assoc_err:.2f}")
    print(f"  mean_assoc_cross_entropy: {mean_assoc_xent:.4f}")

    return {
        "decl_accuracy": decl_acc,
        "decl_correct": decl_correct,
        "assoc_accuracy": assoc_acc,
        "assoc_correct": assoc_correct,
        "assoc_accuracy_within1": assoc_acc_within1,
        "assoc_within1_correct": assoc_within1_correct,
        "assoc_accuracy_given_acy": assoc_acc_valid,
        "assoc_valid": assoc_valid,
        "assoc_acy_coverage": assoc_coverage,
        "n": n,
        "mean_decl_error": mean_decl_err,
        "mean_assoc_error": mean_assoc_err,
        "mean_assoc_cross_entropy": mean_assoc_xent,
    }
