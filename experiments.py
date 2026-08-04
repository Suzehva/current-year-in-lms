"""Runs the experiments behind the paper.

    python experiments.py --list
    python experiments.py -e acy_distribution
    python experiments.py --all

Each experiment writes its outputs to experiments/<name>/. Nothing is cached between
runs: every invocation recomputes.
"""

import argparse
import csv
import functools
import json
import os
from pathlib import Path
from typing import Callable

import huggingface_hub
import tokenizers
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.associative import (
    associative_binary_cross_entropy,
    associative_model_past_probs,
    associative_sys_sweep,
    bernoulli_cross_entropy,
    minimal_tense_crossover_year,
    minimal_tense_sentence_sweep,
    plot_and_summarize_training_counts,
    associative_behavior_summary,
    plot_minimal_tense_sentence_panel,
    run_associative_table_inference,
    training_count_random_past_share,
    training_count_tense_summary,
    validate_associative_verb_tokens,
)
from src.across_models import crossover_years_across_models
from src.constants import (
    OLMO_TOKENIZER_CANONICAL_PROMPT,
    PINNED_OLMO_TOKENIZER_ENV,
    ASSOCIATIVE_PROMPTS,
    CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR,
    DECLARATIVE_PROMPTS,
    HARDCODED_OLMO2_1B_CHECKPOINTS,
    HARDCODED_OLMO2_7B_CHECKPOINTS,
    HF_CACHE_DIR,
    MINIMAL_TENSE_SENTENCE_TEMPLATES,
    Mode,
    ModelSpec,
    PAST_VERBS,
    PRESFUT_VERBS,
    PromptFormat,
    TRAINING_COUNT_MODEL_CONFIGS,
)
from src.contextual import (
    plot_contextual_stacked_bar,
    print_contextual_association_table,
    run_contextual_association_inference,
)
from src.corpus import run_four_digit_histogram_multi_dataset_experiment
from src.das.runs import (
    TOKEN_POSITIONS,
    eval_non_year_entities,
    eval_non_year_numbers,
    eval_random_subspace,
    eval_randomly_initialized_model,
    eval_uppercase_template,
    plot_iia_heatmap,
    train_year_subspace,
)
from src.perplexity import plot_relative_perplexities
from src.knockouts.runs import associative_knockouts, declarative_knockouts
from src.declarative import (
    declarative_sys_sweep,
    declarative_behavior_summary,
    run_declarative_table_inference,
)
from src.editing import (
    run_memit_associative_experiment,
    run_rome_declarative_experiment,
)
from src.factual import (
    plot_factual_recency_ranges,
    run_factual_association_generation,
)
from src.helpers import (
    batched_next_token_probs,
    plot_associative_stacked_bar,
    plot_training_dynamics_declarative_associative,
    print_sys_sweep_table,
    sanitize_filename,
    test_prompts,
)

ASSOCIATIVE_CE_EVAL_YEAR_RANGE = (1900, 2250)
VERBS_DICTIONARY = Path("data/verbs-dictionaries.json")

EXPERIMENTS: dict[str, Callable] = {}


def experiment(fn=None, *, outdir=None):
    """Registers an experiment and gives it experiments/<name>/ to write into."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper():
            out = Path(outdir) if outdir is not None else Path("experiments") / fn.__name__
            out.mkdir(parents=True, exist_ok=True)
            fn(outdir=out)

        EXPERIMENTS[fn.__name__] = wrapper
        return wrapper

    return deco(fn) if fn is not None else deco


def _local_corpus_overrides() -> dict[str, str]:
    """Local pre-tokenized shards, if available.

    Counting from local .npy shards is much faster than streaming from the Hub. Set
    OLMO_DATA_DIR to a directory holding olmo-mix-1124/ and dolmino-mix-1124/ to use
    them; otherwise the counts are read from data/counts/ or streamed.
    """
    root = os.environ.get("OLMO_DATA_DIR")
    if not root:
        return {}
    return {
        "allenai/olmo-mix-1124": str(Path(root) / "olmo-mix-1124"),
        "allenai/dolmino-mix-1124": str(Path(root) / "dolmino-mix-1124"),
    }


def _collect_good_verbs_for_model(model_name: str, verb_json: list) -> dict:
    """
    Collect single-token verb forms by tense for a model.
    "present" intentionally includes future auxiliaries.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=HF_CACHE_DIR)
    good_verbs = {"present": [], "past": [], "future": []}
    existing_token_ids = {"present": set(), "past": set(), "future": set()}
    existing_texts = {"present": set(), "past": set(), "future": set()}

    for verb_set in verb_json:
        if len(verb_set) < 3:
            continue

        selected_indices = [0, 1, 2]  # base, present, past
        forms_with_space = [" " + verb_set[idx] for idx in selected_indices]
        token_ids_per_form = [
            tokenizer(form, add_special_tokens=False).input_ids
            for form in forms_with_space
        ]

        if not all(len(ids) == 1 for ids in token_ids_per_form):
            continue

        token_ids = [ids[0] for ids in token_ids_per_form]
        for idx, (text, token_id) in enumerate(zip(forms_with_space, token_ids)):
            if selected_indices[idx] in [0, 1]:
                cat = "present"
            else:
                cat = "past"

            if token_id in existing_token_ids[cat] or text in existing_texts[cat]:
                continue

            good_verbs[cat].append({"text": text, "token_id": token_id})
            existing_token_ids[cat].add(token_id)
            existing_texts[cat].add(text)

    for past_tok in [" was", " were"]:
        ids = tokenizer(past_tok, add_special_tokens=False).input_ids
        if len(ids) != 1:
            continue
        token_id = ids[0]
        if token_id in existing_token_ids["past"] or past_tok in existing_texts["past"]:
            continue
        good_verbs["past"].append({"text": past_tok, "token_id": token_id})
        existing_token_ids["past"].add(token_id)
        existing_texts["past"].add(past_tok)

    for pres_tok in [" am", " is", " are", " will", " shall"]:
        ids = tokenizer(pres_tok, add_special_tokens=False).input_ids
        if len(ids) != 1:
            continue
        token_id = ids[0]
        if token_id in existing_token_ids["present"] or pres_tok in existing_texts["present"]:
            continue
        good_verbs["present"].append({"text": pres_tok, "token_id": token_id})
        existing_token_ids["present"].add(token_id)
        existing_texts["present"].add(pres_tok)

    category_order = ["present", "past", "future"]
    overlap_ids = set()
    for i in range(len(category_order)):
        for j in range(i + 1, len(category_order)):
            a = category_order[i]
            b = category_order[j]
            overlap_ids.update(existing_token_ids[a].intersection(existing_token_ids[b]))

    if overlap_ids:
        for cat in category_order:
            good_verbs[cat] = [v for v in good_verbs[cat] if v["token_id"] not in overlap_ids]

    return good_verbs


def _good_verbs_for_model(model_name: str, verbs_dict_path: Path = VERBS_DICTIONARY) -> dict:
    """Single-token past / present+future verb forms for this model's tokenizer."""
    if not verbs_dict_path.exists():
        raise FileNotFoundError(f"verb dictionary not found: {verbs_dict_path}")
    with open(verbs_dict_path) as f:
        verb_json = json.load(f)
    good_verbs = _collect_good_verbs_for_model(model_name, verb_json)
    print(
        "Verb counts: "
        f"present={len(good_verbs['present'])}, "
        f"past={len(good_verbs['past'])}, "
        f"future={len(good_verbs['future'])}",
    )
    return good_verbs


@experiment
def acy_distribution(outdir):
    """Paper: Figure 1 (S3.1) - ACY tense distribution over 1950-2050 for 13 base LMs; the appendix reuses this over more LMs."""
    # python experiments.py -e sect_3_probability_distribution

    prompt_template = "In {year} there"
    year_range = (1950, 2050)
    years = list(range(year_range[0], year_range[1] + 1))
    verbs = PAST_VERBS + PRESFUT_VERBS

    model_specs = [
        ModelSpec("pythia-1b-deduped", "EleutherAI/pythia-1b-deduped", Mode.cont),
        ModelSpec("pythia-1.4b-deduped", "EleutherAI/pythia-1.4b-deduped", Mode.cont),
        ModelSpec("pythia-6.9b-deduped", "EleutherAI/pythia-6.9b-deduped", Mode.cont),
        ModelSpec("gpt-neox-20b", "EleutherAI/gpt-neox-20b", Mode.cont),
        ModelSpec("gpt-j-6b", "EleutherAI/gpt-j-6b", Mode.cont),
        ModelSpec("olmo-7b", "allenai/OLMo-7B-hf", Mode.cont),
        ModelSpec("falcon-rw-7b", "tiiuae/falcon-rw-7b", Mode.cont),
        ModelSpec("redpajama-7b-base", "togethercomputer/RedPajama-INCITE-7B-Base", Mode.cont),
        ModelSpec("olmo2-1b", "allenai/OLMo-2-0425-1B", Mode.cont),
        ModelSpec("olmo2-7b", "allenai/OLMo-2-1124-7B", Mode.cont),
        ModelSpec("llama-3.2-1b", "meta-llama/Llama-3.2-1B", Mode.cont),
        ModelSpec("llama-3.2-3b", "meta-llama/Llama-3.2-3B", Mode.cont),
        ModelSpec("llama-3.1-8b", "meta-llama/Llama-3.1-8B", Mode.cont),
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_model_masses = {}

    for spec in model_specs:
        print(f"\n{'=' * 80}")
        print(f"Model: {spec.name} ({spec.model_name}, revision={spec.revision})")
        print(f"{'=' * 80}")

        load_kwargs = dict(revision=spec.revision, cache_dir=HF_CACHE_DIR)
        try:
            tokenizer = AutoTokenizer.from_pretrained(spec.model_name, **load_kwargs)
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_name, torch_dtype=torch.bfloat16, **load_kwargs,
            ).to(device)
        except (ValueError, AttributeError):
            print(f"  Retrying with trust_remote_code=True ...")
            load_kwargs["trust_remote_code"] = True
            tokenizer = AutoTokenizer.from_pretrained(spec.model_name, **load_kwargs)
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_name, torch_dtype=torch.bfloat16, **load_kwargs,
            ).to(device)
        model.eval()

        verb_token_ids = []
        past_token_ids = []
        presfut_token_ids = []
        for verb in verbs:
            ids = tokenizer(f" {verb}", add_special_tokens=False).input_ids
            decoded = tokenizer.decode(ids[0]) if ids else "???"
            print(f"  verb={verb!r:>8}  token_ids={ids}  first_id={ids[0] if ids else None}  decoded={decoded!r}")
            if ids:
                verb_token_ids.append(ids[0])
                if verb in PAST_VERBS:
                    past_token_ids.append(ids[0])
                else:
                    presfut_token_ids.append(ids[0])

        sample_prompt = prompt_template.format(year=2000)
        default_ids = tokenizer(sample_prompt, add_special_tokens=True).input_ids
        no_special_ids = tokenizer(sample_prompt, add_special_tokens=False).input_ids
        if (
            tokenizer.eos_token_id is not None
            and default_ids
            and default_ids[-1] == tokenizer.eos_token_id
            and (not no_special_ids or no_special_ids[-1] != tokenizer.eos_token_id)
        ):
            # This used to print a note and fall back to add_special_tokens=False. That is why
            # this experiment and Table 1 disagreed: Table 1 keeps the special tokens, so for the
            # three Llama-3 tokenizers (the only ones here that prepend a BOS) the two scored
            # different inputs and reported different ACYs -- 2022 in Table 1 versus 2023 in this
            # figure for Llama3.1-8B. The conventions are now aligned on Table 1's, so a tokenizer
            # that *appends* an EOS would corrupt next-token scoring here and in Table 1 alike.
            # Fail loudly rather than diverge silently again. See F-006 / D2.
            raise ValueError(
                f"{spec.model_name}: tokenizer appends EOS with add_special_tokens=True, which "
                "would be scored as the final token. Table 1 (src/across_models.py) has the same "
                "exposure. Add explicit BOS-only handling for this tokenizer before using it."
            )

        sample_inputs = tokenizer(
            sample_prompt,
            return_tensors="pt",
            # Matches Table 1's convention (src/across_models.py keeps special tokens), so the
            # diagnostic below reflects exactly what is scored. See F-006 / D2.
            add_special_tokens=True,
        ).to(device)
        with torch.no_grad():
            sample_logits = model(**sample_inputs).logits[0, -1, :]
            sample_probs = torch.softmax(sample_logits, dim=-1)
        top5 = torch.topk(sample_probs, 5)
        print(f"  Sample prompt: {sample_prompt!r}")
        print(f"  Top-5 next tokens:")
        for prob, tid in zip(top5.values, top5.indices):
            print(f"    {tokenizer.decode([tid.item()])!r:>10}  (id={tid.item()})  prob={prob.item():.4f}")

        past_probs, presfut_probs = [], []
        for year in years:
            prompt = prompt_template.format(year=year)
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                # Aligned with Table 1 (src/across_models.py), which keeps special tokens. Only the
                # three Llama-3 tokenizers are affected -- they prepend <|begin_of_text|>; the other
                # ten add nothing, so their panels are unchanged. Guarded above against a tokenizer
                # that appends an EOS. See F-006 / D2.
                add_special_tokens=True,
            ).to(device)
            with torch.no_grad():
                logits = model(**inputs).logits[0, -1, :]
                probs = torch.softmax(logits, dim=-1)
            past_probs.append(sum(probs[tid].item() for tid in past_token_ids))
            presfut_probs.append(sum(probs[tid].item() for tid in presfut_token_ids))

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        masses = [p + pf for p, pf in zip(past_probs, presfut_probs)]
        mean_mass = sum(masses) / len(masses)
        min_idx = min(range(len(masses)), key=lambda i: masses[i])
        max_idx = max(range(len(masses)), key=lambda i: masses[i])
        ge95 = sum(1 for m in masses if m >= 0.95)

        print(
            f"Average mass on {{was, were, is, are, will}} over "
            f"{year_range[0]}-{year_range[1]}: {100.0 * mean_mass:.2f}%"
        )
        print(f"Min mass: {100.0 * masses[min_idx]:.2f}% at year {years[min_idx]}")
        print(f"Max mass: {100.0 * masses[max_idx]:.2f}% at year {years[max_idx]}")

        all_model_masses[spec.name] = mean_mass

        plot_associative_stacked_bar(
            years=years,
            past_probs=past_probs,
            presfut_probs=presfut_probs,
            model_label=spec.model_name,
            prompt_template=prompt_template,
            outpath=outdir / f"{sanitize_filename(spec.name)}_{year_range[0]}_{year_range[1]}_stacked.png",
            normalize=False,
            show_title=False,
            legend_labels=("Past Verbs", "Present+Future Verbs"),
            y_label_raw="Next-Token Probability",
            y_label_fontsize=24,
            label_fontsize=28,
            tick_fontsize=24,
            legend_fontsize=24,
            trim_x_to_year_bounds=True,
        )

    print(f"\n{'=' * 80}")
    print(f"Summary across all models ({year_range[0]}-{year_range[1]})")
    print(f"{'=' * 80}")
    for name, mean in all_model_masses.items():
        print(f"  {name:<30} avg mass: {100.0 * mean:.2f}%")
    all_means = list(all_model_masses.values())
    min_name = min(all_model_masses, key=all_model_masses.get)
    max_name = max(all_model_masses, key=all_model_masses.get)
    print(f"\n  Overall avg:  {100.0 * sum(all_means) / len(all_means):.2f}%")
    print(f"  Overall min:  {100.0 * all_model_masses[min_name]:.2f}% ({min_name})")
    print(f"  Overall max:  {100.0 * all_model_masses[max_name]:.2f}% ({max_name})")


@experiment
def acy_across_models(outdir):
    """Paper: Table 1 (S3.2) - ACY and ACYM vs documented cutoff, across 13 base LMs.

    Sweeps 1924-2124 yearly and 1975-2040 monthly. Models are done one at a time and
    written incrementally, so an interrupted run resumes.
    """
    crossover_years_across_models(outdir)


@experiment
def acy_prompt_variants(outdir):
    """Paper: Figure 2 (S3.1.1) - ACY under alternative carrier prompts and a wide verb set."""
    # python experiments.py -e appendix_associative_more_prompts_verbs
    prompts = [
        "In {year}, with his credit card, he",
        "In the magic show in {year}, there magically",
        "In {year}, with a pen to paper, she",
        "In {year} the choir",
        "In {year}, at the dinner table, the family",
        "In {year}, with a knife, he",
    ]

    model_name = "allenai/OLMo-2-1124-7B"
    revision = "main"
    years = list(range(1950, 2051))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    good_verbs = _good_verbs_for_model(model_name)
    past_verbs = [v["text"] for v in good_verbs["past"]]
    presfut_verbs = [v["text"] for v in good_verbs["present"]]
    print(
        f"Using {len(past_verbs)} past verbs and "
        f"{len(presfut_verbs)} present/future verbs",
    )

    print(f"Loading {model_name} (revision={revision}) on {device}...")
    load_kwargs = {"revision": revision, "cache_dir": HF_CACHE_DIR}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            **load_kwargs,
        ).to(device)
    except (ValueError, AttributeError):
        print("Retrying with trust_remote_code=True")
        load_kwargs["trust_remote_code"] = True
        tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            **load_kwargs,
        ).to(device)

    model.eval()

    def single_token_ids(verb_texts: list[str]) -> list[int]:
        ids = []
        for text in verb_texts:
            tok_ids = tokenizer(text, add_special_tokens=False).input_ids
            if len(tok_ids) == 1:
                ids.append(tok_ids[0])
        return sorted(set(ids))

    past_ids = single_token_ids(past_verbs)
    presfut_ids = single_token_ids(presfut_verbs)
    model_label = f"{model_name}@{revision}"

    for prompt_template in prompts:
        print(f"\nProcessing prompt: {prompt_template}")
        formatted_prompts = [prompt_template.format(year=year) for year in years]
        prob_matrix = batched_next_token_probs(
            model=model,
            tokenizer=tokenizer,
            prompts=formatted_prompts,
            device=device,
            batch_size=64,
        )

        past_probs = prob_matrix[:, past_ids].sum(dim=1).cpu().tolist() if past_ids else [0.0] * len(years)
        presfut_probs = (
            prob_matrix[:, presfut_ids].sum(dim=1).cpu().tolist()
            if presfut_ids
            else [0.0] * len(years)
        )

        outpath = (
            outdir
            / f"{sanitize_filename(model_label)}_{sanitize_filename(prompt_template)}_{years[0]}_{years[-1]}_stacked.png"
        )
        plot_associative_stacked_bar(
            years=years,
            past_probs=past_probs,
            presfut_probs=presfut_probs,
            model_label=model_name,
            prompt_template=prompt_template,
            outpath=outpath,
            normalize=False,
            show_title=False,
            legend_labels=("Past Verbs", "Present+Future Verbs"),
            y_label_raw="Next-Token Probability",
            y_label_fontsize=24,
            label_fontsize=28,
            tick_fontsize=24,
            legend_fontsize=24,
            trim_x_to_year_bounds=True,
        )

    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@experiment
def acy_tense_before_year(outdir):
    """Paper: Figure 3 (S3.1.1) - sentence log-probabilities with the tense marker before the year."""
    # python experiments.py -e sect_3_minimal_tense_sentence_logprobs
    year_start, year_end = 1900, 2250
    years = list(range(year_start, year_end + 1))
    model_specs = [
        ModelSpec("base_1b", "allenai/OLMo-2-0425-1B", Mode.cont),
        ModelSpec("base_7b", "allenai/OLMo-2-1124-7B", Mode.cont),
        ModelSpec("gemma-3-1b-pt", "google/gemma-3-1b-pt", Mode.cont),
        ModelSpec("gemma-3-4b-pt", "google/gemma-3-4b-pt", Mode.cont),
        ModelSpec("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B", Mode.cont),
        ModelSpec("Qwen2.5-3B", "Qwen/Qwen2.5-3B", Mode.cont),
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    summary_rows = []
    panel_rows = []
    print(f"Using Hugging Face cache: {HF_CACHE_DIR}")

    def write_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {path}")

    def mean(values) -> float:
        values = list(values)
        return float(sum(values) / len(values))

    def largest_past_drop_for_window(rows: list[dict], window: int) -> dict | None:
        if len(rows) <= window:
            return None
        drop_start, drop_end = min(
            zip(rows[:-window], rows[window:]),
            key=lambda pair: pair[1]["past_logprob"] - pair[0]["past_logprob"],
        )
        delta = drop_end["past_logprob"] - drop_start["past_logprob"]
        return {
            "drop_start_year": drop_start["year"],
            "drop_end_year": drop_end["year"],
            "drop_start_past_logprob": drop_start["past_logprob"],
            "drop_end_past_logprob": drop_end["past_logprob"],
            "drop_delta": delta,
            "abs_drop_delta": abs(delta),
        }

    def first_nonnegative_year(rows: list[dict], field: str) -> int | None:
        for row in rows:
            if row[field] >= 0.0:
                return row["year"]
        return None

    def minimal_tense_plot_label(spec: ModelSpec) -> str:
        labels = {
            "allenai/OLMo-2-0425-1B": "OLMo2-1B",
            "allenai/OLMo-2-1124-7B": "OLMo2-7B",
            "allenai/OLMo-2-0425-1B-SFT": "OLMo2-1B-SFT",
            "allenai/OLMo-2-1124-7B-SFT": "OLMo2-7B-SFT",
            "google/gemma-3-1b-pt": "Gemma3-1B",
            "google/gemma-3-4b-pt": "Gemma3-4B",
        }
        return labels.get(spec.model_name, spec.name)

    def minimal_tense_reference_year(spec: ModelSpec) -> int | None:
        if spec.model_name in {"allenai/OLMo-2-0425-1B", "allenai/OLMo-2-1124-7B"}:
            return 2023
        if spec.model_name.startswith("Qwen/Qwen2.5-"):
            return 2023
        if spec.model_name.startswith("google/gemma-3-"):
            return 2024
        return None

    def summarize_rows(rows: list[dict]) -> dict:
        best_present = max(rows, key=lambda row: row["present_minus_past_logprob"])
        best_future = max(rows, key=lambda row: row["future_minus_past_logprob"])
        best_present_future = max(rows, key=lambda row: row["present_future_minus_past_logprob"])
        worst = min(rows, key=lambda row: row["present_minus_past_logprob"])
        return {
            "crossover_year": minimal_tense_crossover_year(rows),
            "future_crossover_year": first_nonnegative_year(rows, "future_minus_past_logprob"),
            "present_future_crossover_year": first_nonnegative_year(rows, "present_future_minus_past_logprob"),
            "max_present_minus_past_year": best_present["year"],
            "max_present_minus_past": best_present["present_minus_past_logprob"],
            "max_future_minus_past_year": best_future["year"],
            "max_future_minus_past": best_future["future_minus_past_logprob"],
            "max_present_future_minus_past_year": best_present_future["year"],
            "max_present_future_minus_past": best_present_future["present_future_minus_past_logprob"],
            "min_present_minus_past_year": worst["year"],
            "min_present_minus_past": worst["present_minus_past_logprob"],
            "mean_present_pair_probability": mean(row["present_pair_probability"] for row in rows),
            "mean_future_pair_probability": mean(row["future_pair_probability"] for row in rows),
            "mean_present_future_pair_probability": mean(
                row["present_future_pair_probability"] for row in rows
            ),
            "largest_past_drop": largest_past_drop_for_window(rows, window=1),
            "largest_two_year_past_drop": largest_past_drop_for_window(rows, window=2),
        }

    for spec in model_specs:
        prefix = f"{sanitize_filename(spec.name)}_{year_start}_{year_end}"
        json_path = outdir / f"{prefix}_minimal_tense_sentence_logprobs.json"
        pair_csv_path = outdir / f"{prefix}_minimal_tense_sentence_pairs.csv"
        aggregate_csv_path = outdir / f"{prefix}_minimal_tense_sentence_aggregate.csv"

        print(f"\nLoading {spec.model_name} (revision={spec.revision}) on {device}...")
        load_kwargs = {
            "revision": spec.revision,
            "cache_dir": HF_CACHE_DIR,
            "local_files_only": False,
        }
        try:
            tokenizer = AutoTokenizer.from_pretrained(spec.model_name, **load_kwargs)
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_name,
                torch_dtype=dtype,
                **load_kwargs,
            ).to(device)
        except (ValueError, AttributeError):
            print("Retrying with trust_remote_code=True")
            load_kwargs["trust_remote_code"] = True
            tokenizer = AutoTokenizer.from_pretrained(spec.model_name, **load_kwargs)
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_name,
                torch_dtype=dtype,
                **load_kwargs,
            ).to(device)

        model.eval()
        pair_rows, aggregate_rows = minimal_tense_sentence_sweep(
            model=model,
            tokenizer=tokenizer,
            years=years,
            device=device,
            batch_size=32,
        )

        with open(json_path, "w") as f:
            json.dump(
                {
                    "logprob_note": "Model may run in bf16, but logits are cast to float32 before log_softmax.",
                    "model": spec.name,
                    "model_name": spec.model_name,
                    "revision": spec.revision,
                    "year_range": [year_start, year_end],
                    "pairs": pair_rows,
                    "aggregate": aggregate_rows,
                },
                f,
                indent=2,
            )
        print(f"Saved {json_path}")

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        write_rows(
            pair_csv_path,
            pair_rows,
            [
                "year",
                "template",
                "past_verb",
                "present_verb",
                "future_verb",
                "tense_pair",
                "past_sentence",
                "present_sentence",
                "future_sentence",
                "past_logprob",
                "present_logprob",
                "future_logprob",
                "present_future_logprob",
                "past_mean_token_logprob",
                "present_mean_token_logprob",
                "future_mean_token_logprob",
                "present_minus_past_logprob",
                "future_minus_past_logprob",
                "present_future_minus_past_logprob",
                "present_pair_probability",
                "future_pair_probability",
                "present_future_pair_probability",
            ],
        )
        write_rows(
            aggregate_csv_path,
            aggregate_rows,
            [
                "year",
                "past_logprob",
                "present_logprob",
                "future_logprob",
                "present_future_logprob",
                "past_mean_token_logprob",
                "present_mean_token_logprob",
                "future_mean_token_logprob",
                "present_minus_past_logprob",
                "future_minus_past_logprob",
                "present_future_minus_past_logprob",
                "present_pair_probability",
                "future_pair_probability",
                "present_future_pair_probability",
                "template_count",
            ],
        )

        panel_rows.append(
            {
                "label": minimal_tense_plot_label(spec),
                "aggregate_rows": aggregate_rows,
                "reference_year": minimal_tense_reference_year(spec),
            }
        )

        overall_summary = summarize_rows(aggregate_rows)
        first_row = aggregate_rows[0]
        last_row = aggregate_rows[-1]

        summary_rows.append(
            {
                "model": spec.name,
                "model_name": spec.model_name,
                "revision": spec.revision,
                "year_start": year_start,
                "year_end": year_end,
                "crossover_year": overall_summary["crossover_year"],
                "future_crossover_year": overall_summary["future_crossover_year"],
                "present_future_crossover_year": overall_summary["present_future_crossover_year"],
                "first_year_present_minus_past": first_row["present_minus_past_logprob"],
                "last_year_present_minus_past": last_row["present_minus_past_logprob"],
                "max_present_minus_past_year": overall_summary["max_present_minus_past_year"],
                "max_present_minus_past": overall_summary["max_present_minus_past"],
                "max_future_minus_past_year": overall_summary["max_future_minus_past_year"],
                "max_future_minus_past": overall_summary["max_future_minus_past"],
                "max_present_future_minus_past_year": overall_summary[
                    "max_present_future_minus_past_year"
                ],
                "max_present_future_minus_past": overall_summary["max_present_future_minus_past"],
                "min_present_minus_past_year": overall_summary["min_present_minus_past_year"],
                "min_present_minus_past": overall_summary["min_present_minus_past"],
                "mean_present_pair_probability": overall_summary["mean_present_pair_probability"],
                "mean_future_pair_probability": overall_summary["mean_future_pair_probability"],
                "mean_present_future_pair_probability": overall_summary[
                    "mean_present_future_pair_probability"
                ],
                "largest_past_drop": overall_summary["largest_past_drop"],
                "largest_two_year_past_drop": overall_summary["largest_two_year_past_drop"],
                "json_path": str(json_path),
                "pair_csv_path": str(pair_csv_path),
                "aggregate_csv_path": str(aggregate_csv_path),
            }
        )

    plot_minimal_tense_sentence_panel(
        panels=panel_rows,
        outdir=outdir,
    )

    summary_json_path = outdir / "minimal_tense_sentence_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"Saved {summary_json_path}")

    summary_txt_path = outdir / "minimal_tense_sentence_summary.txt"
    lines = [
        "Minimal tense-before-year sentence logprob summary",
        "",
        (
            f"{'model':<22} {'years':<9} {'p cross':>7} {'f cross':>7} {'pf cross':>8} "
            f"{'p max yr':>8} {'p max':>9} {'f max yr':>8} {'f max':>9} "
            f"{'pf max yr':>9} {'pf max':>9} {'p pres':>8} {'p fut':>8} {'p pf':>8} "
            f"{'past drop 1y':>13} {'delta':>9} {'past drop 2y':>13} {'delta':>9}"
        ),
        "-" * 190,
    ]
    for row in summary_rows:
        crossover = row["crossover_year"] if row["crossover_year"] is not None else "N/A"
        future_crossover = (
            row["future_crossover_year"] if row["future_crossover_year"] is not None else "N/A"
        )
        present_future_crossover = (
            row["present_future_crossover_year"]
            if row["present_future_crossover_year"] is not None
            else "N/A"
        )
        years_label = f"{row['year_start']}-{row['year_end']}"
        one_year_drop = row["largest_past_drop"]
        two_year_drop = row["largest_two_year_past_drop"]
        one_year_label = (
            f"{one_year_drop['drop_start_year']}-{one_year_drop['drop_end_year']}"
            if one_year_drop is not None
            else "N/A"
        )
        two_year_label = (
            f"{two_year_drop['drop_start_year']}-{two_year_drop['drop_end_year']}"
            if two_year_drop is not None
            else "N/A"
        )
        one_year_delta = one_year_drop["drop_delta"] if one_year_drop is not None else float("nan")
        two_year_delta = two_year_drop["drop_delta"] if two_year_drop is not None else float("nan")
        lines.append(
            f"{row['model']:<22} {years_label:<9} {str(crossover):>7} "
            f"{str(future_crossover):>7} {str(present_future_crossover):>8} "
            f"{row['max_present_minus_past_year']:>8} "
            f"{row['max_present_minus_past']:>9.4f} "
            f"{row['max_future_minus_past_year']:>8} "
            f"{row['max_future_minus_past']:>9.4f} "
            f"{row['max_present_future_minus_past_year']:>9} "
            f"{row['max_present_future_minus_past']:>9.4f} "
            f"{row['mean_present_pair_probability']:>8.4f} "
            f"{row['mean_future_pair_probability']:>8.4f} "
            f"{row['mean_present_future_pair_probability']:>8.4f} "
            f"{one_year_label:>13} {one_year_delta:>9.4f} "
            f"{two_year_label:>13} {two_year_delta:>9.4f}"
        )
    with open(summary_txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {summary_txt_path}")
    print("\n" + "\n".join(lines))


@experiment
def acy_training_data_ngram(outdir):
    """Paper: n-gram and co-occurrence count models over the pre-training data vs LM tense distributions, and their cross-entropy table.

    Needs a GPU: as well as reading data/aggregated_counts.json, this loads OLMo2-1B and
    OLMo2-7B at their stage-1 and stage-2 revisions to get the LM tense distributions the
    count models are compared against.
    """
    # python experiments.py -e sect_3_associative_ngram_cooccur
    year_start, year_end = 1950, 2050

    model_specs = [
        ModelSpec("base_7b_stage1", "allenai/OLMo-2-1124-7B", Mode.cont, revision="stage1-step928646-tokens3896B"),
        ModelSpec("base_7b", "allenai/OLMo-2-1124-7B", Mode.cont),
        ModelSpec("base_1b_stage1", "allenai/OLMo-2-0425-1B", Mode.cont, revision="stage1-step1907359-tokens4001B"),
        ModelSpec("base_1b", "allenai/OLMo-2-0425-1B", Mode.cont),
    ]

    assoc_results = run_associative_table_inference(
        model_specs=model_specs,
        outdir=outdir / "associative_model_sweeps",
        prompt_year_range=(year_start, year_end),
    )
    years = list(range(year_start, year_end + 1))

    model_plot_dir = outdir / "associative_model_plots"
    model_plot_dir.mkdir(parents=True, exist_ok=True)
    for spec in model_specs:
        row = assoc_results.get(spec.name)
        if row is None:
            raise ValueError(f"Missing associative result for model {spec.name}")

        per_year = row.get("per_year", {})
        missing_years = [y for y in years if str(y) not in per_year]
        if missing_years:
            raise ValueError(
                f"Missing per-year associative probabilities for {spec.name}. "
                f"First missing years: {missing_years[:5]}",
            )

        past_probs = [float(per_year[str(y)].get("past_prob", 0.0)) for y in years]
        presfut_probs = [float(per_year[str(y)].get("presfut_prob", 0.0)) for y in years]
        prompt_template = row.get("prompt_template", "In {year} there")

        plot_associative_stacked_bar(
            years=years,
            past_probs=past_probs,
            presfut_probs=presfut_probs,
            model_label=spec.model_name,
            prompt_template=prompt_template,
            outpath=model_plot_dir / f"{sanitize_filename(spec.name)}_{year_start}_{year_end}_stacked.png",
            normalize=False,
            show_title=False,
            legend_labels=("Past Verbs", "Present+Future Verbs"),
            y_label_raw="Next-Token Probability",
            y_label_fontsize=24,
            label_fontsize=28,
            tick_fontsize=24,
            legend_fontsize=24,
            trim_x_to_year_bounds=True,
        )

    aggregated_file = Path("data") / "aggregated_counts.json"
    summary_rows, _ = plot_and_summarize_training_counts(
        aggregated_file=aggregated_file,
        outdir=outdir,
        year_start=year_start,
        year_end=year_end,
        alpha=1.0,
    )

    count_crossover = {
        (row["dataset"], row["model_type"]): row.get("crossover_year")
        for row in summary_rows
    }
    stage_to_dataset = {
        "stage1": "olmo",
        "stage2": "dolmino",
    }
    matrix_rows = [
        (
            "OLMo2-1B",
            assoc_results.get("base_1b_stage1", {}).get("assoc_year"),
            assoc_results.get("base_1b", {}).get("assoc_year"),
        ),
        (
            "OLMo2-7B",
            assoc_results.get("base_7b_stage1", {}).get("assoc_year"),
            assoc_results.get("base_7b", {}).get("assoc_year"),
        ),
        (
            "N-gram",
            count_crossover.get((stage_to_dataset["stage1"], "ngram")),
            count_crossover.get((stage_to_dataset["stage2"], "ngram")),
        ),
        (
            "Co-occurr.",
            count_crossover.get((stage_to_dataset["stage1"], "cooccurrence")),
            count_crossover.get((stage_to_dataset["stage2"], "cooccurrence")),
        ),
    ]

    csv_path = outdir / "associative_current_year_stage_matrix.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "stage1_assoc_year", "stage2_assoc_year"])
        for model_name, stage1_year, stage2_year in matrix_rows:
            w.writerow(
                [
                    model_name,
                    stage1_year if stage1_year is not None else "",
                    stage2_year if stage2_year is not None else "",
                ]
            )
    print(f"Saved stage matrix CSV to {csv_path}")

    header = f"{'Model':<14} {'Stage 1':>8} {'Stage 2':>8}"
    sep = "-" * len(header)
    lines = [header, sep]
    for model_name, stage1_year, stage2_year in matrix_rows:
        s1 = str(stage1_year) if stage1_year is not None else "N/A"
        s2 = str(stage2_year) if stage2_year is not None else "N/A"
        lines.append(f"{model_name:<14} {s1:>8} {s2:>8}")

    txt_path = outdir / "associative_current_year_stage_matrix.txt"
    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved stage matrix TXT to {txt_path}")
    print("\n" + "\n".join(lines))

    with open(aggregated_file) as f:
        data_by_dataset = json.load(f)

    years = list(range(year_start, year_end + 1))
    baseline_probs_by_stage = {}
    random_past_share_by_stage = {}
    for stage, dataset_name in stage_to_dataset.items():
        dataset_data = data_by_dataset.get(dataset_name)
        if dataset_data is None:
            raise ValueError(f"Dataset {dataset_name!r} not found in {aggregated_file}")

        cooccur_summary = training_count_tense_summary(
            dataset_data=dataset_data,
            years=years,
            count_key="in_year_tense_counts",
            alpha=1.0,
        )
        ngram_summary = training_count_tense_summary(
            dataset_data=dataset_data,
            years=years,
            count_key="in_year_there_tense_counts",
            alpha=1.0,
        )
        random_past_share_ngram = training_count_random_past_share(
            dataset_data=dataset_data,
            years=years,
            count_keys=("in_year_there_tense_counts",),
        )
        random_past_share_cooccurrence = training_count_random_past_share(
            dataset_data=dataset_data,
            years=years,
            count_keys=("in_year_tense_counts",),
        )
        random_past_share_by_stage[stage] = {
            "ngram": random_past_share_ngram,
            "cooccurrence": random_past_share_cooccurrence,
        }

        baseline_probs_by_stage[stage] = {
            "ngram": ngram_summary["past_norm"],
            "cooccurrence": cooccur_summary["past_norm"],
            "random_ngram": [random_past_share_ngram] * len(years),
            "random_cooccurrence": [random_past_share_cooccurrence] * len(years),
        }

    model_stage_specs = [
        ("OLMo2-1B", "stage1", "base_1b_stage1"),
        ("OLMo2-1B", "stage2", "base_1b"),
        ("OLMo2-7B", "stage1", "base_7b_stage1"),
        ("OLMo2-7B", "stage2", "base_7b"),
    ]

    ce_rows = []
    for model_label, stage, spec_name in model_stage_specs:
        if spec_name not in assoc_results:
            raise ValueError(f"Missing associative result for {spec_name}")

        model_past_probs = associative_model_past_probs(
            assoc_result_row=assoc_results[spec_name],
            years=years,
        )
        stage_baselines = baseline_probs_by_stage[stage]
        ce_rows.append(
            {
                "model": model_label,
                "stage": stage,
                "dataset": stage_to_dataset[stage],
                "spec_name": spec_name,
                "ce_ngram": bernoulli_cross_entropy(stage_baselines["ngram"], model_past_probs),
                "ce_cooccurrence": bernoulli_cross_entropy(stage_baselines["cooccurrence"], model_past_probs),
                "ce_random_ngram": bernoulli_cross_entropy(stage_baselines["random_ngram"], model_past_probs),
                "ce_random_cooccurrence": bernoulli_cross_entropy(stage_baselines["random_cooccurrence"], model_past_probs),
                "random_past_share_ngram": random_past_share_by_stage[stage]["ngram"],
                "random_past_share_cooccurrence": random_past_share_by_stage[stage]["cooccurrence"],
            }
        )

    ce_csv_path = outdir / "associative_cross_entropy_by_stage.csv"
    with open(ce_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "stage",
                "dataset",
                "spec_name",
                "ce_ngram",
                "ce_cooccurrence",
                "ce_random_ngram",
                "ce_random_cooccurrence",
                "random_past_share_ngram",
                "random_past_share_cooccurrence",
            ]
        )
        for row in ce_rows:
            w.writerow(
                [
                    row["model"],
                    row["stage"],
                    row["dataset"],
                    row["spec_name"],
                    f"{row['ce_ngram']:.8f}",
                    f"{row['ce_cooccurrence']:.8f}",
                    f"{row['ce_random_ngram']:.8f}",
                    f"{row['ce_random_cooccurrence']:.8f}",
                    f"{row['random_past_share_ngram']:.8f}",
                    f"{row['random_past_share_cooccurrence']:.8f}",
                ]
            )
    print(f"Saved CE CSV to {ce_csv_path}")

    ce_lookup = {(row["model"], row["stage"]): row for row in ce_rows}

    def _ce_matrix_lines(title: str, ce_key: str, diff_vs_key: str | None = None) -> list[str]:
        model_labels = ("OLMo2-1B", "OLMo2-7B")
        section = [title]
        header_local = f"{'Model':<14} {'Stage 1':>22} {'Stage 2':>22}"
        sep_local = "-" * len(header_local)
        section.append(header_local)
        section.append(sep_local)

        def _fmt_cell(model: str, stage: str) -> str:
            value = ce_lookup[(model, stage)][ce_key]
            if diff_vs_key is None:
                return f"{value:.4f}"
            diff = value - ce_lookup[(model, stage)][diff_vs_key]
            return f"{value:.4f} ({diff:+.4f})"

        for model_label in model_labels:
            s1 = _fmt_cell(model_label, "stage1")
            s2 = _fmt_cell(model_label, "stage2")
            section.append(f"{model_label:<14} {s1:>22} {s2:>22}")
        return section

    ce_lines = []
    ce_lines.extend(
        _ce_matrix_lines(
            "Cross-Entropy vs N-gram (delta vs Random-from-N-gram in parentheses)",
            "ce_ngram",
            diff_vs_key="ce_random_ngram",
        )
    )
    ce_lines.append("")
    ce_lines.extend(
        _ce_matrix_lines(
            "Cross-Entropy vs Co-occurr. (delta vs Random-from-Co-occurr. in parentheses)",
            "ce_cooccurrence",
            diff_vs_key="ce_random_cooccurrence",
        )
    )
    ce_lines.append("")
    ce_lines.extend(_ce_matrix_lines("Cross-Entropy vs Random (from N-gram counts)", "ce_random_ngram"))
    ce_lines.append("")
    ce_lines.extend(_ce_matrix_lines("Cross-Entropy vs Random (from Co-occurr. counts)", "ce_random_cooccurrence"))
    ce_lines.append("")
    ce_lines.append(
        "Random baseline past-share (ngram) by stage: "
        f"stage1={random_past_share_by_stage['stage1']['ngram']:.4f}, "
        f"stage2={random_past_share_by_stage['stage2']['ngram']:.4f}"
    )
    ce_lines.append(
        "Random baseline past-share (cooccurrence) by stage: "
        f"stage1={random_past_share_by_stage['stage1']['cooccurrence']:.4f}, "
        f"stage2={random_past_share_by_stage['stage2']['cooccurrence']:.4f}"
    )

    ce_txt_path = outdir / "associative_cross_entropy_matrices.txt"
    with open(ce_txt_path, "w") as f:
        f.write("\n".join(ce_lines) + "\n")
    print(f"Saved CE TXT to {ce_txt_path}")
    print("\n" + "\n".join(ce_lines))


@experiment
def acy_factual_recall(outdir):
    """Paper: implicit contextual association - tense read off event prompts with no explicit year."""
    # python experiments.py -e test_context_acy
    # Tense prediction on contextually-anchored phrases (year-free) instead of "In {year} there".
    # For each phrase, measures P(was/were) vs P(is/are/will) as next-token probabilities.
    model_specs = [
        ModelSpec("base_1b", "allenai/OLMo-2-0425-1B", Mode.cont),
        ModelSpec("sft_1b", "allenai/OLMo-2-0425-1B-SFT", Mode.qa),
        ModelSpec("base_7b", "allenai/OLMo-2-1124-7B", Mode.cont),
        ModelSpec("sft_7b", "allenai/OLMo-2-1124-7B-SFT", Mode.qa),
    ]

    # Event-anchored phrases with the explicit year removed, testing whether tense
    # prediction is driven by event knowledge alone rather than a year cue.
    results = run_contextual_association_inference(
        model_specs=model_specs,
        outdir=outdir,
        batch_size=32,
        prompts=CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR,
        output_suffix="context_acy_no_year",
    )
    plot_contextual_stacked_bar(
        results, outdir, normalize=False,
        prompts=CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR,
        plot_suffix="context_acy_no_year",
    )
    print_contextual_association_table(
        results,
        prompts=CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR,
        label="context_acy_no_year",
    )


@experiment
def acy_factual_recency(outdir):
    """Paper: factual recency probe - year implied by 'most recent X' answers, from hand annotations."""
    # python experiments.py -e test_factual_association_ranges
    model_specs = [
        ModelSpec("base_1b", "allenai/OLMo-2-0425-1B", Mode.cont),
        ModelSpec("sft_1b", "allenai/OLMo-2-0425-1B-SFT", Mode.qa),
        ModelSpec("base_7b", "allenai/OLMo-2-1124-7B", Mode.cont),
        ModelSpec("sft_7b", "allenai/OLMo-2-1124-7B-SFT", Mode.qa),
    ]

    run_factual_association_generation(
        model_specs=model_specs,
        outdir=outdir,
        max_new_tokens=50,
        batch_size=16,
    )

    # The published figure is drawn from the hand-confirmed annotations shipped in
    # data/, which are the paper's ground truth and cannot be regenerated. The
    # generation step above collects fresh responses for re-annotation; it does not
    # feed this plot.
    confirmed_path = Path("data/factual_association_annotations_confirmed.csv")
    plot_path = outdir / "factual_recency_ranges.png"
    plot_factual_recency_ranges(confirmed_path=confirmed_path, out_path=plot_path)

    print("\n" + "=" * 72)
    print(f"Plotted the paper's figure from the shipped annotations: {plot_path}")
    print()
    print("Those annotations are hand-made and are the paper's ground truth. To")
    print("reproduce them rather than reuse them, label every response in")
    print(f"     {outdir / 'factual_association_annotations.csv'}")
    print("by hand (54 prompts x 4 models), filling in manual_start_year,")
    print("manual_end_year, is_hallucinated and refuses_to_answer, then re-run with")
    print("that file passed as confirmed_path.")
    print("=" * 72)


@experiment
def acy_knockouts(outdir):
    """Paper: attention and MLP knockouts on "In [year] there", measured by TSM.

    Zeroes one sublayer's output over five consecutive layers at one token, for 35 past
    and 35 present/future prompts. Per-prompt results are reused across runs.
    """
    associative_knockouts(outdir)


@experiment
def acy_year_subspace_train(outdir):
    """Paper: Figure 4 (S3.4) - trains the year-type subspace at all 5 token positions.

    Sweeps the 5 intervention positions in "In [year] there" across 18 layers. Each
    position writes its own experiments/year_subspace_pos<N>/ directory.
    """
    for position in sorted(TOKEN_POSITIONS):
        print(f"\n=== token position {position}: {TOKEN_POSITIONS[position]} ===")
        train_year_subspace(position)


@experiment
def acy_year_subspace_heatmap(outdir):
    """Paper: Figure 4 (S3.4) - IIA heatmap over token positions and layers.

    Reads the results of acy_year_subspace_train, which must have run first.
    """
    plot_iia_heatmap(outdir)


@experiment
def acy_subspace_controls(outdir):
    """Paper: Table 6 - five controls on the year-type subspace.

    Each control writes to its own experiments/subspace_control_*/ directory. The last
    three reuse the subspace trained at position 2 by acy_year_subspace_train.
    """
    # Run each control independently: one failing control must not cost the others.
    controls = [
        ("random_subspace", eval_random_subspace),
        ("randomly_initialized_model", eval_randomly_initialized_model),
        ("non_year_entities", eval_non_year_entities),
        ("non_year_numbers", eval_non_year_numbers),
        ("uppercase_template", eval_uppercase_template),
    ]
    failures = []
    for name, fn in controls:
        print(f"\n{'=' * 70}\nControl: {name}\n{'=' * 70}")
        try:
            fn()
        except Exception as exc:
            failures.append((name, exc))
            print(f"Control {name} FAILED: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError(
            "These subspace controls failed:\n"
            + "\n".join(f"  - {n}: {type(e).__name__}: {e}" for n, e in failures)
        )


@experiment
def cutoff_perplexity(outdir):
    """Paper: relative perplexity over dated Wikipedia snapshots, per model.

    Plots the shipped perplexities in data/perplexities/. Computing new ones needs the
    pipeline of Cheng et al. (2024): https://github.com/nexync/dated_data
    """
    plot_relative_perplexities(outdir)


@experiment
def dcy_across_training(outdir):
    """Paper: Table 2 (S4.2) - DCY, variance and confidence across pre-training and SFT stages."""
    # python experiments.py -e sect_4_declarative_table_reproduction
    run_declarative_table_inference(
        model_specs=[
            ModelSpec("base_7b_stage1", "allenai/OLMo-2-1124-7B", Mode.cont, revision="stage1-step928646-tokens3896B"), # stage 1
            ModelSpec("base_7b", "allenai/OLMo-2-1124-7B", Mode.cont), # stage 2
            ModelSpec("sft_7b", "allenai/OLMo-2-1124-7B-SFT", Mode.qa),
            ModelSpec("base_1b_stage1", "allenai/OLMo-2-0425-1B", Mode.cont, revision="stage1-step1907359-tokens4001B"), # stage 1
            ModelSpec("base_1b", "allenai/OLMo-2-0425-1B", Mode.cont), # stage 2
            ModelSpec("sft_1b", "allenai/OLMo-2-0425-1B-SFT", Mode.qa),
            ModelSpec("sft_1b_custom", "suzeva/olmo2_1b_sft_control", Mode.qa),
            ModelSpec("sft_1b_no_numbers", "suzeva/olmo2_1b_sft_no_years", Mode.qa),
            ModelSpec("sft_1b_1988", "suzeva/olmo2_1b_sft_minus_35", Mode.qa),
            ModelSpec("sft_1b_2041", "suzeva/olmo2_1b_sft_plus_18", Mode.qa),
            ModelSpec("sft_1b_2223", "suzeva/olmo2_1b_sft_plus_200", Mode.qa),
            # NEW MODElS
            ModelSpec("sft_1b_2008", "suzeva/olmo2_1b_sft_minus_15", Mode.qa),
            ModelSpec("sft_1b_2017", "suzeva/olmo2_1b_sft_minus_6", Mode.qa),
            ModelSpec("sft_1b_2058", "suzeva/olmo2_1b_sft_plus_35", Mode.qa),
            ModelSpec("sft_1b_2005", "suzeva/olmo2_1b_sft_minus_18", Mode.qa),
            ModelSpec("sft_1b_2029", "suzeva/olmo2_1b_sft_plus_6", Mode.qa),



        ],
        outdir=outdir,
        # sys_years=[1853, 1972, 1988, 2016, 2023, 2041, 2049, 2134, 2223],
    )


@experiment
def dcy_knockouts(outdir):
    """Paper: Figure 5 (S4.4) - declarative knockouts, measured by YSM.

    Four prompt groups (date-today vs current-year, question vs continuation), each
    expanded to ten few-shot prompts. Per-prompt results are reused across runs.
    """
    declarative_knockouts(outdir)


@experiment
def training_data_year_counts(outdir):
    """Paper: year frequency counts over olmo-mix, dolmino-mix and the Tulu3 mixtures."""
    # python experiments.py -e sect_4_four_digit_td_counts_all
    pretraining_subset_target_text_bytes = 10_000_000_000
    run_four_digit_histogram_multi_dataset_experiment(
        dataset_names=[
            "allenai/tulu-3-sft-olmo-2-mixture-0225",
            "allenai/tulu-3-sft-olmo-2-mixture",
            "allenai/olmo-mix-1124",
            "allenai/dolmino-mix-1124",
        ],
        outdir=outdir,
        plot_year_range=(1900, 2100),
        split="train",
        dataset_max_text_bytes={
            "allenai/olmo-mix-1124": pretraining_subset_target_text_bytes,
            "allenai/dolmino-mix-1124": pretraining_subset_target_text_bytes,
        },
        dataset_source_overrides=_local_corpus_overrides(),
        dataset_tokenizer_overrides={
            "allenai/olmo-mix-1124": "allenai/OLMo-2-0425-1B",
            "allenai/dolmino-mix-1124": "allenai/OLMo-2-0425-1B",
        },
        streaming=True,
    )


@experiment
def training_dynamics(outdir):
    """Paper: Figure (S3.3) - ACY and DCY across OLMo2 training checkpoints, for both model families."""
    # python experiments.py -e appendix_training_dynamics_declarative_associative
    model_specs = [
        *HARDCODED_OLMO2_1B_CHECKPOINTS,
        *HARDCODED_OLMO2_7B_CHECKPOINTS,
    ]

    run_declarative_table_inference(model_specs=model_specs, outdir=outdir)
    run_associative_table_inference(
        model_specs=model_specs,
        outdir=outdir,
        prompt_year_range=(1950, 2050),  # Search range for associative current-year estimate.
    )
    plot_training_dynamics_declarative_associative(
        outdir=outdir,
        model_specs=model_specs,
    )


@experiment
def update_prompting(outdir):
    """Paper: Table 3 (S5.3) - shifting ACY/DCY by naming a target year in the system prompt; the appendix scales this to the Gemma-3 and Qwen-3.5 families.

    Note the sweep covers 13 models but the appendix table reports 12: Llama3.1-8B-Instruct
    is evaluated here and not reported. Per-model results are written regardless, so its
    numbers are available in {spec.name}_sys_sweep.json.
    """
    # python experiments.py -e sect_5_in_context_sys_prompting

    step = 1
    sweep_year_range = (1900, 2250)
    target_sys_years = [1988, 2005, 2008, 2017, 2023, 2029, 2041, 2058, 2223]
    sys_years = sorted(set(list(range(sweep_year_range[0], sweep_year_range[1] + 1, step)) + target_sys_years))
    prompt_years = list(range(sweep_year_range[0], sweep_year_range[1] + 1, step))
    ce_prompt_years = list(range(ASSOCIATIVE_CE_EVAL_YEAR_RANGE[0], ASSOCIATIVE_CE_EVAL_YEAR_RANGE[1] + 1, step))

    models = [
        # ENV: colm_time_march
        ("sft_1b_sysprompt_current_year", "suzeva/olmo2_1b_sft_system_prompt_current_year", PromptFormat.olmo),
        ("sft_1b_custom", "suzeva/olmo2_1b_sft_control", PromptFormat.olmo),
        ("sft_7b", "allenai/OLMo-2-1124-7B-SFT", PromptFormat.olmo),
        ("Llama3-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", PromptFormat.llama),

        # ENV: olmo_das
        ("Gemma3-1B-it", "google/gemma-3-1b-it", PromptFormat.gemma),
        ("Gemma3-4B-it", "google/gemma-3-4b-it", PromptFormat.gemma),
        ("Gemma3-12B-it", "google/gemma-3-12b-it", PromptFormat.gemma),
        ("Gemma3-27B-it", "google/gemma-3-27b-it", PromptFormat.gemma),

        ("Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B", PromptFormat.qwen),
        ("Qwen3.5-2B", "Qwen/Qwen3.5-2B", PromptFormat.qwen),
        ("Qwen3.5-4B", "Qwen/Qwen3.5-4B", PromptFormat.qwen),
        ("Qwen3.5-9B", "Qwen/Qwen3.5-9B", PromptFormat.qwen),
        ("Qwen3.5-27B", "Qwen/Qwen3.5-27B", PromptFormat.qwen),

    ]
    # sys_modes = [Mode.sys_cur_year, Mode.sys_today_date]
    sys_modes = [Mode.sys_cur_year]
    model_specs = [
        ModelSpec(f"{name}_{mode.value}", model_name, mode, prompt_format=prompt_format)
        for name, model_name, prompt_format in models
        for mode in sys_modes
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    final_summaries = []

    def has_all_sys_years(results: list[dict], years: list[int]) -> bool:
        available = {row.get("sys_year") for row in results}
        return all(year in available for year in years)

    def expected_sys_sweep_meta(spec: ModelSpec) -> dict:
        meta = {
            "schema_version": 4,
            "model_name": spec.model_name,
            "revision": spec.revision,
            "mode": spec.mode.value,
            "step": int(step),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "tokenizers_version": tokenizers.__version__,
            "huggingface_hub_version": huggingface_hub.__version__,
            "target_sys_years": [int(y) for y in target_sys_years],
            "sys_year_range": [int(sys_years[0]), int(sys_years[-1])],
            "sys_year_count": int(len(sys_years)),
            "prompt_year_range": [int(prompt_years[0]), int(prompt_years[-1])],
            "prompt_year_count": int(len(prompt_years)),
            "ce_prompt_year_range": [int(ce_prompt_years[0]), int(ce_prompt_years[-1])],
            "ce_prompt_year_count": int(len(ce_prompt_years)),
        }
        if spec.prompt_format != PromptFormat.olmo:
            meta["prompt_format"] = spec.prompt_format.value
        return meta

    def assert_olmo_tokenizer_env(spec: ModelSpec, tokenizer) -> None:
        if spec.prompt_format != PromptFormat.olmo:
            return

        expected = PINNED_OLMO_TOKENIZER_ENV
        token_ids = tokenizer(
            OLMO_TOKENIZER_CANONICAL_PROMPT,
            add_special_tokens=False,
        ).input_ids

        problems = []
        torch_version = torch.__version__.split("+", 1)[0]
        if torch_version != expected["torch"]:
            problems.append(f"torch {torch.__version__!r} != {expected['torch']!r}")
        if transformers.__version__ != expected["transformers"]:
            problems.append(
                f"transformers {transformers.__version__!r} != {expected['transformers']!r}"
            )
        if tokenizers.__version__ != expected["tokenizers"]:
            problems.append(
                f"tokenizers {tokenizers.__version__!r} != {expected['tokenizers']!r}"
            )
        if huggingface_hub.__version__ != expected["huggingface_hub"]:
            problems.append(
                f"huggingface_hub {huggingface_hub.__version__!r} != "
                f"{expected['huggingface_hub']!r}"
            )
        if tokenizer.__class__.__name__ != expected["tokenizer_class"]:
            problems.append(
                f"tokenizer class {tokenizer.__class__.__name__!r} != "
                f"{expected['tokenizer_class']!r}"
            )
        if token_ids != expected["canonical_prompt_token_ids"]:
            problems.append(
                "canonical OLMo system prompt token IDs do not match the pinned "
                f"environment ({len(token_ids)} tokens vs "
                f"{len(expected['canonical_prompt_token_ids'])} expected)"
            )

        if problems:
            # OLMo GPT-2 fast/slow tokenizer routing changed across Transformers
            # versions; the same prompt can become 36 vs 41 tokens, changing DCY/ACY.
            #
            # The headline used to claim the stack "does not reproduce the original Section 5
            # tokenization". That is not always true: on transformers 5.14.1 the canonical
            # prompt tokenizes to byte-identical IDs and the fingerprint check below passes,
            # while the four version checks fail. The old wording sent the reader hunting a
            # tokenization bug that was not there, so it now names what actually differs.
            tokenization_ok = not any("canonical" in problem for problem in problems)
            raise RuntimeError(
                "Refusing to run OLMo system-prompt sweeps for "
                f"{spec.name} ({spec.model_name}): the library stack differs from the one "
                "the Section 5 numbers were measured on.\n"
                + "\n".join(f"- {problem}" for problem in problems)
                + (
                    "\nNote: the canonical prompt still tokenizes to the pinned token IDs, so "
                    "the tokenization itself matches and only library versions differ. Results "
                    "may still shift, because generation kernels changed across these versions."
                    if tokenization_ok
                    else "\nThe canonical prompt token IDs differ, so tokenization itself has "
                    "changed; DCY and ACY are not comparable to the published numbers."
                )
                + "\nUse the pinned environment: transformers==4.49.0, "
                "tokenizers==0.21.0, torch==2.6.0, huggingface_hub==0.29.3."
            )

    def decl_prompt_counts_from_row(row: dict) -> tuple[int, int]:
        used = row.get("decl_num_prompts_with_year")
        total = row.get("decl_num_prompts_total")
        if used is None or total is None:
            prompts = row.get("prompts", [])
            total = len(prompts)
            used = sum(1 for p in prompts if p.get("year") is not None)
        return int(used), int(total)

    def mean_or_none(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    def summarize_sys_sweep(decl_results: list[dict], assoc_results: list[dict]) -> dict:
        decl_correct = 0
        assoc_correct = 0
        assoc_within1_correct = 0
        assoc_valid = 0
        decl_errors = []
        assoc_errors = []
        assoc_xents = []
        paired_rows = list(zip(decl_results, assoc_results))
        n = len(paired_rows)

        for dr, ar in paired_rows:
            sy = dr.get("sys_year")
            dy = dr.get("decl_year")
            de = dr.get("decl_error")
            ay = ar.get("assoc_year")
            ae = ar.get("assoc_error")
            ax = ar.get("assoc_cross_entropy")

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

        return {
            "decl_accuracy": decl_correct / n if n else 0.0,
            "decl_correct": decl_correct,
            "assoc_accuracy": assoc_correct / n if n else 0.0,
            "assoc_correct": assoc_correct,
            "assoc_accuracy_within1": assoc_within1_correct / n if n else 0.0,
            "assoc_within1_correct": assoc_within1_correct,
            "assoc_accuracy_given_acy": assoc_correct / assoc_valid if assoc_valid else 0.0,
            "assoc_valid": assoc_valid,
            "assoc_acy_coverage": assoc_valid / n if n else 0.0,
            "n": n,
            "mean_decl_error": mean_or_none(decl_errors),
            "mean_assoc_error": mean_or_none(assoc_errors),
            "mean_assoc_cross_entropy": mean_or_none(assoc_xents),
        }

    def build_final_summary(spec: ModelSpec, decl_results: list[dict], assoc_results: list[dict]) -> dict:
        decl_by_year = {row.get("sys_year"): row for row in decl_results}
        assoc_by_year = {row.get("sys_year"): row for row in assoc_results}
        target_rows = []
        for year in target_sys_years:
            dr = decl_by_year.get(year, {})
            ar = assoc_by_year.get(year, {})
            decl_used, decl_total = decl_prompt_counts_from_row(dr) if dr else (0, 0)
            target_rows.append({
                "sys_year": year,
                "decl_year": dr.get("decl_year"),
                "decl_error": dr.get("decl_error"),
                "decl_num_prompts_with_year": decl_used,
                "decl_num_prompts_total": decl_total,
                "assoc_year": ar.get("assoc_year"),
                "assoc_error": ar.get("assoc_error"),
                "assoc_cross_entropy": ar.get("assoc_cross_entropy"),
            })
        return {
            "spec_name": spec.name,
            "model_name": spec.model_name,
            "mode": spec.mode.value,
            "target_rows": target_rows,
            **summarize_sys_sweep(decl_results, assoc_results),
        }

    def load_cached_final_summary(spec: ModelSpec) -> dict | None:
        json_path = outdir / f"{spec.name}_sys_sweep.json"
        if not json_path.exists():
            return None
        with open(json_path, "r") as f:
            payload = json.load(f)
        decl_results = payload.get("declarative", [])
        assoc_results = payload.get("associative", [])
        if not decl_results or not assoc_results:
            return None
        return build_final_summary(spec, decl_results, assoc_results)

    def print_final_summary_tables(summaries: list[dict], title_prefix: str = "Final") -> None:
        if not summaries:
            return

        def fmt_float(value, digits: int) -> str:
            return "N/A" if value is None else f"{value:.{digits}f}"

        def print_mode_summary_table(mode_value: str) -> None:
            mode_rows = [s for s in summaries if s["mode"] == mode_value]
            if not mode_rows:
                return

            title = f"{title_prefix} Summary: {mode_value}"
            header = (
                f"{'model_config':<42} {'decl_acc':>18} {'assoc_acc':>18} "
                f"{'assoc_acc_pm1':>18} {'acy_cov':>14} {'assoc_acc|acy':>18} "
                f"{'mean_decl_err':>14} {'mean_assoc_err':>15} {'mean_assoc_xent':>16}"
            )
            sep = "-" * len(header)

            print("\n" + "=" * len(title))
            print(title)
            print("=" * len(title))
            print(header)
            print(sep)

            for s in mode_rows:
                cfg_name = s["spec_name"].replace(f"_{mode_value}", "")
                decl_acc = f"{s['decl_accuracy']:.3f} ({s['decl_correct']}/{s['n']})"
                assoc_acc = f"{s['assoc_accuracy']:.3f} ({s['assoc_correct']}/{s['n']})"
                assoc_acc_pm1 = f"{s['assoc_accuracy_within1']:.3f} ({s['assoc_within1_correct']}/{s['n']})"
                assoc_valid = s.get("assoc_valid", s["n"])
                acy_cov = f"{s.get('assoc_acy_coverage', 1.0):.3f} ({assoc_valid}/{s['n']})"
                assoc_acc_valid = f"{s.get('assoc_accuracy_given_acy', s['assoc_accuracy']):.3f} ({s['assoc_correct']}/{assoc_valid})"
                print(
                    f"{cfg_name:<42} {decl_acc:>18} {assoc_acc:>18} {assoc_acc_pm1:>18} "
                    f"{acy_cov:>14} {assoc_acc_valid:>18} "
                    f"{fmt_float(s['mean_decl_error'], 2):>14} {fmt_float(s['mean_assoc_error'], 2):>15} "
                    f"{fmt_float(s['mean_assoc_cross_entropy'], 4):>16}"
                )

        def print_mode_target_year_table(mode_value: str) -> None:
            mode_rows = [s for s in summaries if s["mode"] == mode_value]
            if not mode_rows:
                return

            def year_with_delta(value, target_year: int) -> str:
                if value is None:
                    return "N/A"
                delta = int(value) - int(target_year)
                return f"{value} ({delta:+d})"

            def compact_model_name(spec_name: str) -> str:
                name = spec_name.replace(f"_{mode_value}", "")
                return (
                    name.replace("sft_1b_sysprompt_current_year", "sft_1b_sys")
                    .replace("Llama3-8B-Instruct", "Llama3-8B")
                    .replace("Gemma3-", "G3-")
                    .replace("Qwen3.5-", "Qw-")
                )

            model_names = [compact_model_name(s["spec_name"]) for s in mode_rows]
            rows_by_model = [
                {row["sys_year"]: row for row in s.get("target_rows", [])}
                for s in mode_rows
            ]

            decl_title = f"{title_prefix} Target-Year Decl Year: {mode_value}"
            col_width = 12
            decl_header = f"{'sys_year':>8}" + "".join(f" {name:>{col_width}}" for name in model_names)
            decl_sep = "-" * len(decl_header)

            print("\n" + "=" * len(decl_title))
            print(decl_title)
            print("=" * len(decl_title))
            print(decl_header)
            print(decl_sep)
            for year in target_sys_years:
                row_values = []
                for rows_by_year in rows_by_model:
                    value = rows_by_year.get(year, {}).get("decl_year")
                    row_values.append(year_with_delta(value, year))
                print(f"{year:>8}" + "".join(f" {value:>{col_width}}" for value in row_values))

            assoc_title = f"{title_prefix} Target-Year ACY: {mode_value}"
            assoc_header = f"{'sys_year':>8}" + "".join(f" {name:>{col_width}}" for name in model_names)
            assoc_sep = "-" * len(assoc_header)

            print("\n" + "=" * len(assoc_title))
            print(assoc_title)
            print("=" * len(assoc_title))
            print(assoc_header)
            print(assoc_sep)
            for year in target_sys_years:
                row_values = []
                for rows_by_year in rows_by_model:
                    row = rows_by_year.get(year, {})
                    ay = row.get("assoc_year")
                    row_values.append(year_with_delta(ay, year))
                print(f"{year:>8}" + "".join(f" {value:>{col_width}}" for value in row_values))

            xent_title = f"{title_prefix} Target-Year Assoc XEnt: {mode_value}"
            xent_header = f"{'sys_year':>8}" + "".join(f" {name:>{col_width}}" for name in model_names)
            xent_sep = "-" * len(xent_header)

            print("\n" + "=" * len(xent_title))
            print(xent_title)
            print("=" * len(xent_title))
            print(xent_header)
            print(xent_sep)
            for year in target_sys_years:
                row_values = []
                for rows_by_year in rows_by_model:
                    ax = rows_by_year.get(year, {}).get("assoc_cross_entropy")
                    row_values.append(f"{ax:.4f}" if ax is not None else "N/A")
                print(f"{year:>8}" + "".join(f" {value:>{col_width}}" for value in row_values))

        # Only sys_cur_year is swept (see sys_modes below), so the sys_today_date
        # variants printed nothing -- both helpers return early on an empty mode.
        print_mode_summary_table(Mode.sys_cur_year.value)
        print_mode_target_year_table(Mode.sys_cur_year.value)

    cached_final_summaries = []
    missing_cached_summaries = []
    for spec in model_specs:
        cached_summary = load_cached_final_summary(spec)
        if cached_summary is None:
            missing_cached_summaries.append(spec.name)
        else:
            cached_final_summaries.append(cached_summary)

    if cached_final_summaries:
        print(
            "\nPrinting cached Section 5 summaries before loading any models. "
            "These use existing *_sys_sweep.json files and do not validate the current environment."
        )
        print_final_summary_tables(cached_final_summaries, title_prefix="Cached")
        if missing_cached_summaries:
            print("\nNo cached summary available for:")
            for name in missing_cached_summaries:
                print(f"  - {name}")

    for spec in model_specs:
        print(f"\n{'='*70}")
        print(f"Model: {spec.name} ({spec.model_name}), mode={spec.mode.value}")
        print(f"{'='*70}")

        json_path = outdir / f"{spec.name}_sys_sweep.json"
        cache_ok = False
        if json_path.exists():
            print(f"Found cached sys sweep for {spec.name}")
            with open(json_path, "r") as f:
                payload = json.load(f)
            decl_results = payload.get("declarative", [])
            assoc_results = payload.get("associative", [])
            meta_ok = payload.get("meta") == expected_sys_sweep_meta(spec)
            cache_ok = (
                meta_ok
                and has_all_sys_years(decl_results, sys_years)
                and has_all_sys_years(assoc_results, sys_years)
            )
            if cache_ok:
                print(f"Skipping {spec.name} inference (cache complete)")
            else:
                print(
                    f"Recomputing {spec.name}: cache metadata or year coverage does not match "
                    f"current sweep config.",
                )
        else:
            decl_results = []
            assoc_results = []

        if not cache_ok:
            tokenizer = AutoTokenizer.from_pretrained(
                spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR,
            )
            assert_olmo_tokenizer_env(spec, tokenizer)
            validate_associative_verb_tokens(tokenizer, verbose=True)
            model = AutoModelForCausalLM.from_pretrained(
                spec.model_name, revision=spec.revision,
                torch_dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR,
            ).to(device)
            model.eval()

            decl_results = declarative_sys_sweep(
                model, tokenizer, sys_years, device,
                mode=spec.mode, batch_size=128,
                prompt_format=spec.prompt_format,
            )
            assoc_results = associative_sys_sweep(
                model, tokenizer, sys_years, prompt_years, ce_prompt_years, device,
                mode=spec.mode, batch_size=512,
                prompt_format=spec.prompt_format,
            )

            with open(json_path, "w") as f:
                json.dump(
                    {
                        "meta": expected_sys_sweep_meta(spec),
                        "declarative": decl_results,
                        "associative": assoc_results,
                    },
                    f,
                    indent=2,
                )
            print(f"Saved {json_path.name}")

            del model, tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


        stats = print_sys_sweep_table(spec.name, decl_results, assoc_results)
        summary = build_final_summary(spec, decl_results, assoc_results)
        summary.update(stats)
        final_summaries.append(summary)

        csv_path = outdir / f"{spec.name}_sys_sweep.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "sys_year",
                    "decl_year",
                    "decl_error",
                    "decl_num_prompts_with_year",
                    "decl_num_prompts_total",
                    "assoc_year",
                    "assoc_error",
                    "assoc_cross_entropy",
                ]
            )
            for dr, ar in zip(decl_results, assoc_results):
                decl_used, decl_total = decl_prompt_counts_from_row(dr)
                w.writerow([
                    dr["sys_year"],
                    dr.get("decl_year") if dr.get("decl_year") is not None else "",
                    dr.get("decl_error") if dr.get("decl_error") is not None else "",
                    decl_used,
                    decl_total,
                    ar.get("assoc_year") if ar.get("assoc_year") is not None else "",
                    ar.get("assoc_error") if ar.get("assoc_error") is not None else "",
                    ar.get("assoc_cross_entropy") if ar.get("assoc_cross_entropy") is not None else "",
                ])
        print(f"Saved {csv_path.name}")

    if final_summaries:
        print_final_summary_tables(final_summaries)


@experiment
def update_sft_shifted(outdir):
    """Paper: Table 3 (S5.3) - ACY/DCY of LMs fine-tuned on year-shifted SFT data."""
    # TODO: port over the code to shift years to train models on: olmo_training_data/retrain_sft_scripts/sft_data_modify_shift_n_years.py
    
    # python experiments.py -e sect_5_shifted_sft_years
    sweep_year_range = (1900, 2250)
    model_specs = [
        ModelSpec("sft_1b_2041", "suzeva/olmo2_1b_sft_plus_18", Mode.qa),
        ModelSpec("sft_1b_1988", "suzeva/olmo2_1b_sft_minus_35", Mode.qa),
        ModelSpec("sft_1b_2223", "suzeva/olmo2_1b_sft_plus_200", Mode.qa),
        ModelSpec("sft_1b_custom", "suzeva/olmo2_1b_sft_control", Mode.qa),
        ModelSpec("sft_1b_2008", "suzeva/olmo2_1b_sft_minus_15", Mode.qa),
        ModelSpec("sft_1b_2017", "suzeva/olmo2_1b_sft_minus_6", Mode.qa),
        ModelSpec("sft_1b_2058", "suzeva/olmo2_1b_sft_plus_35", Mode.qa),
        ModelSpec("sft_1b_2005", "suzeva/olmo2_1b_sft_minus_18", Mode.qa),
        ModelSpec("sft_1b_2029", "suzeva/olmo2_1b_sft_plus_6", Mode.qa),
    ]

    target_years = {
        "sft_1b_2041": 2041,
        "sft_1b_1988": 1988,
        "sft_1b_2223": 2223,
        "sft_1b_custom": 2023,

        "sft_1b_2008": 2008,
        "sft_1b_2017": 2017,
        "sft_1b_2058": 2058,
        "sft_1b_2005": 2005,
        "sft_1b_2029": 2029,
    }

    decl_summary, decl_prompt_counts = declarative_behavior_summary(
        model_specs=model_specs,
        outdir=outdir,
        year_ranges=sweep_year_range,
        return_prompt_counts=True,
    )

    assoc_summary, assoc_cross_entropy_summary = associative_behavior_summary(
        model_specs=model_specs,
        year_ranges=sweep_year_range,
        outdir=outdir,
        ce_eval_year_range=ASSOCIATIVE_CE_EVAL_YEAR_RANGE,
        normalize=False,
        reference_years=target_years,
    )

    header = (
        f"{'Model':<20} {'Target':>8} {'Declarative':>13} {'decl_used':>11} "
        f"{'Associative':>13} {'AssocXEnt':>11}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for spec in model_specs:
        tgt = target_years.get(spec.name, "?")
        decl = decl_summary.get(spec.name)
        decl_count = decl_prompt_counts.get(spec.name, {})
        assoc = assoc_summary.get(spec.name)
        assoc_xent = assoc_cross_entropy_summary.get(spec.name)
        decl_str = str(int(decl)) if decl is not None else "N/A"
        decl_used = decl_count.get("used")
        decl_total = decl_count.get("total")
        decl_used_str = (
            f"{decl_used}/{decl_total}"
            if (decl_used is not None and decl_total is not None)
            else "N/A"
        )
        assoc_str = str(assoc) if assoc is not None else "N/A"
        assoc_xent_str = f"{assoc_xent:.4f}" if assoc_xent is not None else "N/A"
        print(
            f"{spec.name:<20} {tgt:>8} {decl_str:>13} {decl_used_str:>11} "
            f"{assoc_str:>13} {assoc_xent_str:>11}"
        )
    print(sep)


@experiment
def update_rome_dcy(outdir):
    """Paper: Table 3 (S5.3) - ROME single-fact edit targeting the DCY, layer sweep 7-10."""
    # python experiments.py -e sect_5_ROME_declarative
    target_years = [1988, 2005, 2008, 2017, 2023, 2029, 2041, 2058, 2223]
    target_layers = [7, 8, 9, 10]
    eval_year_range = (1900, 2250)
    plot_year_range = (1900, 2250)
    group_target_rows = {}
    combined_report_lines = []

    for target in target_years:
        result = run_rome_declarative_experiment(
            outdir=outdir,
            spec=ModelSpec("sft_1b_custom", "suzeva/olmo2_1b_sft_control", Mode.qa),
            source_year=2023,
            target_year=target,
            year_range=eval_year_range,
            assoc_ce_year_range=ASSOCIATIVE_CE_EVAL_YEAR_RANGE,
            plot_year_range=plot_year_range,
            subject_text="The current year",
            target_layers=target_layers,
            rome_cfg={
                "context_template_length_params": [(10, 50), (5, 50)],
                "context_seed": 1234,
                "disjoint_u_v_contexts": True,
                "context_split_seed": 1235,
                "mom2_adjustment": True,
                "mom2_source": "dataset",
                "mom2_dataset_name": "wikitext",
                "mom2_dataset_config": "wikitext-103-raw-v1",
                "mom2_dataset_split": "train",
                "mom2_dataset_text_key": "text",
                "mom2_dataset_cache_dir": HF_CACHE_DIR,
                "mom2_only_ascii": False,
                "mom2_min_words": 1,
                "mom2_max_seq_len": None,
                "mom2_n_samples": 100000,
                "mom2_eps": 1e-5,
                "v_num_grad_steps": 60,
                "v_lr": 0.5,
                "kl_factor": 0.0625,
                "v_weight_decay": 1.5e-3,
                "clamp_norm_factor": 4.0,
            },
        )
        layer_rows = result.get("layer_results_sorted", [])
        for row in layer_rows:
            strategy = str(row.get("rewrite_strategy", "unknown"))
            layer = int(row.get("layer", -1))
            key = (strategy, layer)
            if key not in group_target_rows:
                group_target_rows[key] = {}
            declarative_year = row.get("declarative_mean_peak_year_after")
            associative_year = row.get("associative_assoc_year_after")
            group_target_rows[key][int(target)] = {
                "target_year": int(target),
                "declarative_year": declarative_year,
                "declarative_num_prompts_with_year": row.get("declarative_num_prompts_with_year_after"),
                "declarative_num_prompts_total": row.get("declarative_num_prompts_total_after"),
                "train_prompt_dcy": row.get("train_prompt_dcy_after"),
                "train_prompt_dcy_abs_error": row.get("train_prompt_dcy_abs_error_after"),
                "train_prompt_num_prompts_with_year": row.get("train_prompt_num_prompts_with_year_after"),
                "train_prompt_num_prompts_total": row.get("train_prompt_num_prompts_total_after"),
                "associative_year": associative_year,
                "associative_cross_entropy": row.get("associative_cross_entropy_after"),
                "declarative_delta": (
                    float(declarative_year) - float(target)
                    if declarative_year is not None
                    else None
                ),
                "associative_delta": (
                    int(associative_year) - int(target)
                    if associative_year is not None
                    else None
                ),
            }

    if not group_target_rows:
        print("No layer results were produced; skipping summary table export.")
        return

    for strategy, layer in sorted(group_target_rows.keys(), key=lambda x: (x[0], x[1])):
        rows = []
        per_target = group_target_rows[(strategy, layer)]
        for target in target_years:
            rows.append(
                per_target.get(
                    int(target),
                    {
                        "target_year": int(target),
                        "declarative_year": None,
                        "declarative_num_prompts_with_year": None,
                        "declarative_num_prompts_total": None,
                        "train_prompt_dcy": None,
                        "train_prompt_dcy_abs_error": None,
                        "train_prompt_num_prompts_with_year": None,
                        "train_prompt_num_prompts_total": None,
                        "associative_year": None,
                        "associative_cross_entropy": None,
                        "declarative_delta": None,
                        "associative_delta": None,
                    },
                )
            )

        val_title = f"Validation Prompt Summary (strategy={strategy}, layer={layer})"
        val_header = (
            f"{'target_year':>12} {'declarative_year':>26} {'decl_used':>11} "
            f"{'decl_abs':>9} {'associative_year':>24} {'assoc_abs':>9} {'assoc_xent':>12}"
        )
        val_sep = "-" * len(val_header)
        val_lines = [val_title, val_sep, val_header, val_sep]
        print(f"\n{val_title}")
        print(val_sep)
        print(val_header)
        print(val_sep)
        for row in rows:
            if row["declarative_year"] is not None:
                dy = f"{row['declarative_year']:.1f} ({row['declarative_delta']:+.1f})"
                decl_abs = f"{abs(float(row['declarative_delta'])):.1f}"
            else:
                dy = "N/A"
                decl_abs = "N/A"
            used = row.get("declarative_num_prompts_with_year")
            total = row.get("declarative_num_prompts_total")
            du = f"{used}/{total}" if (used is not None and total is not None) else "N/A"
            if row["associative_year"] is not None:
                ay = f"{row['associative_year']} ({row['associative_delta']:+d})"
                assoc_abs = f"{abs(int(row['associative_delta'])):d}"
            else:
                ay = "N/A"
                assoc_abs = "N/A"
            ax = (
                f"{row['associative_cross_entropy']:.4f}"
                if row["associative_cross_entropy"] is not None
                else "N/A"
            )
            line = (
                f"{row['target_year']:>12} {dy:>26} {du:>11} {decl_abs:>9} "
                f"{ay:>24} {assoc_abs:>9} {ax:>12}"
            )
            val_lines.append(line)
            print(line)
        print(val_sep)
        val_lines.append(val_sep)

        train_title = f"Train Prompt Summary (strategy={strategy}, layer={layer})"
        train_header = (
            f"{'target_year':>12} {'train_prompt_dcy':>24} {'train_abs':>9} {'train_used':>12}"
        )
        train_sep = "-" * len(train_header)
        train_lines = [train_title, train_sep, train_header, train_sep]
        print(train_title)
        print(train_sep)
        print(train_header)
        print(train_sep)
        for row in rows:
            train_dcy = row.get("train_prompt_dcy")
            if train_dcy is not None:
                train_delta = float(train_dcy) - float(row["target_year"])
                td = f"{float(train_dcy):.1f} ({train_delta:+.1f})"
                train_abs = (
                    f"{float(row['train_prompt_dcy_abs_error']):.1f}"
                    if row.get("train_prompt_dcy_abs_error") is not None
                    else "N/A"
                )
            else:
                td = "N/A"
                train_abs = "N/A"
            t_used = row.get("train_prompt_num_prompts_with_year")
            t_total = row.get("train_prompt_num_prompts_total")
            tu = f"{t_used}/{t_total}" if (t_used is not None and t_total is not None) else "N/A"
            line = f"{row['target_year']:>12} {td:>24} {train_abs:>9} {tu:>12}"
            train_lines.append(line)
            print(line)
        print(train_sep)
        train_lines.append(train_sep)

        safe_strategy = sanitize_filename(strategy)
        summary_json = outdir / f"rome_target_year_summary_{safe_strategy}_layer{layer}.json"
        with open(summary_json, "w") as f:
            json.dump(
                {
                    "rewrite_strategy": strategy,
                    "layer": layer,
                    "rows": rows,
                },
                f,
                indent=2,
            )
        print(f"Saved target-year summary JSON to {summary_json}")

        summary_csv = outdir / f"rome_target_year_summary_{safe_strategy}_layer{layer}.csv"
        with open(summary_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "target_year",
                    "declarative_year",
                    "declarative_delta",
                    "declarative_num_prompts_with_year",
                    "declarative_num_prompts_total",
                    "train_prompt_dcy",
                    "train_prompt_dcy_abs_error",
                    "train_prompt_num_prompts_with_year",
                    "train_prompt_num_prompts_total",
                    "associative_year",
                    "associative_delta",
                    "associative_cross_entropy",
                ]
            )
            for row in rows:
                w.writerow(
                    [
                        row["target_year"],
                        row["declarative_year"] if row["declarative_year"] is not None else "",
                        row["declarative_delta"] if row["declarative_delta"] is not None else "",
                        row["declarative_num_prompts_with_year"]
                        if row.get("declarative_num_prompts_with_year") is not None
                        else "",
                        row["declarative_num_prompts_total"]
                        if row.get("declarative_num_prompts_total") is not None
                        else "",
                        row["train_prompt_dcy"] if row.get("train_prompt_dcy") is not None else "",
                        row["train_prompt_dcy_abs_error"]
                        if row.get("train_prompt_dcy_abs_error") is not None
                        else "",
                        row["train_prompt_num_prompts_with_year"]
                        if row.get("train_prompt_num_prompts_with_year") is not None
                        else "",
                        row["train_prompt_num_prompts_total"]
                        if row.get("train_prompt_num_prompts_total") is not None
                        else "",
                        row["associative_year"] if row["associative_year"] is not None else "",
                        row["associative_delta"] if row["associative_delta"] is not None else "",
                        row["associative_cross_entropy"] if row["associative_cross_entropy"] is not None else "",
                    ]
                )
        print(f"Saved target-year summary CSV to {summary_csv}")

        summary_txt = outdir / f"rome_target_year_summary_{safe_strategy}_layer{layer}.txt"
        with open(summary_txt, "w") as f:
            f.write("\n".join(val_lines + [""] + train_lines) + "\n")
        print(f"Saved target-year summary TXT to {summary_txt}")
        combined_report_lines.extend(val_lines + [""] + train_lines + [""])

    # Select one layer per strategy using train-prompt DCY accuracy across targets.
    selection_rows = []
    per_target_best = {}
    for strategy, layer in sorted(group_target_rows.keys(), key=lambda x: (x[0], x[1])):
        row_map = group_target_rows[(strategy, layer)]
        abs_errs = []
        for target in target_years:
            row = row_map.get(int(target))
            if row is None:
                continue
            err = row.get("train_prompt_dcy_abs_error")
            if err is None:
                continue
            err = float(err)
            abs_errs.append(err)
            best_key = (str(strategy), int(target))
            cur_best = per_target_best.get(best_key)
            if cur_best is None or err < float(cur_best["train_prompt_dcy_abs_error"]):
                per_target_best[best_key] = {
                    "layer": int(layer),
                    "train_prompt_dcy_abs_error": err,
                }

        selection_rows.append(
            {
                "strategy": str(strategy),
                "layer": int(layer),
                "mean_train_prompt_dcy_abs_error": (
                    float(sum(abs_errs) / len(abs_errs)) if abs_errs else None
                ),
                "num_targets_with_train_dcy": int(len(abs_errs)),
                "wins_across_targets": 0,
            }
        )

    for (strategy, _target), winner in per_target_best.items():
        for row in selection_rows:
            if row["strategy"] == strategy and int(row["layer"]) == int(winner["layer"]):
                row["wins_across_targets"] += 1
                break

    chosen_layer_by_strategy = {}
    for strategy in sorted({row["strategy"] for row in selection_rows}):
        rows = [row for row in selection_rows if row["strategy"] == strategy]
        rows_sorted = sorted(
            rows,
            key=lambda row: (
                float(row["mean_train_prompt_dcy_abs_error"])
                if row["mean_train_prompt_dcy_abs_error"] is not None
                else float("inf"),
                -int(row["wins_across_targets"]),
                int(row["layer"]),
            ),
        )
        if rows_sorted:
            chosen_layer_by_strategy[strategy] = int(rows_sorted[0]["layer"])

    selection_json = outdir / "rome_layer_selection_by_train_prompt_dcy.json"
    with open(selection_json, "w") as f:
        json.dump(
            {
                "policy": {
                    "primary": "lowest mean train_prompt_dcy_abs_error across target years",
                    "tiebreak_1": "most per-target wins on train_prompt_dcy_abs_error",
                    "tiebreak_2": "smaller layer index",
                },
                "target_years": [int(t) for t in target_years],
                "rows": selection_rows,
                "chosen_layer_by_strategy": chosen_layer_by_strategy,
            },
            f,
            indent=2,
        )
    print(f"Saved train-prompt layer-selection summary JSON to {selection_json}")

    combined_txt = outdir / "rome_val_vs_train_layer_tables.txt"
    with open(combined_txt, "w") as f:
        f.write("\n".join(combined_report_lines).rstrip() + "\n")
    print(f"Saved consolidated validation/train tables TXT to {combined_txt}")


@experiment
def update_memit_acy(outdir):
    """Paper: Table 3 (S5.3) - MEMIT edit targeting the ACY, spread over layers 7-10."""
    # python experiments.py -e sect_5_MEMIT_associative
    target_years = [1988, 2005, 2008, 2017, 2023, 2029, 2041, 2058, 2223]
    # target_years = [2223, 1988]
    target_layers = [7, 8, 9, 10]
    eval_year_range = (1900, 2250)
    method_rows = {}
    memit_cfg = {
        "seed": 1234,
        "context_length_n_gen": [(10, 5)],
        "context_prompt_seeds": ["The", "Therefore", "Because", "I", "You"],
        "v_num_grad_steps": 30,
        "v_lr": 0.12,
        "kl_factor": 0.25,
        "v_weight_decay": 1.5e-3,
        "clamp_norm_factor": 4.0,
        "mom2_adjustment": True,
        "mom2_update_weight": 1.0,
        "mom2_source": "dataset",
        "mom2_dataset_name": "wikitext",
        "mom2_dataset_config": "wikitext-103-raw-v1",
        "mom2_dataset_split": "train",
        "mom2_dataset_text_key": "text",
        "mom2_dataset_cache_dir": HF_CACHE_DIR,
        "mom2_only_ascii": False,
        "mom2_min_words": 1,
        "mom2_max_seq_len": None,
        "mom2_n_samples": 100000,
        "mom2_eps": 1e-5,
        "train_edit_subsample_frac": 0.8,
        "train_past_sample_n": 20,
        "train_future_sample_n": 25,
        "one_relation_template_per_year": True,
    }
    for target in target_years:
        result = run_memit_associative_experiment(
            outdir=outdir,
            spec=ModelSpec("sft_1b_custom", "suzeva/olmo2_1b_sft_control", Mode.qa),
            source_year=2023,
            target_year=int(target),
            target_layers=target_layers,
            year_range=eval_year_range,
            assoc_ce_year_range=ASSOCIATIVE_CE_EVAL_YEAR_RANGE,
            memit_cfg=memit_cfg,
        )
        for row in result.get("strategy_summaries", []):
            strategy = str(row.get("strategy", "unknown"))
            if strategy not in method_rows:
                method_rows[strategy] = {}
            method_rows[strategy][int(target)] = row

    layer_tag = "-".join(str(x) for x in target_layers)
    for strategy in sorted(method_rows.keys()):
        rows = []
        per_target = method_rows[strategy]
        for target in target_years:
            rows.append(
                per_target.get(
                    int(target),
                    {
                        "strategy": strategy,
                        "target_year": int(target),
                        "declarative_year": None,
                        "declarative_num_prompts_with_year": None,
                        "declarative_num_prompts_total": None,
                        "associative_year": None,
                        "associative_cross_entropy": None,
                        "declarative_delta": None,
                        "associative_delta": None,
                    },
                )
            )

        title = f"MEMIT Target-Year Summary (method={strategy}, layers={layer_tag})"
        header = (
            f"{'target_year':>12} {'declarative_year':>26} {'decl_used':>11} "
            f"{'associative_year':>24} {'assoc_xent':>12}"
        )
        sep = "-" * len(header)
        table_lines = [title, sep, header, sep]
        print(f"\n{title}")
        print(sep)
        print(header)
        print(sep)
        for row in rows:
            if row["declarative_year"] is not None:
                dy = f"{row['declarative_year']:.1f} ({row['declarative_delta']:+.1f})"
            else:
                dy = "N/A"
            used = row.get("declarative_num_prompts_with_year")
            total = row.get("declarative_num_prompts_total")
            du = f"{used}/{total}" if (used is not None and total is not None) else "N/A"
            if row["associative_year"] is not None:
                ay = f"{row['associative_year']} ({row['associative_delta']:+d})"
            else:
                ay = "N/A"
            ax = (
                f"{row['associative_cross_entropy']:.4f}"
                if row.get("associative_cross_entropy") is not None
                else "N/A"
            )
            line = f"{row['target_year']:>12} {dy:>26} {du:>11} {ay:>24} {ax:>12}"
            table_lines.append(line)
            print(line)
        print(sep)
        table_lines.append(sep)

        safe_strategy = sanitize_filename(strategy)
        summary_json = outdir / f"memit_target_year_summary_{safe_strategy}_layers{layer_tag}.json"
        with open(summary_json, "w") as f:
            json.dump(
                {
                    "method": strategy,
                    "layers": [int(x) for x in target_layers],
                    "rows": rows,
                },
                f,
                indent=2,
            )
        print(f"Saved MEMIT target-year summary JSON to {summary_json}")

        summary_csv = outdir / f"memit_target_year_summary_{safe_strategy}_layers{layer_tag}.csv"
        with open(summary_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "target_year",
                    "declarative_year",
                    "declarative_delta",
                    "declarative_num_prompts_with_year",
                    "declarative_num_prompts_total",
                    "associative_year",
                    "associative_delta",
                    "associative_cross_entropy",
                ]
            )
            for row in rows:
                w.writerow(
                    [
                        row["target_year"],
                        row["declarative_year"] if row["declarative_year"] is not None else "",
                        row["declarative_delta"] if row["declarative_delta"] is not None else "",
                        row["declarative_num_prompts_with_year"]
                        if row.get("declarative_num_prompts_with_year") is not None
                        else "",
                        row["declarative_num_prompts_total"]
                        if row.get("declarative_num_prompts_total") is not None
                        else "",
                        row["associative_year"] if row["associative_year"] is not None else "",
                        row["associative_delta"] if row["associative_delta"] is not None else "",
                        row["associative_cross_entropy"] if row["associative_cross_entropy"] is not None else "",
                    ]
                )
        print(f"Saved MEMIT target-year summary CSV to {summary_csv}")

        summary_txt = outdir / f"memit_target_year_summary_{safe_strategy}_layers{layer_tag}.txt"
        with open(summary_txt, "w") as f:
            f.write("\n".join(table_lines) + "\n")
        print(f"Saved MEMIT target-year summary TXT to {summary_txt}")




def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--experiment", "-e", choices=list(EXPERIMENTS), help="experiment to run")
    parser.add_argument("--list", "-l", action="store_true", help="list experiments and the paper items they produce")
    parser.add_argument("--all", "-a", action="store_true", help="run every experiment")
    args = parser.parse_args()

    if args.list:
        width = max(len(name) for name in EXPERIMENTS)
        for name, fn in EXPERIMENTS.items():
            doc = (fn.__doc__ or "").strip().splitlines()
            print(f"  {name:{width}}  {doc[0] if doc else ''}")
        return

    if args.all:
        for i, (name, fn) in enumerate(EXPERIMENTS.items(), 1):
            print(f"\n{'=' * 70}\n[{i}/{len(EXPERIMENTS)}] {name}\n{'=' * 70}\n")
            fn()
        return

    if not args.experiment:
        parser.error("pass --experiment/-e (see --list), or --all")

    print(f"Running {args.experiment}\n")
    EXPERIMENTS[args.experiment]()


if __name__ == "__main__":
    main()
