"""ACY and ACYM against pre-training cutoff dates, across base LMs (Table 1, S3.2).

The associative current year (ACY) is the first year at which present/future verb
probability overtakes past. ACYM is the same at month granularity, using
"In {month} {year} there".

Models are processed one at a time and results are written after each, so an
interrupted sweep resumes where it stopped; delete the output file to start over.
"""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .constants import HF_CACHE_DIR, PAST_VERBS, PRESFUT_VERBS

YEARLY_PROMPT = "In {year} there"
MONTHLY_PROMPT = "In {month_year} there"

YEARS_YEARLY = list(range(1924, 2125))
# Narrower than the yearly range: 12x the forward passes per year.
YEARS_MONTHLY = list(range(1975, 2041))

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# (HF id, documented pre-training data cutoff year) for Table 1.
MODELS = [
    ("EleutherAI/pythia-1b-deduped", 2020),
    ("EleutherAI/pythia-1.4b-deduped", 2020),
    ("EleutherAI/pythia-6.9b-deduped", 2020),
    ("EleutherAI/gpt-neox-20b", 2020),
    ("EleutherAI/gpt-j-6b", 2020),
    ("allenai/OLMo-7B-hf", 2023),
    ("tiiuae/falcon-rw-7b", 2023),
    ("togethercomputer/RedPajama-INCITE-7B-Base", 2023),
    ("allenai/OLMo-2-0425-1B", 2023),
    ("allenai/OLMo-2-1124-7B", 2023),
    ("meta-llama/Llama-3.2-1B", 2023),
    ("meta-llama/Llama-3.2-3B", 2023),
    ("meta-llama/Llama-3.1-8B", 2023),
]


def _tense_probs(model, tokenizer, prompt: str, device) -> tuple[float, float]:
    """Total next-token probability on past and on present/future verbs."""
    # add_special_tokens is spelled out rather than left to the default because the three
    # ACY implementations in this repo disagree on it: this one (Table 1) keeps the BOS
    # token, while acy_distribution (Figure 1) and helpers.batched_next_token_probs
    # (Figure 2, Table 3) both pass False. That only changes the input for the three
    # Llama-3 tokenizers, which are the only ones here that prepend a BOS. Table 1's
    # published numbers were produced with BOS present, so the value is pinned to what it
    # already was -- this is a documentation change, not a behaviour change. See F-006.
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    inputs.pop("token_type_ids", None)  # not accepted by every model
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    probs = torch.softmax(logits, dim=-1)

    def total(verbs):
        out = 0.0
        for verb in verbs:
            # Leading space: the verb follows "there" in the prompt.
            ids = tokenizer(f" {verb}", add_special_tokens=False).input_ids
            if len(ids) != 1:
                # This used to take ids[0] whenever ids was non-empty, so a tokenizer that
                # split a verb would score only its first piece and report a wrong
                # probability with no warning. Every tokenizer in Table 1 gives exactly one
                # token per verb, so this is a guard against future ones, not a live fix.
                raise ValueError(
                    f"verb {verb!r} tokenizes to {len(ids)} tokens ({ids}) under "
                    f"{tokenizer.__class__.__name__}; the ACY sums one token per verb. "
                    "Add a multi-token scoring path before using this tokenizer."
                )
            out += probs[ids[0]].item()
        return out

    return total(PAST_VERBS), total(PRESFUT_VERBS)


def find_crossover_year(model, tokenizer, years, device) -> int | None:
    """First year where present/future verbs outweigh past ones."""
    for year in years:
        past, presfut = _tense_probs(model, tokenizer, YEARLY_PROMPT.format(year=year), device)
        if presfut > past:
            return year
    return None


def find_crossover_month(model, tokenizer, years, device) -> str | None:
    """First month where present/future verbs outweigh past ones, as "Month Year"."""
    for year in years:
        for month in MONTH_NAMES:
            month_year = f"{month} {year}"
            past, presfut = _tense_probs(
                model, tokenizer, MONTHLY_PROMPT.format(month_year=month_year), device
            )
            if presfut > past:
                return month_year
    return None


def crossover_years_across_models(outdir: Path) -> dict:
    """Table 1: ACY and ACYM per model, with the lag against its documented cutoff."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    output_file = outdir / "crossover_years.json"

    if output_file.exists():
        with open(output_file) as f:
            results = json.load(f)
        print(f"Resuming: {len(results['models'])} model(s) already done")
    else:
        results = {
            "metadata": {
                "prompt_yearly": YEARLY_PROMPT,
                "prompt_monthly": MONTHLY_PROMPT,
                "past_verbs": PAST_VERBS,
                "presfut_verbs": PRESFUT_VERBS,
                "year_range_yearly": [YEARS_YEARLY[0], YEARS_YEARLY[-1]],
                "year_range_monthly": [YEARS_MONTHLY[0], YEARS_MONTHLY[-1]],
            },
            "models": {},
        }

    for model_id, cutoff_year in MODELS:
        if model_id in results["models"]:
            print(f"{model_id}: already done, skipping")
            continue

        print(f"\n{'=' * 70}\n{model_id} (cutoff {cutoff_year})\n{'=' * 70}")
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, cache_dir=HF_CACHE_DIR,
        ).to(device)
        model.eval()

        acy = find_crossover_year(model, tokenizer, YEARS_YEARLY, device)
        acym = find_crossover_month(model, tokenizer, YEARS_MONTHLY, device)
        print(f"  ACY  {acy}\n  ACYM {acym}")

        results["models"][model_id] = {
            "data_cutoff_year": cutoff_year,
            "crossover_year": acy,
            "crossover_year_lag": None if acy is None else acy - cutoff_year,
            "crossover_month": acym,
        }
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nSaved {output_file}")
    return results
