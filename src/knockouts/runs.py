"""Attention and MLP sublayer knockouts (S4.4).

Two causal-tracing sweeps, each zeroing one sublayer's output over five consecutive
layers at one token, then measuring how far the prediction moves:

  associative          tense shift magnitude (TSM) on "In [year] there"
  declarative (S4.4)   year shift magnitude (YSM) on the few-shot current-year prompts

Both compute one result file per (prompt, knockout mode) and then average. That
intermediate output is reused across runs: the sweeps are hundreds of forward passes
and the averaging step needs the per-prompt files anyway.
"""

import json
import os
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import KNOCKOUT_PROMPT_GROUPS
from .tense_shift import avg_and_plot_tense_triptych, metrics_for_one_prompt
from .year_shift import (
    avg_and_plot_tense_triptych_declarative,
    get_prompts_before_3digit,
    metrics_for_one_prompt_declarative,
)

MODEL_NAME = "allenai/OLMo-2-1124-7B"
NUM_CONSECUTIVE_LAYERS = 5
# Under experiments/ so it lands in the gitignored output tree, like the ROME/MEMIT
# caches. A bare relative name here put it in the repo root, untracked and one
# `git add -A` away from being committed.
CACHE_DIR = "experiments/knockout_cache"
PROMPTS_FILE = Path("data/knockout_prompts.json")

PAST_TOKENS = [" was", " were"]
PRESENT_TOKENS = [" is", " are", " will"]

# x-axis labels for the associative prompt "In [year] there"
ASSOCIATIVE_TOKEN_LABELS = [
    "In", "(space)", "(1st token of year)", "(2nd token of year)", "there",
]

# Token positions shared by all ten prompts in each declarative group; only these can
# be averaged across the group. The bracketed entries mark omitted few-shot examples.
DECLARATIVE_SHARED_TOKEN_POSITIONS = {
    "current_year_question": [0, "[1]", -7, -6, -5, -4, -3, -2, -1],
    "current_year_stated": [0, "[2]", -4, -3, -2, -1],
    "today_question": [0, "[3]", -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1],
    "today_stated": [0, "[4]", -8, -7, -6, -5, -4, -3, -2, -1],
}


def _load_model(device: str = "cuda"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return model, tokenizer


def associative_knockouts(outdir: Path) -> None:
    """TSM for attention and MLP knockouts on "In [year] there"."""
    save_dir = str(outdir)
    os.makedirs(save_dir, exist_ok=True)
    model, tokenizer = _load_model()

    with open(PROMPTS_FILE) as f:
        prompts = json.load(f)
    # equal numbers of past and present/future prompts, so the two panels are comparable
    n = min(len(prompts["past_prompts"]), len(prompts["present_future_prompts"]))
    past_prompts = prompts["past_prompts"][:n]
    present_prompts = prompts["present_future_prompts"][:n]
    print(f"{n} past + {n} present/future prompts")

    for knockout in ("both", "mhsa", "mlp"):
        for prompt in past_prompts + present_prompts:
            metrics_for_one_prompt(
                model=model,
                tokenizer=tokenizer,
                past_tokens=PAST_TOKENS,
                present_tokens=PRESENT_TOKENS,
                prompt=prompt,
                knockout=knockout,
                num_consecutive_layers=NUM_CONSECUTIVE_LAYERS,
                save_dir=save_dir,
                cache_dir=CACHE_DIR,
                make_plot=False,
                use_cache=True,
            )

    # include_both=False: the paper shows MLP and attention separately, not combined
    for group_prompts, group_name in ((past_prompts, "past"), (present_prompts, "present")):
        avg_and_plot_tense_triptych(
            group_prompts,
            group_name,
            save_dir,
            NUM_CONSECUTIVE_LAYERS,
            ASSOCIATIVE_TOKEN_LABELS,
            cache_dir=CACHE_DIR,
            include_both=False,
        )


def declarative_knockouts(outdir: Path) -> None:
    """S4.4: YSM for attention and MLP knockouts on the declarative prompts."""
    save_dir = str(outdir)
    os.makedirs(save_dir, exist_ok=True)
    model, tokenizer = _load_model()

    # candidate set D: three-digit year prefixes "100".."399"
    all_tokens = [str(i) for i in range(100, 400)]

    for category, token_positions in DECLARATIVE_SHARED_TOKEN_POSITIONS.items():
        print(f"\n=== {category} ===")
        category_prompts = get_prompts_before_3digit(
            KNOCKOUT_PROMPT_GROUPS[category], model, tokenizer,
        )
        for knockout in ("mhsa", "mlp"):
            for prompt in category_prompts:
                metrics_for_one_prompt_declarative(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    knockout=knockout,
                    num_consecutive_layers=NUM_CONSECUTIVE_LAYERS,
                    save_dir=save_dir,
                    cache_dir=CACHE_DIR,
                    all_tokens=all_tokens,
                    make_plot=False,
                    use_cache=True,
                    verbose=False,
                )
        avg_and_plot_tense_triptych_declarative(
            category_prompts,
            group_name=category,
            save_dir=save_dir,
            num_consecutive_layers=NUM_CONSECUTIVE_LAYERS,
            token_positions=token_positions,
            cache_dir=CACHE_DIR,
            include_both=False,
            # names the metric in the output filenames; the paper's figures use this one
            metric_key="top_vs_rest_p_diff_zero_if_top_outside",
            take_abs=True,
            mean_cmap="Blues",
            var_cmap="Reds",
            ddof=0,
            mean_vmin=0.0,
            mean_vmax=1.0,
            var_vmin=0.0,
            var_vmax=0.08,
            enforce_color_bounds=True,
        )
