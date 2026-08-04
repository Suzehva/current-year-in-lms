"""Distributed alignment search for the year-type subspace (S3.4).

Figure 4 is a heatmap of interchange intervention accuracy (IIA) over token positions
and layers. Producing it takes two stages, because training one subspace per
(position, layer) cell is days of compute:

  1. train_year_subspace(position) for each of the 5 token positions, writing
     interchange accuracies under experiments/<run name>/
  2. plot_iia_heatmap() reads all five and draws the figure

The controls reuse the matrices trained at position 2, the token where the subspace
is localised.
"""

import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .half_year import MATH_PROMPTS, NON_YEAR_PROMPTS, run_half_year_analysis, run_half_year_evaluation
from .implicit import ImplicitDasExperimentV2
from .utils import compare_pt_files, garbage_collect
from ..constants import HF_CACHE_DIR

MODEL_ID = "allenai/OLMo-2-1124-7B"
REVISION = "main"
LAYERS = [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 31]
YEAR_RANGE = (1000, 4000)
TENSE_CUTOFF_YEAR = 2023
PROMPT_TEMPLATE = "In {year} there"

# Intervention position within "In {year} there", counted from the right.
TOKEN_POSITIONS = {
    1: " there",
    2: "(2nd year token)",
    3: "(1st year token)",
    4: "(space)",
    5: "In",
}

# The token at which the year-type subspace is localised; the controls evaluate
# the matrices trained here.
CONTROL_POSITION = 2

BASE_DIR = "."


def subspace_run_name(position: int) -> str:
    """Shared by the training runs and everything that reads their results."""
    return f"year_subspace_pos{position}"


def _results_file(position: int) -> Path:
    return Path(BASE_DIR) / "experiments" / subspace_run_name(position) / "interchange_accuracy_results.txt"


def _das(experiment_name: str, position: int, revision: str = REVISION) -> ImplicitDasExperimentV2:
    """The DAS configuration used by every run in this module."""
    return ImplicitDasExperimentV2(
        experiment_name=experiment_name,
        model_id=MODEL_ID,
        revision=revision,
        eval_year_holdout_ratio=0.23,
        year_range=YEAR_RANGE,
        prompt_templates=[(PROMPT_TEMPLATE, position)],
        layers=LAYERS,
        dimensions=[1],
        tense_cutoff_year=TENSE_CUTOFF_YEAR,
        same_tense_ratio=0.15,
        max_train=20480,
        max_correct_eval=1024,
        max_wrong_eval=1024,
        base_dir=BASE_DIR,
        model_dir=HF_CACHE_DIR,
    )


def train_year_subspace(position: int) -> None:
    """Train a 1-d subspace per layer at one token position, and score interchanges."""
    if position not in TOKEN_POSITIONS:
        raise ValueError(f"position must be one of {sorted(TOKEN_POSITIONS)}, got {position}")

    started = time.time()
    das = _das(subspace_run_name(position), position)
    das.create_data()
    das.create_base_source_dataset()
    das.train_and_eval_das_matrices(skip_training=False)
    das.das_compute_interchange_acc()

    das.write_and_print(f"Total runtime: {(time.time() - started) // 60:.2f} minutes")


def _read_iia_by_layer(position: int) -> dict[int, float]:
    """IIA per layer from a training run's results file."""
    path = _results_file(position)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the experiment acy_year_subspace_train first."
        )

    accuracies: dict[int, float] = {}
    in_section = False
    with open(path) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if "intervention_vs_target (correct splits only)" in line:
            in_section = True
            continue
        if not in_section:
            continue
        if line.startswith(("=", "Layer", "-")):
            continue
        if line.startswith("layer="):
            parts = line.split()
            if len(parts) >= 2:
                accuracies[int(parts[0].replace("layer=", ""))] = float(parts[1])
        if line.strip() == "" or (
            line.startswith("=") and i > 0 and not lines[i - 1].startswith("=")
        ):
            break
    return accuracies


def plot_iia_heatmap(outdir: Path) -> Path:
    """Figure 4: IIA per token position and layer."""
    font_size, tick_size = 20, 12
    plt.rcParams.update({
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": tick_size,
        "ytick.labelsize": tick_size,
        "legend.fontsize": font_size,
        "figure.titlesize": font_size,
    })

    positions = sorted(TOKEN_POSITIONS)
    data = np.zeros((len(LAYERS), len(positions)))
    for col, position in enumerate(positions):
        for layer, acc in _read_iia_by_layer(position).items():
            if layer in LAYERS:
                data[LAYERS.index(layer), col] = acc

    # x-axis runs right-to-left through the prompt, so reverse both together
    fig, ax = plt.subplots(figsize=(7, 6))
    hm = sns.heatmap(
        np.fliplr(data),
        xticklabels=[TOKEN_POSITIONS[p] for p in positions][::-1],
        yticklabels=LAYERS,
        cmap="Purples",
        vmin=0,
        vmax=1,
        cbar=True,
        cbar_kws={"label": "IIA"},
        linewidths=0,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Layer", fontsize=font_size)
    ax.tick_params(axis="x", rotation=45, labelsize=tick_size)
    ax.tick_params(axis="y", labelsize=tick_size, labelrotation=0)
    ax.invert_yaxis()
    plt.setp(ax.get_yticklabels(), rotation=0, ha="right", va="center")
    cbar = hm.collections[0].colorbar
    cbar.set_label("IIA", fontsize=font_size)
    cbar.ax.tick_params(labelsize=tick_size)
    plt.tight_layout()

    outpath = outdir / "intervention_position_heatmap.png"
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {outpath}")
    return outpath


def eval_non_year_entities() -> None:
    """Control: interchange year representations with non-numeric, non-year entities."""
    name = "subspace_control_non_year_entities"
    run_half_year_evaluation(
        source_experiment_name=subspace_run_name(CONTROL_POSITION),
        experiment_name=name,
        model_id=MODEL_ID,
        revision=REVISION,
        layers=LAYERS,
        dimensions=[1],
        non_year_prompts=NON_YEAR_PROMPTS,
        year_range=YEAR_RANGE,
        tense_cutoff_year=TENSE_CUTOFF_YEAR,
        num_years_per_non_year=100,
        random_seed=0,
    )
    run_half_year_analysis(name)


def eval_non_year_numbers() -> None:
    """Control: interchange with four-digit numbers used in arithmetic, not as years."""
    name = "subspace_control_non_year_numbers"
    run_half_year_evaluation(
        source_experiment_name=subspace_run_name(CONTROL_POSITION),
        experiment_name=name,
        model_id=MODEL_ID,
        revision=REVISION,
        layers=LAYERS,
        dimensions=[1],
        non_year_prompts=MATH_PROMPTS,
        # run_half_year_evaluation defaults to prompt_type='non_year', which derives the
        # implied tense from the model's own continuation and drops any prompt whose
        # continuation is not one of was/were/is/are/will. MATH_PROMPTS end in "is" and the
        # model continues with a *number*, so all nine were dropped and the control died on an
        # empty dataset. The 'math' branch is written for exactly these prompts: it takes the
        # year-like number in the second-to-last word and derives the tense from that instead.
        prompt_type="math",
        year_range=YEAR_RANGE,
        tense_cutoff_year=TENSE_CUTOFF_YEAR,
        num_years_per_non_year=100,
        random_seed=0,
    )
    run_half_year_analysis(name)


def eval_random_subspace() -> None:
    """Control: interchange a randomly chosen 1-d subspace instead of the DAS-learned one."""
    started = time.time()
    das = _das("subspace_control_random_subspace", CONTROL_POSITION)
    das.create_data()
    das.create_base_source_dataset()
    das.train_and_eval_das_matrices(skip_training=False, use_random_subspace=True)
    das.das_compute_interchange_acc()
    das.write_and_print(f"Total runtime: {(time.time() - started) // 60:.2f} minutes")


def eval_randomly_initialized_model() -> None:
    """Control: run DAS on OLMo2-7B with randomly initialised weights.

    Builds the dataset with the pretrained model (so the target labels are the ones
    the trained model produces), frees it, then trains against random weights.
    """
    started = time.time()
    name = "subspace_control_random_init"

    das_data = _das(name, CONTROL_POSITION)
    das_data.create_data()
    das_data.create_base_source_dataset()
    das_data.model = None
    das_data.tokenizer = None
    garbage_collect()
    del das_data

    das_model = _das(name, CONTROL_POSITION, revision="random-init")
    das_model.update_output_labels()
    das_model.train_and_eval_das_matrices(skip_training=False)
    das_model.das_compute_interchange_acc()
    das_model.write_and_print(f"Total runtime: {(time.time() - started) // 60:.2f} minutes")


def _copy_trained_matrices(src_run: str, dst_run: str) -> int:
    """Copy trained DAS matrices from one experiment folder to another.

    Used by the controls that evaluate an already-trained subspace instead of training
    their own. Returns the number of files copied.
    """
    src = Path(BASE_DIR) / "experiments" / src_run / "trained_das_output"
    dst = Path(BASE_DIR) / "experiments" / dst_run / "trained_das_output"
    if not src.is_dir():
        raise FileNotFoundError(
            f"No trained subspace at {src}. Run acy_year_subspace_train first: this control "
            f"evaluates the subspace trained at position {CONTROL_POSITION}, it does not train one."
        )
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in sorted(src.iterdir()):
        if f.is_file() and f.suffix in (".pt", ".json"):
            shutil.copy2(f, dst / f.name)
            copied += 1
    if copied == 0:
        raise FileNotFoundError(f"{src} contains no .pt/.json matrices to reuse")
    return copied


def eval_uppercase_template() -> None:
    """Control: reuse the trained subspace on an uppercase template (IN [year] THERE).

    Evaluation only: the subspace is the one trained at CONTROL_POSITION, so the
    assertion checks the loaded matrices really are those.
    """
    started = time.time()
    name = "subspace_control_uppercase"
    das = _das(name, CONTROL_POSITION)
    das.create_data()
    das.create_base_source_dataset(make_upper=True)

    # This control evaluates the CONTROL_POSITION subspace on an uppercase template, so it
    # must reuse those matrices rather than train its own. The other reuse-based controls get
    # them via run_half_year_evaluation(source_experiment_name=...); this one calls _das()
    # directly, which points scr_model_dir at its *own* (empty) folder. Copy them in, so the
    # assertion below has something to compare and skip_training=True has something to load.
    _copy_trained_matrices(subspace_run_name(CONTROL_POSITION), name)

    assert compare_pt_files(
        layer=8,
        dimension=1,
        folder_a=name,
        folder_b=subspace_run_name(CONTROL_POSITION),
    ), "uppercase run is not using the subspace trained at the control position"
    das.train_and_eval_das_matrices(skip_training=True)
    das.das_compute_interchange_acc()
    das.write_and_print(f"Total runtime: {(time.time() - started) // 60:.2f} minutes")
