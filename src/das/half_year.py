# Evaluation script for half-year/non-year intervention experiments
# Tests DAS matrices trained on year prompts using mixed year/non-year evaluation pairs
#
# NOTE: Target token is determined by BASE tense, NOT source tense.
# This differs from standard DAS evaluation where target = source tense.
# Rationale: We want to test if injecting non-year representations
# disrupts the year-based tense prediction of the base prompt.

import json
import os
import time
import random
import numpy as np
import torch
import collections
from tqdm import tqdm
from datasets import Dataset, Features, Value, Sequence

import pyvene as pv

from .utils import (
    garbage_collect,
    load_intervenable,
    get_intervention_config,
    LowRankRotatedSpaceIntervention,
    eval_with_interventions_batched_with_candidates,
    generate_batched,
)

from ..constants import HF_CACHE_DIR

# ============================================================================
# CONSTANTS
# ============================================================================

# Directory configuration
BASE_DIR = "."
MODEL_DIR = HF_CACHE_DIR
EXPERIMENTS_DIR = f"{BASE_DIR}/experiments"

# Year prompt template (same as in training)
YEAR_PROMPT_TEMPLATE = "In {year} there"
YEAR_PROMPT_INV_POSITION = 2  # Intervention position for year prompts

# Non-year prompts for evaluation
# These prompts have the same structure as year prompts but without a year
# the token right before the there is always used; it doesn't matter what the last token is actually
# NON_YEAR_PROMPTS CANNOT INCLUDE NUMBERS
NON_YEAR_PROMPTS = [
    "In summary there",
    "In Amsterdam there",
    "In water there",
    "In math there",
    "In theory there",
    "In general there",
    "In conclusion there",
    "In practice there",
    "In contrast there",
    "In reality there",
    "In essence there",
]


# ONLY ADD MATH PROMPTS FOR PAST TENSE
MATH_PROMPTS = [
    "16 * 1850 + 1953 is",  # gets the token 1953
    "4 - 3 + 1741 is",
    "100 + 200 + 1876 is",
    "2000 - 100 + 1492 is",
    "50 * 2 + 1066 is",
    "999 - 1 + 1789 is",
    "7 * 8 + 1945 is",
    "86828 + 4 - 2001 is",
    "3 * 63 + 1000 + 1998 is",
]

# Intervention position for non-year prompts (same structure as year prompts)
NON_YEAR_INV_POSITION = 2

# Tense tokens
PAST_TENSE_TOKENS = ['was', 'were']
PRESENT_FUTURE_TENSE_TOKENS = ['is', 'are', 'will']

# Default year range for evaluation
DEFAULT_YEAR_RANGE = (1000, 4000)
DEFAULT_TENSE_CUTOFF_YEAR = 2023

# Dataset feature types (matching ImplicitDasExperimentV2)
FEATURE_TYPES = Features(
    {
        "base_input": Value("string"),
        "base_label": Value("string"),
        "target_label_candidates": Sequence(Value("string")),
        "source_input": Value("string"),
        "source_label": Value("string"),
        "base_split": Value("string"),
        "source_split": Value("string"),
    }
)

# Batch sizes and limits
INPUT_MAX_LEN = 40
EVAL_BATCH_SIZE = 256
MAX_CANDIDATES = 3

# Default number of years to sample per non-year prompt
DEFAULT_NUM_YEARS_PER_NON_YEAR = 100

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def write_and_print(logs_file, text):
    """Write to log file and print to console."""
    with open(logs_file, 'a') as f:
        f.write(str(text) + '\n')
    print(text)


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Additional settings for full determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_tense(be_word):
    """
    Detect tense from a 'be' word.
    Returns 'past' or 'present_future'.
    """
    be_word = be_word.strip().lower()
    if be_word in ('was', 'were', 'w'):
        return 'past'
    elif be_word in ('is', 'are', 'will'):
        return 'present_future'
    else:
        return 'UNRECOGNIZED'


def get_target_candidates_from_tense(tense):
    """
    Returns LIST of acceptable target tokens for a given tense.
    All tokens include leading space for proper tokenization.
    """
    if tense == 'past':
        return [' ' + t for t in PAST_TENSE_TOKENS]
    elif tense == 'present_future':
        return [' ' + t for t in PRESENT_FUTURE_TENSE_TOKENS]
    else:
        return []


def get_expected_tense_from_year(year, tense_cutoff_year):
    """
    Get the expected tense for a given year.
    Past tense for years before cutoff, present_future for years after.
    """
    if year < tense_cutoff_year:
        return 'past'
    else:
        return 'present_future'


def extract_number_from_second_last_word(text):
    """
    Extract a number from the 2nd-to-last word in the prompt.
    Returns the number as int if found, None otherwise.
    
    Example: "16 * 1850 + 1953 is" -> 1953
    Example: "In summary there" -> None
    """
    words = text.split()
    if len(words) < 2:
        return None
    second_last_word = words[-2]
    if second_last_word.isdigit():
        return int(second_last_word)
    return None


def load_das_from_experiment(source_experiment_name, layer, dim, model, model_id, revision):
    """
    Load a DAS matrix from a different experiment folder.
    
    Args:
        source_experiment_name: Name of the experiment folder containing trained DAS matrices
        layer: Layer index
        dim: Intervention dimension
        model: The base model
        model_id: Model identifier (e.g., "allenai/OLMo-2-1124-7B")
        revision: Model revision (e.g., "main")
    
    Returns:
        intervenable: The loaded intervenable model with DAS matrices
    """
    model_name = model_id.replace('/', '_')
    pt_filename = f"{model_name}_{revision}_layer{layer}_dim{dim}.pt"
    pt_path = os.path.join(EXPERIMENTS_DIR, source_experiment_name, "trained_das_output", pt_filename)
    
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"DAS matrix file not found: {pt_path}")
    
    config = {
        'intervention_dimension': dim,
        'intervenable_config': {
            'intervenable_layer': [layer],
            'intervenable_representation_type': 'block_output',
            'intervenable_unit': 'pos',
            'max_number_of_units': 1,
            'intervenable_interventions_type': LowRankRotatedSpaceIntervention,
        },
    }
    
    intervenable = load_intervenable(model, pt_path, config)
    return intervenable


def model_setup(model_id, revision, model_dir, logs_file):
    """Initialize model and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    write_and_print(logs_file, f"Loading model {model_id} revision {revision}")
    assert torch.cuda.is_available(), "CUDA not available"
    
    garbage_collect()
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        padding_side='left',
        revision=revision,
        cache_dir=model_dir,
        trust_remote_code=True,
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        low_cpu_mem_usage=True,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        cache_dir=model_dir,
        trust_remote_code=True,
    )
    model = model.eval()
    
    write_and_print(logs_file, f"Model loaded successfully")
    return model, tokenizer


# ============================================================================
# DATASET CREATION
# ============================================================================

def create_half_year_eval_dataset(
    model, 
    tokenizer, 
    year_range, 
    tense_cutoff_year,
    non_year_prompts,
    num_years_per_non_year,
    logs_file,
    random_seed=0,
    prompt_type='non_year',
):
    """
    Create evaluation dataset with year/non-year prompt pairs.
    
    Args:
        prompt_type: Either 'non_year' or 'math'
            - 'non_year': Uses model prediction to determine tense. Creates both
                          year-base-nonyear-source AND nonyear-base-year-source configs.
            - 'math': Requires number in 2nd-to-last word position to determine tense.
                      Only creates year-base-math-source config.
    
    For both types, pairs are only created when tenses differ.
    Target = base tense.
    """
    set_seed(random_seed)
    
    write_and_print(logs_file, f"Prompt type: {prompt_type}")
    
    years = list(range(year_range[0], year_range[1]))
    year_prompts = [YEAR_PROMPT_TEMPLATE.format(year=year) for year in years]
    
    write_and_print(logs_file, f"Generating predictions for {len(year_prompts)} year prompts...")
    year_prompt_to_prediction = generate_batched(
        model, tokenizer, year_prompts,
        max_new_tokens=1, prompt_max_length=INPUT_MAX_LEN
    )
    
    write_and_print(logs_file, f"Generating predictions for {len(non_year_prompts)} non-year prompts...")
    non_year_prompt_to_prediction = generate_batched(
        model, tokenizer, non_year_prompts,
        max_new_tokens=1, prompt_max_length=INPUT_MAX_LEN
    )
    
    # Print prediction distributions
    year_pred_counts = collections.Counter(v.strip() for v in year_prompt_to_prediction.values())
    non_year_pred_counts = collections.Counter(v.strip() for v in non_year_prompt_to_prediction.values())
    write_and_print(logs_file, f"Year prompt predictions: {dict(year_pred_counts)}")
    write_and_print(logs_file, f"Non-year prompt predictions: {dict(non_year_pred_counts)}")
    
    # Group year prompts by tense (correctly predicted only)
    years_by_tense = {'past': [], 'present_future': []}
    for year in years:
        prompt = YEAR_PROMPT_TEMPLATE.format(year=year)
        pred = year_prompt_to_prediction[prompt].strip().lower()
        expected_tense = get_expected_tense_from_year(year, tense_cutoff_year)
        actual_tense = get_tense(pred)
        
        # Only keep years that are correctly predicted
        if expected_tense == actual_tense and actual_tense in years_by_tense:
            years_by_tense[actual_tense].append(year)
    
    write_and_print(logs_file, f"Past tense years available: {len(years_by_tense['past'])}")
    write_and_print(logs_file, f"Present_future tense years available: {len(years_by_tense['present_future'])}")
    
    # Shuffle years in each tense group
    random.shuffle(years_by_tense['past'])
    random.shuffle(years_by_tense['present_future'])
    
    # Build template string for split tracking
    year_template_string = YEAR_PROMPT_TEMPLATE
    non_year_template_string = "non_year_prompt"
    
    year_base_examples = []
    nonyear_base_examples = []
    
    # Determine implied tense for each non-year prompt based on prompt_type
    non_year_to_implied_tense = {}
    for non_year_prompt in non_year_prompts:
        if prompt_type == 'math':
            # MATH_PROMPTS: Require number in 2nd-to-last word
            extracted_number = extract_number_from_second_last_word(non_year_prompt)
            if extracted_number is None:
                write_and_print(logs_file, f"Skipping math prompt (no number in 2nd-to-last position): {non_year_prompt}")
                continue
            implied_tense = get_expected_tense_from_year(extracted_number, tense_cutoff_year)
            write_and_print(logs_file, f"Math prompt '{non_year_prompt}' -> extracted number {extracted_number} -> implied tense: {implied_tense}")
        else:
            # NON_YEAR_PROMPTS: Always use model's predicted tense
            non_year_pred = non_year_prompt_to_prediction[non_year_prompt]
            implied_tense = get_tense(non_year_pred.strip().lower())
            if implied_tense == 'UNRECOGNIZED':
                write_and_print(logs_file, f"Skipping non-year prompt (unrecognized model prediction): {non_year_prompt} -> {non_year_pred}")
                continue
            write_and_print(logs_file, f"Non-year prompt '{non_year_prompt}' -> model prediction '{non_year_pred.strip()}' -> implied tense: {implied_tense}")
        
        non_year_to_implied_tense[non_year_prompt] = implied_tense
    
    # For each non-year prompt, find year prompts with DIFFERENT tense
    for non_year_prompt, non_year_implied_tense in non_year_to_implied_tense.items():
        non_year_pred = non_year_prompt_to_prediction[non_year_prompt]
        
        # Get opposite tense (years with different tense than non-year's implied tense)
        opposite_tense = 'past' if non_year_implied_tense == 'present_future' else 'present_future'
        
        # Select year prompts with opposite tense
        available_years = years_by_tense[opposite_tense]
        selected_years = available_years[:num_years_per_non_year]
        
        if len(selected_years) == 0:
            write_and_print(logs_file, f"Warning: No {opposite_tense} years available for {non_year_prompt}")
            continue
        
        # Target candidates for each config
        target_candidates_year_base = get_target_candidates_from_tense(opposite_tense)
        target_candidates_nonyear_base = get_target_candidates_from_tense(non_year_implied_tense)
        
        for year in selected_years:
            year_prompt = YEAR_PROMPT_TEMPLATE.format(year=year)
            year_pred = year_prompt_to_prediction[year_prompt]
            
            # Config 1: Year as Base, Non-year as Source
            # Target = year tense (base tense) = opposite_tense
            year_base_examples.append({
                "base_input": year_prompt,
                "base_label": year_pred,
                "source_input": non_year_prompt,
                "source_label": non_year_pred,
                "target_label_candidates": target_candidates_year_base,
                "base_split": year_template_string,
                "source_split": non_year_template_string,
            })
            
            # Config 2: Non-year as Base, Year as Source (only for non_year prompt_type)
            if prompt_type == 'non_year':
                nonyear_base_examples.append({
                    "base_input": non_year_prompt,
                    "base_label": non_year_pred,
                    "source_input": year_prompt,
                    "source_label": year_pred,
                    "target_label_candidates": target_candidates_nonyear_base,
                    "base_split": non_year_template_string,
                    "source_split": year_template_string,
                })
    
    write_and_print(logs_file, f"Config 1 (year-base, nonyear-source): {len(year_base_examples)} examples")
    if prompt_type == 'non_year':
        write_and_print(logs_file, f"Config 2 (nonyear-base, year-source): {len(nonyear_base_examples)} examples")
        total_examples = len(year_base_examples) + len(nonyear_base_examples)
    else:
        total_examples = len(year_base_examples)
    write_and_print(logs_file, f"Total examples: {total_examples}")

    # Every prompt can be dropped by the tense-recognition filter above, which leaves an
    # empty example list. Dataset.from_list([]) then fails with an opaque schema mismatch
    # ("Keys mismatch ... {} (target)"), so say what actually went wrong instead.
    if not year_base_examples:
        raise ValueError(
            "No usable prompts survived filtering: every prompt produced an unrecognised "
            "model prediction, so there is nothing to evaluate. Check the prompt set and "
            "the tense-recognition filter."
        )

    # Create datasets
    split_to_dataset = {
        'year-base-nonyear-source': Dataset.from_list(year_base_examples, features=FEATURE_TYPES),
    }
    if prompt_type == 'non_year':
        split_to_dataset['nonyear-base-year-source'] = Dataset.from_list(nonyear_base_examples, features=FEATURE_TYPES)
    
    # Print examples
    if len(year_base_examples) > 0:
        write_and_print(logs_file, f"\nExample (year-base): {year_base_examples[0]}")
    if prompt_type == 'non_year' and len(nonyear_base_examples) > 0:
        write_and_print(logs_file, f"Example (nonyear-base): {nonyear_base_examples[0]}")
    
    return split_to_dataset, year_prompt_to_prediction, non_year_prompt_to_prediction


# ============================================================================
# EVALUATION
# ============================================================================

def eval_das_half_year(
    intervenable,
    split_to_dataset,
    tokenizer,
    logs_file,
    run_name,
    output_dir,
):
    """
    Evaluate DAS intervention on half-year dataset.
    """
    # Create intervention location mapping for both prompt types
    split_to_inv_locations = {
        YEAR_PROMPT_TEMPLATE: {
            'max_input_length': INPUT_MAX_LEN,
            'inv_position': [INPUT_MAX_LEN - YEAR_PROMPT_INV_POSITION],
        },
        "non_year_prompt": {
            'max_input_length': INPUT_MAX_LEN,
            'inv_position': [INPUT_MAX_LEN - NON_YEAR_INV_POSITION],
        },
    }
    
    # All tenses as baselines
    all_tenses = PAST_TENSE_TOKENS + PRESENT_FUTURE_TENSE_TOKENS
    all_tenses_with_space = [(' ' + t) if not t.startswith(' ') else t for t in all_tenses]
    baseline_label_ids = [
        tokenizer.encode(tense, add_special_tokens=False)[0]
        for tense in all_tenses_with_space
    ]
    
    write_and_print(logs_file, f"\nEvaluating with baseline tenses: {all_tenses_with_space}")
    
    with torch.no_grad():
        split_to_eval_metrics = eval_with_interventions_batched_with_candidates(
            intervenable=intervenable,
            split_to_dataset=split_to_dataset,
            split_to_inv_locations=split_to_inv_locations,
            tokenizer=tokenizer,
            max_new_tokens=1,
            max_input_length=INPUT_MAX_LEN,
            eval_batch_size=EVAL_BATCH_SIZE,
            max_candidates=MAX_CANDIDATES,
            baseline_label_ids=baseline_label_ids,
            baseline_label_texts=all_tenses_with_space,
        )
    
    # Print and save results
    write_and_print(logs_file, "\n" + "=" * 80)
    write_and_print(logs_file, "EVALUATION RESULTS")
    write_and_print(logs_file, "=" * 80)
    
    for split_name, split_data in split_to_eval_metrics.items():
        write_and_print(logs_file, f"\n{split_name}:")
        if 'metrics' in split_data:
            for metric_name, metric_value in split_data['metrics'].items():
                if not metric_name.startswith('_'):
                    write_and_print(logs_file, f"  {metric_name}: {metric_value:.4f}")
    
    # Save results
    json_save_path = os.path.join(output_dir, f"{run_name}.json")
    with open(json_save_path, 'w') as f:
        json.dump(split_to_eval_metrics, f, indent=2)
    write_and_print(logs_file, f"\nResults saved to {json_save_path}")
    
    return split_to_eval_metrics


def run_half_year_evaluation(
    source_experiment_name,
    experiment_name,
    model_id,
    revision,
    layers,
    dimensions,
    non_year_prompts,
    year_range,
    tense_cutoff_year,
    num_years_per_non_year,
    random_seed=0,
    prompt_type='non_year',
):
    """
    Run the half-year evaluation pipeline (evaluation only, no analysis).
    
    Creates JSON result files in trained_das_output/.
    Run run_half_year_analysis() separately to generate analysis files.
    
    Args:
        prompt_type: Either 'non_year' or 'math'
            - 'non_year': Uses model prediction for tense. Creates both configs.
            - 'math': Uses 2nd-to-last word number for tense. Only year-base-math-source.
    """
    time_start = time.time()
    
    # Setup output directory
    output_dir = os.path.join(EXPERIMENTS_DIR, experiment_name)
    os.makedirs(output_dir, exist_ok=True)
    
    trained_output_dir = os.path.join(output_dir, "trained_das_output")
    os.makedirs(trained_output_dir, exist_ok=True)
    
    logs_file = os.path.join(output_dir, "logs.txt")
    
    write_and_print(logs_file, f"=" * 80)
    write_and_print(logs_file, "HALF-YEAR EVALUATION EXPERIMENT")
    write_and_print(logs_file, f"=" * 80)
    write_and_print(logs_file, f"Source experiment: {source_experiment_name}")
    write_and_print(logs_file, f"Experiment name: {experiment_name}")
    write_and_print(logs_file, f"Model: {model_id} ({revision})")
    write_and_print(logs_file, f"Layers: {layers}")
    write_and_print(logs_file, f"Dimensions: {dimensions}")
    write_and_print(logs_file, f"Non-year prompts: {non_year_prompts}")
    write_and_print(logs_file, f"Year range: {year_range}")
    write_and_print(logs_file, f"Tense cutoff year: {tense_cutoff_year}")
    write_and_print(logs_file, f"Num years per non-year prompt: {num_years_per_non_year}")
    write_and_print(logs_file, f"Prompt type: {prompt_type}")
    write_and_print(logs_file, "")
    
    # Save config
    config = {
        "source_experiment_name": source_experiment_name,
        "experiment_name": experiment_name,
        "model_id": model_id,
        "revision": revision,
        "layers": layers,
        "dimensions": dimensions,
        "non_year_prompts": non_year_prompts,
        "year_range": year_range,
        "tense_cutoff_year": tense_cutoff_year,
        "num_years_per_non_year": num_years_per_non_year,
        "random_seed": random_seed,
        "prompt_type": prompt_type,
        "note": "math: only year-base-math-source. non_year: both configs. Target = base tense.",
    }
    with open(os.path.join(output_dir, "config.json"), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Load model
    model, tokenizer = model_setup(model_id, revision, MODEL_DIR, logs_file)
    
    # Create evaluation dataset
    write_and_print(logs_file, "\nCreating evaluation dataset...")
    split_to_dataset, year_preds, non_year_preds = create_half_year_eval_dataset(
        model=model,
        tokenizer=tokenizer,
        year_range=year_range,
        tense_cutoff_year=tense_cutoff_year,
        non_year_prompts=non_year_prompts,
        num_years_per_non_year=num_years_per_non_year,
        logs_file=logs_file,
        random_seed=random_seed,
        prompt_type=prompt_type,
    )
    
    # Save predictions
    with open(os.path.join(output_dir, "year_predictions.json"), 'w') as f:
        json.dump(year_preds, f, indent=2)
    with open(os.path.join(output_dir, "non_year_predictions.json"), 'w') as f:
        json.dump(non_year_preds, f, indent=2)
    
    # Save dataset
    split_to_dataset_serializable = {
        split_name: dataset.to_list()
        for split_name, dataset in split_to_dataset.items()
    }
    with open(os.path.join(output_dir, "split_to_dataset.json"), 'w') as f:
        json.dump(split_to_dataset_serializable, f, indent=2)
    write_and_print(logs_file, f"Saved dataset to {output_dir}/split_to_dataset.json")
    
    # Evaluate each layer/dimension combination
    for layer in layers:
        for dim in dimensions:
            write_and_print(logs_file, f"\n{'=' * 60}")
            write_and_print(logs_file, f"Evaluating Layer {layer}, Dimension {dim}")
            write_and_print(logs_file, f"{'=' * 60}")
            
            # Load DAS matrix from source experiment
            write_and_print(logs_file, f"Loading DAS matrix from {source_experiment_name}...")
            intervenable = load_das_from_experiment(
                source_experiment_name=source_experiment_name,
                layer=layer,
                dim=dim,
                model=model,
                model_id=model_id,
                revision=revision,
            )
            write_and_print(logs_file, "DAS matrix loaded successfully")
            
            # Run evaluation
            run_name = f"{model_id.replace('/', '_')}_{revision}_layer{layer}_dim{dim}"
            eval_das_half_year(
                intervenable=intervenable,
                split_to_dataset=split_to_dataset,
                tokenizer=tokenizer,
                logs_file=logs_file,
                run_name=run_name,
                output_dir=trained_output_dir,
            )
            
            # Clean up
            garbage_collect()
    
    total_seconds = time.time() - time_start
    write_and_print(logs_file, f"\nEvaluation complete. Total runtime: {total_seconds/60:.2f} minutes")
    write_and_print(logs_file, f"Results saved to: {trained_output_dir}")
    write_and_print(logs_file, f"\nRun run_half_year_analysis('{experiment_name}') to generate analysis files.")


def run_half_year_analysis(experiment_name):
    """
    Run analysis on half-year evaluation results.
    
    Reads JSON files from trained_das_output/ and generates:
    - per_prompt_accuracy_results.txt: Per non-year prompt accuracy breakdown
    - interchange_accuracy_results.txt: Summary table of all layers/dimensions
    
    Args:
        experiment_name: Name of the experiment folder containing evaluation results
    """
    output_dir = os.path.join(EXPERIMENTS_DIR, experiment_name)
    trained_output_dir = os.path.join(output_dir, "trained_das_output")
    
    # Load config to get experiment parameters
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    model_id = config["model_id"]
    revision = config["revision"]
    layers = config["layers"]
    dimensions = config["dimensions"]
    source_experiment_name = config["source_experiment_name"]
    prompt_type = config.get("prompt_type", "non_year")  # Default to non_year for backwards compat
    model_name = model_id.replace('/', '_')
    
    print(f"Running analysis for experiment: {experiment_name}")
    print(f"Layers: {layers}, Dimensions: {dimensions}, Prompt type: {prompt_type}")
    
    # Load all results from JSON files
    all_results = {}
    for layer in layers:
        for dim in dimensions:
            json_filename = f"{model_name}_{revision}_layer{layer}_dim{dim}.json"
            json_path = os.path.join(trained_output_dir, json_filename)
            
            if os.path.exists(json_path):
                with open(json_path, 'r') as f:
                    all_results[f"layer{layer}_dim{dim}"] = json.load(f)
            else:
                print(f"Warning: Missing results file: {json_path}")
    
    # ========================================================================
    # Generate interchange_accuracy_results.txt (summary table)
    # ========================================================================
    summary_output_file = os.path.join(output_dir, "interchange_accuracy_results.txt")
    
    with open(summary_output_file, 'w') as f:
        # Header
        f.write("Half-Year Evaluation Summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Revision: {revision}\n")
        f.write(f"Source Experiment: {source_experiment_name}\n")
        f.write(f"Prompt Type: {prompt_type}\n")
        f.write("=" * 80 + "\n\n")
        
        # Table 1: year-base-nonyear-source
        f.write("=" * 80 + "\n")
        f.write("Metric: intervention_vs_target (year-base-nonyear-source)\n")
        f.write("=" * 80 + "\n")
        f.write("Layer\t" + "\t".join([f"Dim={d}" for d in dimensions]) + "\n")
        f.write("-" * 80 + "\n")
        
        for layer in layers:
            row_values = []
            for dim in dimensions:
                key = f"layer{layer}_dim{dim}"
                if key in all_results:
                    val = all_results[key].get('year-base-nonyear-source', {}).get('metrics', {}).get('intervention_vs_target', float('nan'))
                    row_values.append(f"{val:.2f}" if not np.isnan(val) else "N/A")
                else:
                    row_values.append("N/A")
            f.write(f"layer={layer} \t" + "\t".join(row_values) + "\n")
        
        f.write("\n")
        
        # Table 2: nonyear-base-year-source (only for non_year prompt_type)
        if prompt_type == 'non_year':
            f.write("=" * 80 + "\n")
            f.write("Metric: intervention_vs_target (nonyear-base-year-source)\n")
            f.write("=" * 80 + "\n")
            f.write("Layer\t" + "\t".join([f"Dim={d}" for d in dimensions]) + "\n")
            f.write("-" * 80 + "\n")
            
            for layer in layers:
                row_values = []
                for dim in dimensions:
                    key = f"layer{layer}_dim{dim}"
                    if key in all_results:
                        val = all_results[key].get('nonyear-base-year-source', {}).get('metrics', {}).get('intervention_vs_target', float('nan'))
                        row_values.append(f"{val:.2f}" if not np.isnan(val) else "N/A")
                    else:
                        row_values.append("N/A")
                f.write(f"layer={layer} \t" + "\t".join(row_values) + "\n")
            
            f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("All metrics computed\n")
        f.write("=" * 80 + "\n")
    
    print(f"Summary table saved to: {summary_output_file}")
    
    # ========================================================================
    # Generate per_prompt_accuracy_results.txt
    # ========================================================================
    per_prompt_output_file = os.path.join(output_dir, "per_prompt_accuracy_results.txt")
    
    with open(per_prompt_output_file, 'w') as results_file:
        # Write header
        results_file.write("Per Non-Year Prompt Accuracy Results\n")
        results_file.write("=" * 80 + "\n")
        results_file.write(f"Model: {model_name}\n")
        results_file.write(f"Revision: {revision}\n")
        results_file.write(f"Source Experiment: {source_experiment_name}\n")
        results_file.write(f"Layers: {layers}\n")
        results_file.write(f"Dimensions: {dimensions}\n")
        results_file.write("=" * 80 + "\n\n")
        
        for layer in layers:
            for dim in dimensions:
                key = f"layer{layer}_dim{dim}"
                if key not in all_results:
                    continue
                
                results_file.write(f"\n--- Layer {layer}, Dimension {dim} ---\n")
                
                # For year-base-nonyear-source: non-year is SOURCE
                result_source = all_results[key].get('year-base-nonyear-source', {})
                if 'interchanges' in result_source:
                    interchanges = result_source['interchanges']
                    
                    # Group by source_input (non-year prompt)
                    prompt_to_correct = collections.defaultdict(list)
                    for interchange in interchanges:
                        non_year_prompt = interchange['source_input']
                        intervention_output = interchange['intervention_output'].strip()
                        target_candidates = [c.strip() for c in interchange['target_candidates'].split('|')]
                        is_correct = intervention_output in target_candidates
                        prompt_to_correct[non_year_prompt].append(is_correct)
                    
                    results_file.write("\nNon-year as SOURCE (year-base-nonyear-source):\n")
                    
                    for prompt in sorted(prompt_to_correct.keys()):
                        correct_list = prompt_to_correct[prompt]
                        acc = sum(correct_list) / len(correct_list) if correct_list else 0
                        results_file.write(f"  {prompt}: {acc:.4f} ({sum(correct_list)}/{len(correct_list)})\n")
                
                # For nonyear-base-year-source: non-year is BASE (only for non_year prompt_type)
                if prompt_type == 'non_year':
                    result_base = all_results[key].get('nonyear-base-year-source', {})
                    if 'interchanges' in result_base:
                        interchanges = result_base['interchanges']
                        
                        # Group by base_input (non-year prompt)
                        prompt_to_correct = collections.defaultdict(list)
                        for interchange in interchanges:
                            non_year_prompt = interchange['base_input']
                            intervention_output = interchange['intervention_output'].strip()
                            target_candidates = [c.strip() for c in interchange['target_candidates'].split('|')]
                            is_correct = intervention_output in target_candidates
                            prompt_to_correct[non_year_prompt].append(is_correct)
                        
                        results_file.write("\nNon-year as BASE (nonyear-base-year-source):\n")
                        
                        for prompt in sorted(prompt_to_correct.keys()):
                            correct_list = prompt_to_correct[prompt]
                            acc = sum(correct_list) / len(correct_list) if correct_list else 0
                            results_file.write(f"  {prompt}: {acc:.4f} ({sum(correct_list)}/{len(correct_list)})\n")
        
        # Write footer
        results_file.write("\n" + "=" * 80 + "\n")
        results_file.write("All per-prompt accuracies computed\n")
        results_file.write("=" * 80 + "\n")
    
    print(f"Per-prompt results saved to: {per_prompt_output_file}")
    print("Analysis complete.")

