# DAS experiment for implicit tense with marginal cross-entropy loss
# Supports multiple acceptable target tokens per example
# Simplified tense: past vs present_future only

import json
import os
import re
import numpy as np
import random
import torch
import collections
from tqdm import tqdm
from datasets import Dataset, Features, Value, Sequence

import pyvene as pv
from transformers import get_linear_schedule_with_warmup

from .base import DASExperiment
from .utils import (
    generate_batched,
    compute_marginal_cross_entropy_loss,
    get_multitask_dataloader_with_candidates,
    get_intervention_config,
    train_intervention_step,
    LowRankRotatedSpaceIntervention,
    remove_invalid_token_id,
    eval_with_interventions_batched_with_candidates,
)

# Constants
MAX_PRINTED_INTERCHANGES = 5

# Plot constants
PLOT_YEAR_MIN = 1000
PLOT_YEAR_MAX = 4000
PLOT_ALPHA_CORRECT_EVAL = 0.9
PLOT_ALPHA_WRONG_EVAL = 0.5
PLOT_ALPHA_DAS_TRAIN = 0.3

# Default values for constructor parameters
DEFAULT_TENSE_CUTOFF_YEAR = 2023
DEFAULT_SAME_TENSE_RATIO = 0.15

# Tense token sets
PAST_TENSE_TOKENS = ['was', 'were']
PRESENT_FUTURE_TENSE_TOKENS = ['is', 'are', 'will']

# Max candidates for marginal CE loss
MAX_CANDIDATES = 3

# Default limits for total samples
DEFAULT_MAX_TRAIN = 20480
DEFAULT_MAX_CORRECT_EVAL = 1024
DEFAULT_MAX_WRONG_EVAL = 1024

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


class ImplicitDasExperimentV2(DASExperiment):
    """
    DAS experiment with:
    - Simplified tense: past vs present_future (no separate present/future)
    - Marginal cross-entropy loss supporting multiple acceptable target tokens
    - Same-tense training examples to prevent shortcut learning
    - Held-out years for eval generalization
    """
    
    def __init__(self, 
                 experiment_name,
                 model_id, revision,
                 year_range, prompt_templates,
                 layers, dimensions,
                 base_dir, model_dir,
                 eval_year_holdout_ratio,
                 tense_cutoff_year,
                 same_tense_ratio,
                 max_train,
                 max_correct_eval,
                 max_wrong_eval,
                 random_seed=0,
                 ):
        
        # Initialize base class
        super().__init__(
            experiment_name=experiment_name,
            model_id=model_id,
            revision=revision,
            base_dir=base_dir,
            model_dir=model_dir,
            layers=layers,
            dimensions=dimensions,
            prompt_templates=prompt_templates,
            random_seed=random_seed,
            input_max_len=40,
            training_batch_size=64,
            eval_batch_size=256,
            min_total_eval_samples=25,
        )
        
        # Sample limits
        self.max_train = max_train
        self.max_correct_eval = max_correct_eval
        self.max_wrong_eval = max_wrong_eval
        
        # V2-specific attributes
        self.year_range = year_range
        self.prompt_template = list(self.prompt_templates.values())[0]['template']
        self.tense_cutoff_year = tense_cutoff_year
        self.eval_year_holdout_ratio = eval_year_holdout_ratio
        self.same_tense_ratio = same_tense_ratio
        
        # Tense definitions (simplified: past vs present_future)
        self.past_tense = PAST_TENSE_TOKENS
        self.present_future_tense = PRESENT_FUTURE_TENSE_TOKENS
        
        # Dump config
        config = {
            "model_id": self.model_id,
            "revision": self.revision,
            "year_range": self.year_range,
            "prompt_templates": self.prompt_templates,
            "tense_cutoff_year": self.tense_cutoff_year,
            "experiment_name": self.experiment_name,
            "layers": self.layers,
            "dimensions": self.dimensions,
            "random_seed": self.random_seed,
            "eval_year_holdout_ratio": self.eval_year_holdout_ratio,
            "same_tense_ratio": self.same_tense_ratio,
            "past_tense_tokens": self.past_tense,
            "present_future_tense_tokens": self.present_future_tense,
            "max_train": self.max_train,
            "max_correct_eval": self.max_correct_eval,
            "max_wrong_eval": self.max_wrong_eval,
        }
        with open(f"{self.base_dir}/{self.experiment_name}/config.json", "w") as f:
            json.dump(config, f, indent=2)
        self.write_and_print(f"Saved config to {f.name}")

    def get_tense(self, be_word):
        """
        Simplified tense detection: returns 'past' or 'present_future'.
        """
        be_word = be_word.strip().lower()
        if be_word in ('was', 'were', 'w'):
            return 'past'
        elif be_word in ('is', 'are', 'will'):
            return 'present_future'
        else:
            return 'UNRECOGNIZED'

    def get_target_candidates(self, source_tense):
        """
        Returns LIST of acceptable target tokens for a given source tense.
        All tokens include leading space for proper tokenization.
        """
        if source_tense == 'past':
            return [' ' + t for t in self.past_tense]  # [' was', ' were']
        elif source_tense == 'present_future':
            return [' ' + t for t in self.present_future_tense]  # [' is', ' are', ' will']
        else:
            return []

    def create_data(self):
        """
        Generate predictions for all years and categorize them.
        Creates intervention splits with held-out years for eval.
        """
        self._set_seed(self.random_seed)
        
        years = list(range(self.year_range[0], self.year_range[1]))
        prompts = [self.prompt_template.format(year=year) for year in years]
        
        # Generate predictions
        prompt_to_prediction = generate_batched(
            self.model, self.tokenizer, prompts, 
            max_new_tokens=1, prompt_max_length=self.INPUT_MAX_LEN
        )
        self.write_and_print(f"Finished generating predictions for {len(prompts)} prompts")
        
        # Create dictionary indexed by year
        predictions_dict = {year: prompt_to_prediction[prompt] for year, prompt in zip(years, prompts)}
        with open(f"{self.base_dir}/{self.experiment_name}/predictions.json", "w") as f:
            json.dump(predictions_dict, f, indent=2)
        self.write_and_print(f"Saved predictions to {f.name}")
        
        # Print prediction distribution
        output_counts = collections.Counter(v.strip() for v in predictions_dict.values())
        self.write_and_print(f"Prediction outputs across all prompts: {dict(output_counts)}")
        
        # Categorize years by tense correctness
        # Past: year < tense_cutoff_year and prediction in past_tense
        # Present_future: year >= tense_cutoff_year and prediction in present_future_tense
        total_past_years = {year for year in years if year < self.tense_cutoff_year}
        total_present_future_years = {year for year in years if year >= self.tense_cutoff_year}
        
        correct_past_years = {
            year for year in years
            if predictions_dict[year].strip().lower() in [t.lower() for t in self.past_tense]
            and year < self.tense_cutoff_year
        }
        correct_present_future_years = {
            year for year in years
            if predictions_dict[year].strip().lower() in [t.lower() for t in self.present_future_tense]
            and year >= self.tense_cutoff_year
        }
        
        # Wrong years: model predicts wrong tense for the year
        wrong_past_years = total_past_years - correct_past_years
        wrong_present_future_years = total_present_future_years - correct_present_future_years
        
        self.write_and_print(f"\nYear categorization:")
        self.write_and_print(f"  Correct past years (<{self.tense_cutoff_year}): {len(correct_past_years)}")
        self.write_and_print(f"  Correct present_future years (>={self.tense_cutoff_year}): {len(correct_present_future_years)}")
        self.write_and_print(f"  Wrong past years: {len(wrong_past_years)}")
        self.write_and_print(f"  Wrong present_future years: {len(wrong_present_future_years)}")
        
        # Save years info
        years_info = {
            "correct_past_years": sorted(list(correct_past_years)),
            "correct_present_future_years": sorted(list(correct_present_future_years)),
            "wrong_past_years": sorted(list(wrong_past_years)),
            "wrong_present_future_years": sorted(list(wrong_present_future_years)),
        }
        with open(f"{self.base_dir}/{self.experiment_name}/years_info.json", "w") as f:
            json.dump(years_info, f, indent=2)
        self.write_and_print(f"Saved years info to {f.name}")
        
        # Create prompts from correct years
        correct_past_years_list = sorted(list(correct_past_years))
        correct_present_future_years_list = sorted(list(correct_present_future_years))
        random.shuffle(correct_past_years_list)
        random.shuffle(correct_present_future_years_list)
        
        past_prompts = [self.prompt_template.format(year=year) for year in correct_past_years_list]
        present_future_prompts = [self.prompt_template.format(year=year) for year in correct_present_future_years_list]
        
        wrong_years_list = sorted(list(wrong_past_years | wrong_present_future_years))
        random.shuffle(wrong_years_list)
        wrong_prompts = [self.prompt_template.format(year=year) for year in wrong_years_list]
        
        self.write_and_print(f"\nPrompt counts:")
        self.write_and_print(f"  Past tense prompts: {len(past_prompts)}")
        self.write_and_print(f"  Present_future tense prompts: {len(present_future_prompts)}")
        self.write_and_print(f"  Wrong prompts: {len(wrong_prompts)}")
        
        # Save full prompts
        self.full_prompts = {
            "past_prompts": past_prompts,
            "present_future_prompts": present_future_prompts,
            "wrong_prompts": wrong_prompts,
        }
        with open(f"{self.base_dir}/{self.experiment_name}/full_prompts.json", "w") as f:
            json.dump(self.full_prompts, f, indent=2)
        self.write_and_print(f"Saved full prompts to {f.name}")
        
        # Create intervention splits with held-out years for eval
        self._create_intervention_split(past_prompts, present_future_prompts, wrong_prompts)
        
        # Build prompt-to-vars mapping
        template_string = self.prompt_templates[list(self.prompt_templates.keys())[0]]['template']
        self.intervention_prompt_to_vars = {}
        all_prompts_in_splits = set()
        for split_type in self.intervention_splits:
            for correctness in ('correct', 'wrong'):
                for prompt in self.intervention_splits[split_type].get(correctness, []):
                    all_prompts_in_splits.add(prompt)
        
        for prompt in all_prompts_in_splits:
            self.intervention_prompt_to_vars[prompt] = {
                'input': prompt,
                'label': prompt_to_prediction[prompt],
                'split': template_string,
            }

    def _create_intervention_split(self, past_prompts, present_future_prompts, wrong_prompts):
        """
        Create train/eval splits with held-out years for eval generalization.
        Stores prompts with their tense info for later use.
        """
        self.write_and_print(f"\nCreating intervention splits...")
        self.write_and_print(f"  Holdout ratio for eval: {self.eval_year_holdout_ratio}")
        
        # Split past prompts: train vs eval
        n_past_eval = max(1, int(len(past_prompts) * self.eval_year_holdout_ratio))
        past_eval_prompts = past_prompts[:n_past_eval]
        past_train_prompts = past_prompts[n_past_eval:]
        
        # Split present_future prompts: train vs eval
        n_pf_eval = max(1, int(len(present_future_prompts) * self.eval_year_holdout_ratio))
        present_future_eval_prompts = present_future_prompts[:n_pf_eval]
        present_future_train_prompts = present_future_prompts[n_pf_eval:]
        
        self.write_and_print(f"\nTrain split:")
        self.write_and_print(f"  Past prompts: {len(past_train_prompts)}")
        self.write_and_print(f"  Present_future prompts: {len(present_future_train_prompts)}")
        
        self.write_and_print(f"\nEval split (held-out years):")
        self.write_and_print(f"  Past prompts: {len(past_eval_prompts)}")
        self.write_and_print(f"  Present_future prompts: {len(present_future_eval_prompts)}")
        self.write_and_print(f"  Wrong prompts: {len(wrong_prompts)}")
        
        # Store with 'correct' and 'wrong' keys (correct combines past + present_future)
        self.intervention_splits = {
            'train': {
                'correct': past_train_prompts + present_future_train_prompts,
                'wrong': [],
            },
            'eval': {
                'correct': past_eval_prompts + present_future_eval_prompts,
                'wrong': wrong_prompts,
            },
        }
        
        # Also store the tense-specific lists for use in create_base_source_dataset
        self.train_past_prompts = past_train_prompts
        self.train_present_future_prompts = present_future_train_prompts
        self.eval_past_prompts = past_eval_prompts
        self.eval_present_future_prompts = present_future_eval_prompts
        
        # Save intervention splits
        out_path = f"{self.base_dir}/{self.experiment_name}/intervention_splits.json"
        with open(out_path, "w") as f:
            json.dump(self.intervention_splits, f, indent=2)
        self.write_and_print(f"Saved intervention splits to {out_path}")

    def create_base_source_dataset(self, make_upper=False):
        """
        Create training and eval datasets with:
        - ~85% different-tense examples (past ↔ present_future)
        - ~15% same-tense examples (to prevent shortcut learning)
        - Multiple target candidates for marginal CE loss
        
        Args:
            make_upper: If True, convert all prompts and labels to uppercase
                       (e.g., "was" -> "WAS", "In 2020 there" -> "IN 2020 THERE")
        """
        self._set_seed(self.random_seed)
        
        template_string = self.prompt_templates[list(self.prompt_templates.keys())[0]]['template']
        
        split_to_raw_example = collections.defaultdict(list)
        
        # Training data: combinations from train split
        train_past = self.train_past_prompts
        train_pf = self.train_present_future_prompts
        
        self.write_and_print(f"\nCreating training examples...")
        self.write_and_print(f"  Train past prompts: {len(train_past)}")
        self.write_and_print(f"  Train present_future prompts: {len(train_pf)}")
        
        # Different-tense examples: past ↔ present_future
        different_tense_examples = []
        
        # Past base, present_future source -> target = present_future candidates
        for base_prompt in train_past:
            for source_prompt in train_pf:
                base_vars = self.intervention_prompt_to_vars[base_prompt]
                source_vars = self.intervention_prompt_to_vars[source_prompt]
                source_tense = self.get_tense(source_vars['label'])
                target_candidates = self.get_target_candidates(source_tense)
                
                different_tense_examples.append({
                    "base_input": base_prompt,
                    "base_label": base_vars["label"],
                    "source_input": source_prompt,
                    "source_label": source_vars["label"],
                    "target_label_candidates": target_candidates,
                    "base_split": template_string,
                    "source_split": template_string,
                })
        
        # Present_future base, past source -> target = past candidates
        for base_prompt in train_pf:
            for source_prompt in train_past:
                base_vars = self.intervention_prompt_to_vars[base_prompt]
                source_vars = self.intervention_prompt_to_vars[source_prompt]
                source_tense = self.get_tense(source_vars['label'])
                target_candidates = self.get_target_candidates(source_tense)
                
                different_tense_examples.append({
                    "base_input": base_prompt,
                    "base_label": base_vars["label"],
                    "source_input": source_prompt,
                    "source_label": source_vars["label"],
                    "target_label_candidates": target_candidates,
                    "base_split": template_string,
                    "source_split": template_string,
                })
        
        self.write_and_print(f"  Different-tense examples available: {len(different_tense_examples)}")
        
        # Same-tense examples: past ↔ past, present_future ↔ present_future
        # Target = source tense (no change expected)
        
        # Past ↔ past
        past_past_examples = []
        for i, base_prompt in enumerate(train_past):
            for j, source_prompt in enumerate(train_past):
                if i != j:  # Don't use same prompt for base and source
                    base_vars = self.intervention_prompt_to_vars[base_prompt]
                    source_vars = self.intervention_prompt_to_vars[source_prompt]
                    source_tense = self.get_tense(source_vars['label'])
                    target_candidates = self.get_target_candidates(source_tense)
                    
                    past_past_examples.append({
                        "base_input": base_prompt,
                        "base_label": base_vars["label"],
                        "source_input": source_prompt,
                        "source_label": source_vars["label"],
                        "target_label_candidates": target_candidates,
                        "base_split": template_string,
                        "source_split": template_string,
                    })
        
        # Present_future ↔ present_future
        pf_pf_examples = []
        for i, base_prompt in enumerate(train_pf):
            for j, source_prompt in enumerate(train_pf):
                if i != j:
                    base_vars = self.intervention_prompt_to_vars[base_prompt]
                    source_vars = self.intervention_prompt_to_vars[source_prompt]
                    source_tense = self.get_tense(source_vars['label'])
                    target_candidates = self.get_target_candidates(source_tense)
                    
                    pf_pf_examples.append({
                        "base_input": base_prompt,
                        "base_label": base_vars["label"],
                        "source_input": source_prompt,
                        "source_label": source_vars["label"],
                        "target_label_candidates": target_candidates,
                        "base_split": template_string,
                        "source_split": template_string,
                    })
        
        all_same_tense = past_past_examples + pf_pf_examples
        random.shuffle(all_same_tense)
        self.write_and_print(f"  Same-tense examples available: {len(all_same_tense)}")
        
        # Sample from both pools to achieve the exact desired ratio
        # same_tense_ratio defines: n_same / (n_same + n_different) = same_tense_ratio
        # So: n_same / n_different = same_tense_ratio / (1 - same_tense_ratio)
        # We sample to achieve this ratio, limited by available examples
        target_ratio = self.same_tense_ratio / (1 - self.same_tense_ratio)  # same:different ratio
        
        n_different_available = len(different_tense_examples)
        n_same_available = len(all_same_tense)
        
        # Determine how many of each to use based on which is the limiting factor
        # If we use all different-tense, how many same-tense do we need?
        n_same_if_all_different = int(n_different_available * target_ratio)
        # If we use all same-tense, how many different-tense do we need?
        n_different_if_all_same = int(n_same_available / target_ratio) if target_ratio > 0 else n_different_available
        
        if n_same_if_all_different <= n_same_available:
            # We have enough same-tense examples to match all different-tense
            n_different_to_use = n_different_available
            n_same_to_use = n_same_if_all_different
        else:
            # Same-tense is the limiting factor
            n_same_to_use = n_same_available
            n_different_to_use = min(n_different_if_all_same, n_different_available)
        
        # Sample from each pool
        random.shuffle(different_tense_examples)
        sampled_different = different_tense_examples[:n_different_to_use]
        sampled_same = all_same_tense[:n_same_to_use]
        
        self.write_and_print(f"  Different-tense examples used: {len(sampled_different)}")
        self.write_and_print(f"  Same-tense examples used: {len(sampled_same)}")
        
        # Combine and shuffle training examples
        all_train_examples = sampled_different + sampled_same
        random.shuffle(all_train_examples)
        split_to_raw_example["das-train"] = all_train_examples
        
        actual_same_ratio = len(sampled_same) / len(all_train_examples) if len(all_train_examples) > 0 else 0
        self.write_and_print(f"  Total training examples: {len(all_train_examples)}")
        self.write_and_print(f"  Target same-tense ratio: {self.same_tense_ratio:.2%}")
        self.write_and_print(f"  Actual same-tense ratio: {actual_same_ratio:.2%}")
        
        # Eval data: use ONLY held-out years for both base and source
        # This tests true generalization to unseen years
        # Apply same_tense_ratio to eval data as well
        eval_past = self.eval_past_prompts
        eval_pf = self.eval_present_future_prompts
        eval_wrong = self.intervention_splits['eval'].get('wrong', [])
        
        self.write_and_print(f"\nCreating eval examples (using only held-out years for both base and source)...")
        self.write_and_print(f"  Eval past prompts: {len(eval_past)}")
        self.write_and_print(f"  Eval present_future prompts: {len(eval_pf)}")
        self.write_and_print(f"  Eval wrong prompts: {len(eval_wrong)}")
        
        # ===== CORRECT-EVAL: Different-tense examples =====
        correct_eval_different = []
        
        # Past base ↔ present_future source
        for source_prompt in eval_pf:
            source_vars = self.intervention_prompt_to_vars[source_prompt]
            source_tense = self.get_tense(source_vars['label'])
            target_candidates = self.get_target_candidates(source_tense)
            
            for base_prompt in eval_past:
                base_vars = self.intervention_prompt_to_vars[base_prompt]
                correct_eval_different.append({
                    "base_input": base_prompt,
                    "base_label": base_vars["label"],
                    "source_input": source_prompt,
                    "source_label": source_vars["label"],
                    "target_label_candidates": target_candidates,
                    "base_split": template_string,
                    "source_split": template_string,
                })
        
        # Present_future base ↔ past source
        for source_prompt in eval_past:
            source_vars = self.intervention_prompt_to_vars[source_prompt]
            source_tense = self.get_tense(source_vars['label'])
            target_candidates = self.get_target_candidates(source_tense)
            
            for base_prompt in eval_pf:
                base_vars = self.intervention_prompt_to_vars[base_prompt]
                correct_eval_different.append({
                    "base_input": base_prompt,
                    "base_label": base_vars["label"],
                    "source_input": source_prompt,
                    "source_label": source_vars["label"],
                    "target_label_candidates": target_candidates,
                    "base_split": template_string,
                    "source_split": template_string,
                })
        
        # ===== CORRECT-EVAL: Same-tense examples =====
        correct_eval_same = []
        
        # Past ↔ past
        for i, base_prompt in enumerate(eval_past):
            for j, source_prompt in enumerate(eval_past):
                if i != j:
                    base_vars = self.intervention_prompt_to_vars[base_prompt]
                    source_vars = self.intervention_prompt_to_vars[source_prompt]
                    source_tense = self.get_tense(source_vars['label'])
                    target_candidates = self.get_target_candidates(source_tense)
                    correct_eval_same.append({
                        "base_input": base_prompt,
                        "base_label": base_vars["label"],
                        "source_input": source_prompt,
                        "source_label": source_vars["label"],
                        "target_label_candidates": target_candidates,
                        "base_split": template_string,
                        "source_split": template_string,
                    })
        
        # Present_future ↔ present_future
        for i, base_prompt in enumerate(eval_pf):
            for j, source_prompt in enumerate(eval_pf):
                if i != j:
                    base_vars = self.intervention_prompt_to_vars[base_prompt]
                    source_vars = self.intervention_prompt_to_vars[source_prompt]
                    source_tense = self.get_tense(source_vars['label'])
                    target_candidates = self.get_target_candidates(source_tense)
                    correct_eval_same.append({
                        "base_input": base_prompt,
                        "base_label": base_vars["label"],
                        "source_input": source_prompt,
                        "source_label": source_vars["label"],
                        "target_label_candidates": target_candidates,
                        "base_split": template_string,
                        "source_split": template_string,
                    })
        
        # Sample correct-eval to achieve same_tense_ratio
        random.shuffle(correct_eval_different)
        random.shuffle(correct_eval_same)
        
        n_correct_diff = len(correct_eval_different)
        n_correct_same_needed = int(n_correct_diff * target_ratio)
        n_correct_same_to_use = min(n_correct_same_needed, len(correct_eval_same))
        
        correct_eval_examples = correct_eval_different + correct_eval_same[:n_correct_same_to_use]
        random.shuffle(correct_eval_examples)
        split_to_raw_example["correct-eval"] = correct_eval_examples
        
        actual_correct_same_ratio = n_correct_same_to_use / len(correct_eval_examples) if len(correct_eval_examples) > 0 else 0
        self.write_and_print(f"  Correct-eval different-tense: {n_correct_diff}")
        self.write_and_print(f"  Correct-eval same-tense: {n_correct_same_to_use}")
        self.write_and_print(f"  Correct-eval actual same-tense ratio: {actual_correct_same_ratio:.2%}")
        
        # ===== WRONG-EVAL: Different-tense and Same-tense examples =====
        # At least one of base or source has wrong model prediction
        wrong_eval_different = []
        wrong_eval_same = []
        
        all_eval_correct = eval_past + eval_pf
        eval_wrong_set = set(eval_wrong)
        
        for source_prompt in all_eval_correct + eval_wrong:
            source_vars = self.intervention_prompt_to_vars[source_prompt]
            source_tense = self.get_tense(source_vars['label'])
            
            if source_tense == 'UNRECOGNIZED':
                continue
            
            source_is_wrong = source_prompt in eval_wrong_set
            target_candidates = self.get_target_candidates(source_tense)
            
            for base_prompt in all_eval_correct + eval_wrong:
                base_vars = self.intervention_prompt_to_vars[base_prompt]
                base_tense = self.get_tense(base_vars['label'])
                
                if base_tense == 'UNRECOGNIZED':
                    continue
                
                base_is_wrong = base_prompt in eval_wrong_set
                
                # Skip if both are correct (that's the correct-eval set)
                if not base_is_wrong and not source_is_wrong:
                    continue
                
                # At least one of base or source is wrong
                example = {
                    "base_input": base_prompt,
                    "base_label": base_vars["label"],
                    "source_input": source_prompt,
                    "source_label": source_vars["label"],
                    "target_label_candidates": target_candidates,
                    "base_split": template_string,
                    "source_split": template_string,
                }
                
                if base_tense == source_tense:
                    wrong_eval_same.append(example)
                else:
                    wrong_eval_different.append(example)
        
        # Sample wrong-eval to achieve same_tense_ratio
        random.shuffle(wrong_eval_different)
        random.shuffle(wrong_eval_same)
        
        n_wrong_diff = len(wrong_eval_different)
        n_wrong_same_needed = int(n_wrong_diff * target_ratio)
        n_wrong_same_to_use = min(n_wrong_same_needed, len(wrong_eval_same))
        
        wrong_eval_examples = wrong_eval_different + wrong_eval_same[:n_wrong_same_to_use]
        random.shuffle(wrong_eval_examples)
        split_to_raw_example["wrong-eval"] = wrong_eval_examples
        
        actual_wrong_same_ratio = n_wrong_same_to_use / len(wrong_eval_examples) if len(wrong_eval_examples) > 0 else 0
        self.write_and_print(f"  Wrong-eval different-tense: {n_wrong_diff}")
        self.write_and_print(f"  Wrong-eval same-tense: {n_wrong_same_to_use}")
        self.write_and_print(f"  Wrong-eval actual same-tense ratio: {actual_wrong_same_ratio:.2%}")
        
        # Print example data
        if 'das-train' in split_to_raw_example and len(split_to_raw_example['das-train']) > 0:
            self.write_and_print(f"\nExample das-train: {split_to_raw_example['das-train'][0]}")
        
        if 'correct-eval' in split_to_raw_example and len(split_to_raw_example['correct-eval']) > 0:
            self.write_and_print(f"Example correct-eval: {split_to_raw_example['correct-eval'][0]}")
        
        if 'wrong-eval' in split_to_raw_example and len(split_to_raw_example['wrong-eval']) > 0:
            self.write_and_print(f"Example wrong-eval: {split_to_raw_example['wrong-eval'][0]}")
        
        # Save raw examples
        split_to_raw_example = dict(split_to_raw_example)
        with open(f"{self.base_dir}/{self.experiment_name}/split_to_raw_example.json", "w") as f:
            json.dump(split_to_raw_example, f, indent=2)
        self.write_and_print(f"Saved split_to_raw_example to {f.name}")
        
        # Shuffle each split
        for split in split_to_raw_example:
            random.shuffle(split_to_raw_example[split])
        
        # Count totals before limiting
        total_train = len(split_to_raw_example['das-train'])
        total_correct_eval = len(split_to_raw_example.get('correct-eval', []))
        total_wrong_eval = len(split_to_raw_example.get('wrong-eval', []))
        
        self.write_and_print(
            f"\nBEFORE LIMITING: "
            f"#Training examples={total_train} "
            f"#Correct eval examples={total_correct_eval} "
            f"#Wrong eval examples={total_wrong_eval}"
        )
        
        # Apply limits to each split
        train_examples = split_to_raw_example['das-train'][:self.max_train]
        
        correct_eval_examples = split_to_raw_example.get('correct-eval', [])
        random.shuffle(correct_eval_examples)
        correct_eval_examples = correct_eval_examples[:self.max_correct_eval]
        
        wrong_eval_examples = split_to_raw_example.get('wrong-eval', [])
        random.shuffle(wrong_eval_examples)
        wrong_eval_examples = wrong_eval_examples[:self.max_wrong_eval]
        
        # Create limited split_to_raw_example with simple keys
        limited_split_to_raw_example = {
            'das-train': train_examples,
            'correct-eval': correct_eval_examples,
            'wrong-eval': wrong_eval_examples,
        }
        
        # Apply uppercase transformation if requested
        if make_upper:
            self.write_and_print("\nApplying uppercase transformation to all prompts and labels...")
            
            def to_upper(s):
                # Special case: "were" becomes "W" instead of "WERE"
                if s.strip().lower() == 'were':
                    return ' W' if s.startswith(' ') else 'W'
                return s.upper()
            
            for split_name, examples in limited_split_to_raw_example.items():
                for example in examples:
                    example['base_input'] = example['base_input'].upper()
                    example['base_label'] = to_upper(example['base_label'])
                    example['source_input'] = example['source_input'].upper()
                    example['source_label'] = to_upper(example['source_label'])
                    example['target_label_candidates'] = [to_upper(c) for c in example['target_label_candidates']]
                    # Note: base_split and source_split are template keys for lookups, not uppercased
            self.write_and_print("Uppercase transformation complete (note: 'were' -> 'W').")
        
        # Create datasets
        split_to_dataset = {
            split: Dataset.from_list(examples, features=FEATURE_TYPES)
            for split, examples in limited_split_to_raw_example.items()
        }
        
        # Save as JSON
        split_to_dataset_serializable = {
            split_name: dataset.to_list()
            for split_name, dataset in split_to_dataset.items()
        }
        output_path = os.path.join(self.base_dir, self.experiment_name, "split_to_dataset.json")
        with open(output_path, "w") as f:
            json.dump(split_to_dataset_serializable, f, indent=2)
        self.write_and_print(f"Saved split_to_dataset as JSON with {len(split_to_dataset)} splits")
        
        actual_train_count = len(split_to_dataset.get('das-train', []))
        actual_correct_eval_count = len(split_to_dataset.get('correct-eval', []))
        actual_wrong_eval_count = len(split_to_dataset.get('wrong-eval', []))
        
        self.write_and_print(
            f"AFTER LIMITING: "
            f"#Training examples={actual_train_count} (max={self.max_train}) "
            f"#Correct eval examples={actual_correct_eval_count} (max={self.max_correct_eval}) "
            f"#Wrong eval examples={actual_wrong_eval_count} (max={self.max_wrong_eval})"
        )
        
        self.split_to_raw_example = limited_split_to_raw_example
        self.split_to_dataset = split_to_dataset
        
        # Print distributions
        target_counter = collections.Counter(
            label.strip() 
            for example in self.split_to_dataset['das-train'] 
            for label in example['target_label_candidates']
        )
        base_counter = collections.Counter(
            example['base_label'].strip() for example in self.split_to_dataset['das-train']
        )
        source_counter = collections.Counter(
            example['source_label'].strip() for example in self.split_to_dataset['das-train']
        )
        self.write_and_print(f"Target label distribution in training: {target_counter}")
        self.write_and_print(f"Base label distribution in training: {base_counter}")
        self.write_and_print(f"Source label distribution in training: {source_counter}")

    def train_das(self, config):
        """
        Train DAS intervention using marginal cross-entropy loss.
        Supports multiple acceptable target tokens.
        """
        train_dataset = self.split_to_dataset['das-train']
        self.write_and_print(f"#Training examples: {len(train_dataset)}")
        
        template_names = list(self.prompt_templates.keys())
        
        # Use dataloader with candidate support
        train_dataloader = get_multitask_dataloader_with_candidates(
            train_dataset,
            tokenizer=self.tokenizer,
            batch_size=self.TRAINING_BATCH_SIZE,
            prompt_max_length=self.INPUT_MAX_LEN,
            output_max_length=config['max_output_tokens'],
            cause_tasks=template_names,
            max_candidates=MAX_CANDIDATES,
            first_n=config['max_output_tokens'],
            seed=self.random_seed
        )
        
        # Create intervenable model
        split_to_inv_locations = config['split_to_inv_locations']
        intervenable_config = get_intervention_config(
            type(self.model), 
            config['intervenable_config']['intervenable_representation_type'],
            config['intervenable_config']['intervenable_layer'],
            config['intervenable_config']['intervenable_interventions_type'],
            intervention_dimension=config['intervention_dimension']
        )
        intervenable = pv.IntervenableModel(intervenable_config, self.model)
        intervenable.set_device("cuda")
        intervenable.disable_model_gradients()
        
        optimizer_params = []
        for k, v in intervenable.interventions.items():
            assert isinstance(v, LowRankRotatedSpaceIntervention)
            optimizer_params += [{'params': v.rotate_layer.parameters()}]
        
        optimizer = torch.optim.AdamW(optimizer_params, lr=config['init_lr'], weight_decay=0)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0,
            num_training_steps=int(10 * len(train_dataloader))
        )
        
        self.write_and_print(f"base model trainable parameters: {pv.count_parameters(intervenable.model)}")
        self.write_and_print(f"intervention trainable parameters: {intervenable.count_parameters()}")
        
        num_output_tokens = config['max_output_tokens']
        aggregated_stats = collections.defaultdict(list)
        epoch_iterator = tqdm(train_dataloader, desc="Train", position=0, leave=True)
        total_steps = len(train_dataloader)
        log_interval = max(1, total_steps // 10)
        
        for step, inputs in enumerate(epoch_iterator):
            for k, v in inputs.items():
                if v is not None and isinstance(v, torch.Tensor):
                    inputs[k] = v.to("cuda")
            
            # Prepare position IDs from attention masks directly
            # (prepare_inputs_for_generation requires cache_position in newer transformers)
            base_position_ids = inputs["base_attention_mask"].long().cumsum(-1) - 1
            base_position_ids.masked_fill_(inputs["base_attention_mask"] == 0, 1)
            source_position_ids = inputs["source_attention_mask"].long().cumsum(-1) - 1
            source_position_ids.masked_fill_(inputs["source_attention_mask"] == 0, 1)
            inputs['base_position_ids'] = base_position_ids
            inputs['source_position_ids'] = source_position_ids
            
            for key in inputs:
                if key in ('base_input_ids', 'source_input_ids', 'base_attention_mask', 
                          'source_attention_mask', 'base_position_ids', 'source_position_ids'):
                    inputs[key] = inputs[key].to("cuda")
            
            counterfactual_outputs = train_intervention_step(
                intervenable, inputs, split_to_inv_locations, 
                pad_token_id=self.tokenizer.pad_token_id
            )
            
            # Use marginal cross-entropy loss with candidate targets
            # target_labels_candidates shape: [B, N, K]
            candidate_ids = inputs['target_labels_candidates'][:, :num_output_tokens, :].to("cuda")
            
            loss = compute_marginal_cross_entropy_loss(
                counterfactual_outputs.logits,
                candidate_ids,
                next_n_tokens=num_output_tokens,
            )
            
            aggregated_stats['loss'].append(loss.item())
            epoch_iterator.set_postfix({k: round(np.mean(aggregated_stats[k]), 2) for k in aggregated_stats})
            
            # Log progress
            if (step + 1) % log_interval == 0 or step == 0:
                current_avg_loss = np.mean(aggregated_stats['loss'])
                self.write_and_print(f"Step {step + 1}/{total_steps}: Average loss = {current_avg_loss:.4f}")
            
            # Debug printing for first few steps
            if step < 3:
                self.write_and_print("\nDebug info:")
                preview_n = min(3, inputs['base_input_ids'].shape[0])
                
                # Decode inputs from token IDs (skip padding tokens)
                base_inputs_decoded = self.tokenizer.batch_decode(inputs['base_input_ids'][:preview_n], skip_special_tokens=True)
                source_inputs_decoded = self.tokenizer.batch_decode(inputs['source_input_ids'][:preview_n], skip_special_tokens=True)
                self.write_and_print(f"Base inputs: {base_inputs_decoded}")
                self.write_and_print(f"Base Labels: {self.tokenizer.batch_decode(remove_invalid_token_id(inputs['base_labels'][:preview_n, :num_output_tokens], self.tokenizer.pad_token_id))}")

                self.write_and_print(f"Source inputs: {source_inputs_decoded}")
                self.write_and_print(f"Source Labels: {self.tokenizer.batch_decode(remove_invalid_token_id(inputs['source_labels'][:preview_n, :num_output_tokens], self.tokenizer.pad_token_id))}")
                
                # Print intervened tokens at intervention positions
                base_intervention_positions = [split_to_inv_locations[inputs["base_split"][i]]['inv_position'][0] for i in range(preview_n)]
                source_intervention_positions = [split_to_inv_locations[inputs["source_split"][i]]['inv_position'][0] for i in range(preview_n)]
                
                base_intervened_tokens = []
                source_intervened_tokens = []
                for i in range(preview_n):
                    base_pos = base_intervention_positions[i]
                    source_pos = source_intervention_positions[i]
                    base_token_id = inputs['base_input_ids'][i, base_pos].item()
                    source_token_id = inputs['source_input_ids'][i, source_pos].item()
                    base_intervened_tokens.append(self.tokenizer.decode([base_token_id]))
                    source_intervened_tokens.append(self.tokenizer.decode([source_token_id]))
                
                self.write_and_print(f"Base intervention positions: {base_intervention_positions}")
                self.write_and_print(f"Base intervened tokens: {base_intervened_tokens}")
                self.write_and_print(f"Source intervention positions: {source_intervention_positions}")
                self.write_and_print(f"Source intervened tokens: {source_intervened_tokens}")
                
                self.write_and_print(f"Output Labels: {self.tokenizer.batch_decode(torch.argmax(counterfactual_outputs.logits[:, -num_output_tokens-1:-1], dim=-1)[:preview_n])}")
                
                # Decode all target candidates from tensor [B, N, K] -> list of lists of strings
                # target_labels_candidates shape: [B, N, K] where K is max_candidates
                candidates_tensor = inputs['target_labels_candidates'][:preview_n]  # [preview_n, N, K]
                candidates_decoded = []
                for b in range(preview_n):
                    # Get first token position (N=0), decode each candidate
                    cands = [self.tokenizer.decode(candidates_tensor[b, 0, k].item()) 
                             for k in range(candidates_tensor.shape[2]) 
                             if candidates_tensor[b, 0, k].item() != -1]
                    candidates_decoded.append(cands)
                self.write_and_print(f"Target Candidates: {candidates_decoded}")
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            intervenable.set_zero_grad()
        
        final_avg_loss = np.mean(aggregated_stats['loss'])
        self.write_and_print(f"\nTraining completed. Final average loss: {final_avg_loss:.4f}")
        self.write_and_print(f"Total training steps: {len(aggregated_stats['loss'])}")
        
        loss_history = {
            'loss_per_step': aggregated_stats['loss'],
            'final_avg_loss': float(final_avg_loss),
            'total_steps': len(aggregated_stats['loss']),
        }
        
        return intervenable, intervenable_config, loss_history

    def eval_das(self, intervenable, config, run_name):
        """Evaluate trained DAS intervention and save results."""
        
        # All tenses as baselines
        all_tenses = self.past_tense + self.present_future_tense
        all_tenses_with_space = [(' ' + t) if not t.startswith(' ') else t for t in all_tenses]
        baseline_label_texts = all_tenses_with_space
        baseline_label_ids = [
            self.tokenizer.encode(tense, add_special_tokens=False)[0] 
            for tense in all_tenses_with_space
        ]
        
        self.write_and_print(f"Evaluating with multiple target candidates...")
        self.write_and_print(f"Computing baselines for all tenses: {all_tenses_with_space}")
        
        with torch.no_grad():
            split_to_eval_metrics = eval_with_interventions_batched_with_candidates(
                intervenable=intervenable,
                split_to_dataset=self.eval_split_to_dataset,
                split_to_inv_locations=config['split_to_inv_locations'],
                tokenizer=self.tokenizer,
                max_new_tokens=config['max_output_tokens'],
                max_input_length=self.INPUT_MAX_LEN,
                eval_batch_size=self.EVAL_BATCH_SIZE,
                max_candidates=MAX_CANDIDATES,
                baseline_label_ids=baseline_label_ids,
                baseline_label_texts=baseline_label_texts,
            )
        
        # Print detailed statistics
        self.write_and_print("\n" + "=" * 80)
        self.write_and_print("DETAILED PER-SPLIT STATISTICS")
        self.write_and_print("=" * 80)
        
        # Print train split info
        if hasattr(self, 'split_to_dataset') and 'das-train' in self.split_to_dataset:
            train_examples = self.split_to_dataset['das-train']
            num_examples = len(train_examples)
            self.write_and_print(f"\n'das-train':")
            self.write_and_print(f"  Number of examples: {num_examples}")
            if num_examples > 0:
                sample_count = min(MAX_PRINTED_INTERCHANGES, num_examples)
                self.write_and_print(f"  Sample examples (first {sample_count}):")
                if isinstance(train_examples, list):
                    preview_examples = train_examples[:sample_count]
                else:
                    preview_examples = [train_examples[i] for i in range(sample_count)]
                for idx, example in enumerate(preview_examples):
                    self.write_and_print(f"    Example {idx + 1}:")
                    for key, value in example.items():
                        self.write_and_print(f"      {key}: {value}")
        
        # Print correct-eval and wrong-eval splits
        for split_name in ['correct-eval', 'wrong-eval']:
            if split_name not in split_to_eval_metrics:
                continue
            split_data = split_to_eval_metrics[split_name]
            self.write_and_print(f"\n'{split_name}':")
            if 'metrics' in split_data:
                self.write_and_print(f"  Metrics:")
                for metric_name, metric_value in split_data['metrics'].items():
                    if not metric_name.startswith('_'):
                        self.write_and_print(f"    {metric_name}: {metric_value}")
            if 'interchanges' in split_data:
                num_interchanges = len(split_data['interchanges'])
                self.write_and_print(f"  Number of examples: {num_interchanges}")
                if num_interchanges > 0:
                    sample_count = min(MAX_PRINTED_INTERCHANGES, num_interchanges)
                    self.write_and_print(f"  Sample interchanges (first {sample_count}):")
                    for idx, example in enumerate(split_data['interchanges'][:sample_count]):
                        self.write_and_print(f"    Example {idx + 1}:")
                        for key, value in example.items():
                            self.write_and_print(f"      {key}: {value}")
        
        self.write_and_print("\n" + "=" * 80 + "\n")
        
        # Save results
        json_save_path = os.path.join(self.scr_model_dir, f"{run_name}.json")
        with open(json_save_path, 'w') as f:
            json.dump(split_to_eval_metrics, f, indent=2)
        self.write_and_print(f'Evaluation results saved to {json_save_path}')
        
        layer_index = config['intervenable_config']['intervenable_layer'][0]
        assert len(config['intervenable_config']['intervenable_layer']) == 1
        
        # Print metrics summary
        self.write_and_print(f"\nMetrics for layer={layer_index}, dim={config['intervention_dimension']}:")
        
        correct_iia = split_to_eval_metrics.get('correct-eval', {}).get('metrics', {}).get('intervention_vs_target', float('nan'))
        wrong_iia = split_to_eval_metrics.get('wrong-eval', {}).get('metrics', {}).get('intervention_vs_target', float('nan'))
        
        self.write_and_print(f"  intervention_vs_target (correct-eval): {correct_iia:.2f}")
        self.write_and_print(f"  intervention_vs_target (wrong-eval): {wrong_iia:.2f}")
        self.write_and_print("")
        
        # Compute mean IIA across both eval splits
        eval_iias = []
        if 'correct-eval' in split_to_eval_metrics:
            eval_iias.append(correct_iia)
        if 'wrong-eval' in split_to_eval_metrics:
            eval_iias.append(wrong_iia)
        mean_iia = np.mean(eval_iias) if len(eval_iias) > 0 else float('nan')
        
        self.write_and_print(f'\nMean IIA: {mean_iia:.4f}')
        self.write_and_print(f'Correct-eval IIA: {correct_iia:.4f}')
        self.write_and_print(f'Wrong-eval IIA: {wrong_iia:.4f}\n')
        
        return split_to_eval_metrics


    
    def get_tense_basis_for_layer_dim(self, layer, dim):
        """
        Load the learned tense subspace (rotation matrix) for a given layer and dimension.
        
        Args:
            layer: Layer number
            dim: Subspace dimension
            
        Returns:
            rotation_matrix: Tensor of shape [dim, embed_dim] defining the tense subspace
        """
        from .utils import load_rotation_matrix_for_layer_dim
        
        rotation_matrix = load_rotation_matrix_for_layer_dim(
            experiment_folder=self.experiment_name,
            model_id=self.model_id,
            revision=self.revision,
            layer=layer,
            dim=dim,
            base_experiments_dir=self.base_dir,
        )
        
        return rotation_matrix




