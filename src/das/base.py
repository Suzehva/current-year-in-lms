# Base class for DAS (Distributed Alignment Search) experiments
# This class provides common functionality for different types of DAS experiments
"""
for every experiment made from base class, please
- dump config
- add split_to_dataset
"""

import json
import os
import re
import numpy as np
import random
import torch
from tqdm import tqdm
import collections
from abc import ABC, abstractmethod

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, get_linear_schedule_with_warmup
from datasets import Dataset
from .utils import generate_batched

import pyvene as pv
from .utils import (
    garbage_collect,
    get_multitask_dataloader,
    LowRankRotatedSpaceIntervention, get_intervention_config, train_intervention_step,
    remove_invalid_token_id, remove_all_forward_hooks,
    load_intervenable, compute_cross_entropy_loss
)

RANDOM_INIT_REVISION = "random-init"


class DASExperiment(ABC):
    """
    Base class for DAS experiments.
    
    Subclasses must implement:
    - eval_das(): Evaluates trained interventions
    """
    
    def __init__(self, 
                 experiment_name,           # experiment name
                 model_id, revision,        # model
                 base_dir, model_dir,       # file/dir details
                 layers, dimensions,        # intervention details
                 prompt_templates,          # list of (template_str, inv_position) tuples
                 random_seed=0,             # random seed
                 input_max_len=40,          # max input length
                 training_batch_size=64,    # training batch size
                 eval_batch_size=256,       # eval batch size
                 min_total_eval_samples=25, # minimum total eval samples
                 max_example_per_eval_split=24,  # max examples per eval split
                 max_example_per_split=20480,    # max examples per train split
                 ):
        
        # Experiment metadata
        self.experiment_name = re.sub(r'[^A-Za-z0-9._-]+', '_', experiment_name.strip())
        self.base_dir = base_dir
        self.model_dir = model_dir
        
        # Model configuration
        self.model_id = model_id
        self.revision = revision
        
        # Intervention configuration
        self.layers = layers
        self.dimensions = dimensions
        
        # Normalize and validate prompt templates
        if not prompt_templates:
            raise ValueError("prompt_templates cannot be empty - we need at least one template to perform interventions")
        
        # Convert list of tuples to dict format internally
        if isinstance(prompt_templates, list):
            # List of (template_str, inv_position) tuples
            templates_dict = {}
            for idx, item in enumerate(prompt_templates):
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError(f"Each template must be a tuple (template_str, inv_position), got: {item}")
                template_str, inv_position = item
                if not isinstance(template_str, str):
                    raise ValueError(f"Template string must be a string, got: {type(template_str)}")
                if not isinstance(inv_position, int):
                    raise ValueError(f"inv_position must be an int, got: {type(inv_position)}")
                templates_dict[f'template_{idx}'] = {'template': template_str, 'inv_position': inv_position}
            prompt_templates = templates_dict
        else:
            raise ValueError("prompt_templates must be a list of (template_str, inv_position) tuples")
        
        self.prompt_templates = prompt_templates  # dict: template_name -> {'template': str, 'inv_position': int}
        self.random_seed = random_seed
        
        # Training/eval parameters
        self.INPUT_MAX_LEN = input_max_len
        self.TRAINING_BATCH_SIZE = training_batch_size
        self.EVAL_BATCH_SIZE = eval_batch_size
        self.MIN_TOTAL_EVAL_SAMPLES = min_total_eval_samples
        self.MAX_EXAMPLE_PER_EVAL_SPLIT = max_example_per_eval_split
        self.MAX_EXAMPLE_PER_SPLIT = max_example_per_split
        
        # Setup directories
        self.base_dir += "/experiments"
        os.makedirs(f"{self.base_dir}/{self.experiment_name}", exist_ok=True)
        self.scr_model_dir = self.base_dir + f'/{self.experiment_name}/trained_das_output'
        os.makedirs(self.scr_model_dir, exist_ok=True)
        self.logs_file = self.base_dir + f'/{self.experiment_name}/logs.txt'
        
        self.write_and_print(f"Writing all info to {self.base_dir}/{self.experiment_name}")
        
        # Set random seed
        self._set_seed(self.random_seed)
        
        # Initialize model and tokenizer
        self.model, self.tokenizer = self._model_setup()
    
    def _set_seed(self, seed):
        """Set random seed for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Additional settings for full determinism
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        # For DataLoader workers
        def seed_worker(worker_id):
            worker_seed = seed + worker_id
            np.random.seed(worker_seed)
            random.seed(worker_seed)
        self._seed_worker = seed_worker
        # Store generator for DataLoader reproducibility
        self._dataloader_generator = torch.Generator()
        self._dataloader_generator.manual_seed(seed)
    
    def _model_setup(self):
        """Initialize model and tokenizer."""
        self.write_and_print(f"starting model setup for {self.model_id} {self.revision}")
        assert torch.cuda.is_available()  # need to run on cuda/GPU
        
        garbage_collect()
        
        # Tokenizer can come from pretrained even for random-init weights
        if self.revision == RANDOM_INIT_REVISION:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                padding_side='left',
                cache_dir=self.model_dir,
                trust_remote_code=True,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                padding_side='left',
                revision=self.revision,
                cache_dir=self.model_dir,
                trust_remote_code=True,
            )
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
        if self.revision == RANDOM_INIT_REVISION:
            # Build a model from config with random weights
            config = AutoConfig.from_pretrained(
                self.model_id,
                cache_dir=self.model_dir,
                trust_remote_code=True,
            )
            # Prefer initializing directly on GPU in bf16 to avoid large CPU RAM spikes
            # when constructing a 7B model with random weights.
            garbage_collect()
            config.torch_dtype = torch.bfloat16
            config.init_device = "cuda"
            # Allocate parameters on CUDA by default during init
            previous_default_device = torch.get_default_device()
            torch.set_default_device("cuda")
            model = AutoModelForCausalLM.from_config(
                config,
                trust_remote_code=True,
            )
            # Restore previous default device
            torch.set_default_device(previous_default_device)
            # Ensure dtype/device are correct even if init_device wasn't honored
            model = model.to(dtype=torch.bfloat16).to("cuda")
            self.write_and_print(f"initialized RANDOM model for {self.model_id} on cuda (dtype bfloat16)")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                revision=self.revision,
                low_cpu_mem_usage=True,
                device_map='auto',
                torch_dtype=torch.bfloat16,
                cache_dir=self.model_dir,
                trust_remote_code=True,
            )
            self.write_and_print(f"loaded model {self.model_id} from {self.model_dir}")
        model = model.eval()
        
        return (model, tokenizer)
    
    @abstractmethod
    def create_base_source_dataset(self):
        """
        Create base/source dataset for training interventions.
        Must be implemented by subclasses.
        
        Should set:
        - self.split_to_dataset
        """
        pass
    
    @abstractmethod
    def eval_das(self, intervenable, config, run_name):
        """
        Evaluate trained DAS intervention and save results.
        Must be implemented by subclasses.
        
        Args:
            intervenable: The trained intervenable model
            config: Configuration dictionary
            run_name: Name for saving results
            
        Returns:
            split_to_eval_metrics: Dictionary of evaluation metrics
        """
        pass
    
    def train_and_eval_das_matrices(self, skip_training=False, use_random_subspace=False):
        """Train and evaluate DAS interventions across layers and dimensions."""
        # Create SPLIT_TO_INV_LOCATIONS for each template
        SPLIT_TO_INV_LOCATIONS = {}
        for template_name, template_config in self.prompt_templates.items():
            SPLIT_TO_INV_LOCATIONS[template_config['template']] = {
                'max_input_length': self.INPUT_MAX_LEN,
                'inv_position': [self.INPUT_MAX_LEN - template_config['inv_position']]
            }
        
        if not hasattr(self, 'split_to_dataset') or self.split_to_dataset is None:
            split_to_dataset_path = f"{self.base_dir}/{self.experiment_name}/split_to_dataset.json"
            try:
                with open(split_to_dataset_path) as f:
                    split_to_dataset_json = json.load(f)
                    # Convert lists back to Dataset objects
                    self.split_to_dataset = {
                        split_name: Dataset.from_list(split_data) if isinstance(split_data, list) else split_data
                        for split_name, split_data in split_to_dataset_json.items()
                    }
                    self.write_and_print(f"Loaded split_to_dataset from {split_to_dataset_path}")
            except FileNotFoundError:
                self.write_and_print(f"Split_to_dataset file not found at {split_to_dataset_path}. Did you actually create a split_to_dataset?")
                self.create_base_source_dataset()
        
        self.eval_split_to_dataset = {k: v for k, v in self.split_to_dataset.items() if k.endswith('-eval')}
        self.model = self.model.eval()
        
        for inv_layer in [[i] for i in self.layers]:
            for inv_dim in self.dimensions:
                # train
                config = {
                    'regularization_coefficient': 0,
                    'intervention_dimension': inv_dim,
                    'max_output_tokens': 1,
                    'intervenable_config': {
                        'intervenable_layer': inv_layer,
                        'intervenable_representation_type': 'block_output',
                        'intervenable_unit': 'pos',
                        'max_number_of_units': 1,
                        'intervenable_interventions_type': LowRankRotatedSpaceIntervention,
                    },
                    'split_to_inv_locations': SPLIT_TO_INV_LOCATIONS,
                    'init_lr': 1e-4,
                }
                run_name = f"{self.model_id.replace('/', '_')}_{self.revision}_layer{inv_layer[0]}_dim{config['intervention_dimension']}"
                pt_save_path = os.path.join(self.scr_model_dir, f"{run_name}.pt")
                
                if not skip_training:
                    if os.path.exists(pt_save_path):
                        self.write_and_print(f"\nSkipping training (already exists): {pt_save_path}")
                        intervenable = load_intervenable(self.model, pt_save_path, config)
                    elif use_random_subspace:
                        self.write_and_print(f"\nCreating random subspace: {run_name}")
                        intervenable, intervenable_config = self.create_random_das(config)
                        torch.save({k: v.rotate_layer.weight for k, v in intervenable.interventions.items()}, pt_save_path)
                        self.write_and_print(f'Random subspace saved to {pt_save_path}')
                    else:
                        self.write_and_print(f"\nTraining: {run_name}")
                        intervenable, intervenable_config, loss_history = self.train_das(config)
                        torch.save({k: v.rotate_layer.weight for k, v in intervenable.interventions.items()}, pt_save_path)
                        self.write_and_print(f'Model saved to {pt_save_path}')
                    
                    garbage_collect()
                else:
                    intervenable = load_intervenable(self.model, pt_save_path, config)
                    self.write_and_print(f"Loaded intervenable from {pt_save_path}")
                
                garbage_collect()
                
                # Evaluate this trained intervention
                _ = self.eval_das(intervenable, config, run_name)
                remove_all_forward_hooks(intervenable)
    
    def create_random_das(self, config):
        """Create a random DAS subspace without training."""
        self.write_and_print("Creating random subspace (no training)")
        
        # Create Model with random initialization
        intervenable_config = get_intervention_config(
            type(self.model), config['intervenable_config']['intervenable_representation_type'],
            config['intervenable_config']['intervenable_layer'],
            config['intervenable_config']['intervenable_interventions_type'],
            intervention_dimension=config['intervention_dimension'])
        intervenable = pv.IntervenableModel(intervenable_config, self.model)
        intervenable.set_device("cuda")
        intervenable.disable_model_gradients()
        
        # Verify that the rotation layers are initialized
        for k, v in intervenable.interventions.items():
            assert isinstance(v, LowRankRotatedSpaceIntervention)
            self.write_and_print(f"Random rotation matrix shape for {k}: {v.rotate_layer.weight.shape}")
        
        return intervenable, intervenable_config
    
    def train_das(self, config):
        """Train DAS intervention using the training dataset."""
        # Use the single 'das-train' dataset
        train_dataset = self.split_to_dataset['das-train']
        self.write_and_print(f"#Training examples: {len(train_dataset)}")
        
        # Use template names as cause_tasks
        template_names = list(self.prompt_templates.keys())
        
        train_dataloader = get_multitask_dataloader(
            train_dataset,
            tokenizer=self.tokenizer,
            batch_size=self.TRAINING_BATCH_SIZE,
            prompt_max_length=self.INPUT_MAX_LEN,
            output_max_length=config['max_output_tokens'],
            cause_tasks=template_names,
            first_n=config['max_output_tokens'],
            seed=self.random_seed)
        
        # Create Model
        split_to_inv_locations = config['split_to_inv_locations']
        intervenable_config = get_intervention_config(
            type(self.model), config['intervenable_config']['intervenable_representation_type'],
            config['intervenable_config']['intervenable_layer'],
            config['intervenable_config']['intervenable_interventions_type'],
            intervention_dimension=config['intervention_dimension'])
        intervenable = pv.IntervenableModel(intervenable_config, self.model)
        intervenable.set_device("cuda")
        intervenable.disable_model_gradients()
        
        optimizer_params = []
        for k, v in intervenable.interventions.items():
            assert isinstance(v, LowRankRotatedSpaceIntervention)
            optimizer_params += [{'params': v.rotate_layer.parameters()}]
        
        optimizer = torch.optim.AdamW(
            optimizer_params, lr=config['init_lr'], weight_decay=0)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0,
            num_training_steps=int(10 * len(train_dataloader))
        )
        
        self.write_and_print(f"base model trainable parameters: {pv.count_parameters(intervenable.model)}")
        self.write_and_print(f"intervention trainable parameters: {intervenable.count_parameters()}")
        
        num_output_tokens = config['max_output_tokens']
        aggreated_stats = collections.defaultdict(list)
        epoch_iterator = tqdm(train_dataloader, desc="Train", position=0, leave=True)
        total_steps = len(train_dataloader)
        log_interval = max(1, total_steps // 10)  # Log ~10 times during training
        
        for step, inputs in enumerate(epoch_iterator):
            for k, v in inputs.items():
                if v is not None and isinstance(v, torch.Tensor):
                    inputs[k] = v.to("cuda")
            
            # Prepare position IDs from attention masks directly
            base_position_ids = inputs["base_attention_mask"].long().cumsum(-1) - 1
            base_position_ids.masked_fill_(inputs["base_attention_mask"] == 0, 1)
            source_position_ids = inputs["source_attention_mask"].long().cumsum(-1) - 1
            source_position_ids.masked_fill_(inputs["source_attention_mask"] == 0, 1)
            inputs['base_position_ids'] = base_position_ids
            inputs['source_position_ids'] = source_position_ids
            
            for key in inputs:
                if key in ('base_input_ids', 'source_input_ids', 'base_attention_mask', 'source_attention_mask', 'base_position_ids', 'source_position_ids'):
                    inputs[key] = inputs[key].to("cuda")
            
            counterfactual_outputs = train_intervention_step(
                intervenable, inputs, split_to_inv_locations, pad_token_id=self.tokenizer.pad_token_id)
            
            # Standard cross-entropy loss
            loss = compute_cross_entropy_loss(
                counterfactual_outputs.logits,
                inputs['target_labels'][:, :num_output_tokens],
                pad_token_id=self.tokenizer.pad_token_id,
                next_n_tokens=num_output_tokens,
            )
            aggreated_stats['loss'].append(loss.item())
            epoch_iterator.set_postfix({k: round(np.mean(aggreated_stats[k]), 2) for k in aggreated_stats})
            
            # Periodically log training progress
            if (step + 1) % log_interval == 0 or step == 0:
                current_avg_loss = np.mean(aggreated_stats['loss'])
                self.write_and_print(f"Step {step + 1}/{total_steps}: Average loss (over all steps so far) = {current_avg_loss:.4f}")
            
            if step < 3:
                self.write_and_print("\nTokens to intervene:")
                intervention_locations = [split_to_inv_locations[inputs["base_split"][i]]['inv_position'] for i in range(len(inputs["base_split"]))]
                source_intervention_locations = [split_to_inv_locations[inputs["source_split"][i]]['inv_position'] for i in range(len(inputs["base_split"]))]
                preview_n = min(3, len(inputs["base_split"]))
                self.write_and_print(f"base input: {inputs['base_input'][:3]}")
                self.write_and_print(f"source input: {inputs['source_input'][:3]}")
                self.write_and_print(f"Base intervention locations: {self.tokenizer.batch_decode([inputs['base_input_ids'][i][intervention_locations[i]] for i in range(preview_n)])}")
                self.write_and_print(f"Source intervention locations: {self.tokenizer.batch_decode([inputs['source_input_ids'][i][source_intervention_locations[i]] for i in range(preview_n)])}")
                self.write_and_print(f"Output Labels: {self.tokenizer.batch_decode(torch.argmax(counterfactual_outputs.logits[:, -num_output_tokens-1:-1], dim=-1)[:preview_n])}")
                self.write_and_print(f"Base Labels: {self.tokenizer.batch_decode(remove_invalid_token_id(inputs['base_labels'][:preview_n, :num_output_tokens], self.tokenizer.pad_token_id))}")
                source_label_decoded = inputs['source_label'][:preview_n]
                self.write_and_print(f"Source Labels: {source_label_decoded}")
                target_label_decoded = self.tokenizer.batch_decode(
                    remove_invalid_token_id(
                        inputs['target_labels'][:preview_n, :num_output_tokens],
                        self.tokenizer.pad_token_id
                    )
                )
                self.write_and_print(f"Target Labels: {target_label_decoded}")
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            intervenable.set_zero_grad()
        
        # Log final training statistics
        final_avg_loss = np.mean(aggreated_stats['loss'])
        self.write_and_print(f"\nTraining completed. Final average loss: {final_avg_loss:.4f}")
        self.write_and_print(f"Total training steps: {len(aggreated_stats['loss'])}")
        
        # Save training loss history to file
        loss_history = {
            'loss_per_step': aggreated_stats['loss'],
            'final_avg_loss': float(final_avg_loss),
            'total_steps': len(aggreated_stats['loss']),
        }
        
        return intervenable, intervenable_config, loss_history
    
    def das_compute_interchange_acc(self):
        """
        Compute validation accuracy across layers and dimensions, writing results to a file.
        Creates tables for all available metric types.
        """
        model_name = self.model_id.replace('/', '_')
        output_file = os.path.join(self.base_dir, self.experiment_name, "interchange_accuracy_results.txt")
        
        # First, collect all available metrics from one file to know what metrics exist
        sample_filename = f"{self.scr_model_dir}/{model_name}_{self.revision}_layer{self.layers[0]}_dim{self.dimensions[0]}.json"
        
        metric_types = set()
        if os.path.exists(sample_filename):
            with open(sample_filename) as f:
                sample_metrics = json.load(f)
            
            # Get all metric types (excluding metadata)
            for split_name, split_data in sample_metrics.items():
                if not split_name.startswith('_') and 'metrics' in split_data:
                    for metric_name in split_data['metrics'].keys():
                        if not metric_name.startswith('_'):
                            metric_types.add(metric_name)
        
        metric_types = sorted(list(metric_types))  # Sort for consistent ordering
        
        with open(output_file, 'w') as results_file:
            # Write header
            header_block = (
                f"Validation Accuracy Results\n" +
                "=" * 80 + "\n" +
                f"Model: {model_name}\n"
            )
            self.write_and_print(header_block)
            results_file.write(header_block)

            meta_block = (
                f"Revision: {self.revision}\n" +
                f"Layers: {self.layers}\n" +
                f"Dimensions: {self.dimensions}\n" +
                "=" * 80 + "\n\n"
            )
            self.write_and_print(meta_block)
            results_file.write(meta_block)

            # Create a table for each metric type and split type (correct and wrong)
            for split_type in ['correct', 'wrong']:
                split_label = split_type
                
                for metric_type in metric_types:
                    section_header = (
                        f"\n{'=' * 80}\n" +
                        f"Metric: {metric_type} ({split_label} splits only)\n" +
                        f"{'=' * 80}\n"
                    )
                    self.write_and_print(section_header)
                    results_file.write(section_header)
                    
                    # Write column headers
                    header = "Layer\t" + "\t".join([f"Dim={d}" for d in self.dimensions])
                    self.write_and_print(header + "\n")
                    results_file.write(header + "\n")
                    self.write_and_print("-" * 80 + "\n")
                    results_file.write("-" * 80 + "\n")
                    
                    # Process each layer
                    for layer_index in self.layers:
                        layer_accuracies = []
                        for intervention_dimension in self.dimensions:
                            filename = f"{self.scr_model_dir}/{model_name}_{self.revision}_layer{layer_index}_dim{intervention_dimension}.json"
                            
                            # Check if file exists, if not use placeholder
                            if not os.path.exists(filename):
                                layer_accuracies.append(float('nan'))
                                continue
                            
                            with open(filename) as f:
                                split_to_eval_metrics = json.load(f)
                            
                            # Compute mean accuracy for this metric on specified split type
                            metric_values = []
                            for k, v in split_to_eval_metrics.items():
                                if split_type in k and not k.startswith('_'):
                                    if 'metrics' in v and metric_type in v['metrics']:
                                        metric_values.append(v['metrics'][metric_type])
                            
                            accuracy = np.mean(metric_values).tolist() if len(metric_values) > 0 else float('nan')
                            layer_accuracies.append(accuracy)
                        
                        # Write the row
                        result_line = (
                            f"layer={layer_index} \t" +
                            "\t".join(map(lambda x: f"{x:.2f}" if not np.isnan(x) else "N/A", layer_accuracies))
                        )
                        self.write_and_print(result_line + "\n")
                        results_file.write(result_line + "\n")

            # Write final summary footer
            footer_block = ("\n" + "=" * 80 + "\n" + "All metrics computed\n" + "=" * 80 + "\n")
            self.write_and_print(footer_block)
            results_file.write(footer_block)

        self.write_and_print(f"\nResults saved to: {output_file}")
    
    
    def write_and_print(self, input):
        """Write to log file and self.write_and_print to console."""
        with open(self.logs_file, 'a') as f:
            f.write(str(input) + '\n')
        print(input)
    
    def update_output_labels(self):
        """
        Update split_to_dataset labels by generating new predictions from the model.
        Saves old labels as old_base_label and old_source_label, and replaces them
        with newly generated labels from the model.
        """
        split_to_dataset_path = f"{self.base_dir}/{self.experiment_name}/split_to_dataset.json"
        
        self.write_and_print(f"Loading split_to_dataset from {split_to_dataset_path}")
        with open(split_to_dataset_path, 'r') as f:
            split_to_dataset = json.load(f)
        
        # Collect all unique inputs that need new labels
        all_base_inputs = set()
        all_source_inputs = set()
        
        for split_name, examples in split_to_dataset.items():
            for example in examples:
                all_base_inputs.add(example['base_input'])
                all_source_inputs.add(example['source_input'])
        
        all_base_inputs = list(all_base_inputs)
        all_source_inputs = list(all_source_inputs)
        
        self.write_and_print(f"Generating new labels for {len(all_base_inputs)} unique base inputs")
        base_input_to_new_label = generate_batched(
            self.model,
            self.tokenizer,
            all_base_inputs,
            max_new_tokens=1,
            prompt_max_length=self.INPUT_MAX_LEN
        )
        
        self.write_and_print(f"Generating new labels for {len(all_source_inputs)} unique source inputs")
        source_input_to_new_label = generate_batched(
            self.model,
            self.tokenizer,
            all_source_inputs,
            max_new_tokens=1,
            prompt_max_length=self.INPUT_MAX_LEN
        )
        
        # Update all examples with new labels
        self.write_and_print("Updating labels in split_to_dataset")
        for split_name, examples in split_to_dataset.items():
            for example in examples:
                # Save old labels
                example['old_base_label'] = example['base_label']
                example['old_source_label'] = example['source_label']
                
                # Replace with new labels
                example['base_label'] = base_input_to_new_label[example['base_input']]
                example['source_label'] = source_input_to_new_label[example['source_input']]
        
        # Save updated dataset
        self.write_and_print(f"Saving updated split_to_dataset to {split_to_dataset_path}")
        with open(split_to_dataset_path, 'w') as f:
            json.dump(split_to_dataset, f, indent=2)
        
        self.split_to_dataset = {
            split_name: Dataset.from_list(split_data) if isinstance(split_data, list) else split_data
            for split_name, split_data in split_to_dataset.items()
        }

        self.write_and_print("Successfully updated all labels in split_to_dataset")

