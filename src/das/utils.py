import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
import copy
from transformers import LlamaTokenizerFast
import datasets
import numpy as np
import gc
import collections
import pyvene as pv
import re
from collections import OrderedDict
from torch.nn import CrossEntropyLoss
import hashlib
import os
import json

# ------------- module constants -----------
HASH_CHUNK_SIZE = 1024 * 1024  # 1 MB
EXPERIMENTS_BASE_DIR = "experiments"
TENSE_TOKEN_STRS = [" was", " were", " is", " are", " will"]
# -----------------------------------------



def compute_file_sha256(file_path: str, chunk_size: int = HASH_CHUNK_SIZE) -> str:
  """
  Compute SHA-256 digest of a file by reading in fixed-size chunks.
  """
  hasher = hashlib.sha256()
  with open(file_path, "rb") as infile:
    while True:
      chunk = infile.read(chunk_size)
      if not chunk:
        break
      hasher.update(chunk)
  
  return hasher.hexdigest()

def compare_pt_files_by_path(file_path_a: str, file_path_b: str) -> bool:
  """
  Return True if two .pt files are byte-identical (exact same contents).
  """
  return compute_file_sha256(file_path_a) == compute_file_sha256(file_path_b)

def compare_pt_files(layer: int,
                     dimension: int,
                     folder_a: str,
                     folder_b: str,
                     base_experiments_dir: str = EXPERIMENTS_BASE_DIR) -> bool:
  """
  Compare the .pt files for a given layer/dimension across two experiment folders.
  
  Each folder is expected to contain `trained_das_output/` with files named like:
    ..._layer{layer}_dim{dimension}.pt
  
  Returns True iff the two files are byte-identical.
  """
  trained_a = os.path.join(base_experiments_dir, folder_a, "trained_das_output")
  trained_b = os.path.join(base_experiments_dir, folder_b, "trained_das_output")
  
  suffix = f"_layer{layer}_dim{dimension}.pt"
  candidates_a = [f for f in os.listdir(trained_a) if f.endswith(suffix)]
  candidates_b = [f for f in os.listdir(trained_b) if f.endswith(suffix)]
  
  if len(candidates_a) != 1 or len(candidates_b) != 1:
    return False
  
  file_a = os.path.join(trained_a, candidates_a[0])
  file_b = os.path.join(trained_b, candidates_b[0])
  print(f"Comparing {file_a} and {file_b}")
  return compare_pt_files_by_path(file_a, file_b)

def garbage_collect():
  gc.collect()
  torch.cuda.empty_cache()

def compute_cross_entropy_loss(logits, labels, pad_token_id, next_n_tokens=1):
  """Computes cross-entropy loss over the last n tokens."""
  vocab_size = logits.shape[-1]
  labels = labels.clone()
  shift_logits = logits[..., -next_n_tokens - 1:-1, :].contiguous()
  shift_labels = labels[..., -next_n_tokens:].contiguous()
  shift_logits = shift_logits.view(-1, vocab_size)
  shift_labels = shift_labels.view(-1)
  shift_labels = shift_labels.to(shift_logits.device)
  shift_labels[shift_labels == pad_token_id] = -100
  loss = CrossEntropyLoss()(shift_logits, shift_labels)
  return loss


def compute_marginal_cross_entropy_loss(logits, candidate_ids, next_n_tokens=1):
  """
  Computes marginal cross-entropy loss: -log(sum_t p(t)) for acceptable tokens t.
  
  This allows multiple acceptable target tokens per position. The model satisfies
  the objective by assigning high probability to ANY valid token in the candidate set.
  
  Args:
    logits: [B, T, V] - model output logits
    candidate_ids: [B, N, K] - candidate token ids for each position, -1 for invalid slots
    next_n_tokens: number of tokens to compute loss over (usually 1)
    
  Returns:
    Scalar loss value
  """
  # Slice logits to the last N positions (same alignment as compute_cross_entropy_loss)
  sliced_logits = logits[..., -next_n_tokens - 1:-1, :].contiguous()  # [B, N, V]
  B, N, V = sliced_logits.shape
  K = candidate_ids.shape[-1]
  
  # Select candidate ids for the same last N positions
  cand_ids = candidate_ids[:, -N:, :]  # [B, N, K]
  valid = (cand_ids >= 0)  # [B, N, K] - mask for valid candidates
  safe_ids = cand_ids.clamp(min=0)  # Replace -1 with 0 for safe gather
  
  # Gather logits for candidate tokens
  # sliced_logits: [B, N, V], safe_ids: [B, N, K] -> gathered: [B, N, K]
  gathered = torch.gather(sliced_logits, dim=-1, index=safe_ids)
  
  # Mask invalid candidates with -inf so they don't contribute to logsumexp
  gathered = torch.where(valid, gathered, torch.full_like(gathered, float('-inf')))
  
  # Compute log P(any acceptable) = logsumexp over K - logsumexp over V
  log_num = torch.logsumexp(gathered, dim=-1)  # [B, N]
  log_den = torch.logsumexp(sliced_logits, dim=-1)  # [B, N]
  loss_per_pos = -(log_num - log_den)  # [B, N] - negative log probability
  
  # Only average over positions that have at least one valid candidate
  has_any = valid.any(dim=-1)  # [B, N]
  if has_any.any():
    loss = loss_per_pos[has_any].mean()
  else:
    loss = sliced_logits.new_tensor(0.0)
  
  return loss


def accuracy_pred_vs_pred(preds1, preds2, decimal_places=4):
  """
  Compute agreement between two sets of predictions (both logits).
  
  Args:
    preds1: list of logits tensors [B, seq, vocab]
    preds2: list of logits tensors [B, seq, vocab]
    decimal_places: number of decimal places to round to
    
  Returns:
    Float accuracy value
  """
  total, correct = 0, 0
  for logits1, logits2 in zip(preds1, preds2):
    ids1 = torch.argmax(logits1[:, -1:], dim=-1)
    ids2 = torch.argmax(logits2[:, -1:], dim=-1)
    
    if ids1.shape[0] == 0:
      continue
    
    matches = (ids1 == ids2)
    correct += matches.all(dim=-1).sum().item()
    total += len(ids1)
  
  return round(correct / total, decimal_places) if total > 0 else 0.0


def _generate_single_batch(
  pretrained_model,
  tokenizer,
  prompt_batch,
  max_length=None,
  prompt_max_length=32,
  max_new_tokens=None,
):
  if not max_new_tokens:
    assert max_length and prompt_max_length
    max_new_tokens = max_length - prompt_max_length
  input_batch = tokenizer(
    prompt_batch,
    return_tensors="pt",
    padding="max_length",
    max_length=prompt_max_length,
    truncation=True,
  )
  input_ids = input_batch["input_ids"].to(pretrained_model.device)
  attention_mask = input_batch["attention_mask"].to(pretrained_model.device)
  with torch.no_grad():
    outputs = pretrained_model.generate(
      input_ids,
      attention_mask=attention_mask,
      max_new_tokens=max_new_tokens,
      do_sample=False,
      num_return_sequences=1,
      return_dict_in_generate=False,
      pad_token_id=tokenizer.pad_token_id,
    )
  preds = [
    (prompt_batch[i], p)
    for i, p in enumerate(
      tokenizer.batch_decode(outputs, skip_special_tokens=True)
    )
  ]
  return preds


def generate_batched(
  pretrained_model,
  tokenizer,
  all_prompts,
  max_length=None,
  prompt_max_length=None,
  max_new_tokens=None,
  batch_size=32,
):
  pretrained_model = pretrained_model.eval()
  if prompt_max_length is None:
    # Estimate the max prompt length from the longest sequence in the batch.
    # This estimation assumes all sequences have similar token to character
    # ratio, which would not hold if some sequences are mostly English words,
    # while others are mostly digits, punctuations, etc.
    max_length_prompt = max(all_prompts, key=len)
    prompt_max_length = 8 * (
      len(tokenizer(max_length_prompt).input_ids) // 8 + 1
    )
    print("Set prompt_max_length=%d" % prompt_max_length)
  prompt_to_raw_outputs = []
  for batch_begin in tqdm(range(0, len(all_prompts), batch_size)):
    batch_prompts = all_prompts[batch_begin : batch_begin + batch_size]
    output_texts = _generate_single_batch(
      pretrained_model,
      tokenizer,
      batch_prompts,
      prompt_max_length=prompt_max_length,
      max_new_tokens=max_new_tokens,
      max_length=max_length,
    )
    prompt_to_raw_outputs.extend(output_texts)
  prompt_to_raw_outputs = {
    p: out[
      len(tokenizer.decode(tokenizer(p).input_ids, skip_special_tokens=True)) :
    ]
    for p, out in prompt_to_raw_outputs
  }
  return prompt_to_raw_outputs


# ============================================================================
# Core tokenization helpers (shared by all dataloader functions)
# ============================================================================

def _tokenize_input(tokenizer, text, max_length):
  """Tokenize a single input text with left padding."""
  tokens = tokenizer(
      text,
      padding="max_length",
      max_length=max_length,
      truncation=True,
      return_tensors="pt"
  )
  return tokens['input_ids'][0], tokens['attention_mask'][0]


def _tokenize_label(tokenizer, text, max_length, first_n):
  """Tokenize a label with right padding, return first_n tokens after offset."""
  padding_offset = get_label_offset(tokenizer)
  orig_padding_side = tokenizer.padding_side
  tokenizer.padding_side = 'right'
  tokens = tokenizer(
      text,
      padding="max_length",
      max_length=max_length,
      truncation=True,
      return_tensors="pt"
  )['input_ids'][0]
  tokenizer.padding_side = orig_padding_side
  return tokens[padding_offset:padding_offset + first_n]


def _tokenize_candidates(tokenizer, candidates, max_length, first_n, max_candidates):
  """Tokenize a list of candidate labels into [N, K] tensor."""
  padding_offset = get_label_offset(tokenizer)
  orig_padding_side = tokenizer.padding_side
  tokenizer.padding_side = 'right'
  
  candidate_ids = []
  for cand in candidates[:max_candidates]:
    cand_tokens = tokenizer(
        cand,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt"
    )['input_ids'][0]
    candidate_ids.append(cand_tokens[padding_offset:padding_offset + first_n])
  
  # Pad with -1 if fewer than max_candidates
  while len(candidate_ids) < max_candidates:
    candidate_ids.append(torch.full((first_n,), -1, dtype=torch.long))
  
  tokenizer.padding_side = orig_padding_side
  return torch.stack(candidate_ids, dim=-1)  # [N, K]


def _make_tokenize_fn(tokenizer, prompt_max_length, output_max_length, first_n,
                      use_candidates=False, max_candidates=3, keep_string_fields=True):
  """
  Factory function that creates a tokenize_example function.
  
  Args:
    use_candidates: If True, tokenize target_label_candidates instead of target_label
    keep_string_fields: If True, copy string fields to result for debugging
  """
  def tokenize_example(example):
    assert tokenizer.padding_side == 'left'
    result = {}
    
    # Tokenize base and source inputs
    result['base_input_ids'], result['base_attention_mask'] = _tokenize_input(
        tokenizer, example['base_input'], prompt_max_length)
    result['source_input_ids'], result['source_attention_mask'] = _tokenize_input(
        tokenizer, example['source_input'], prompt_max_length)
    
    # Tokenize base and source labels
    result['base_labels'] = _tokenize_label(
        tokenizer, example['base_label'], output_max_length, first_n)
    result['source_labels'] = _tokenize_label(
        tokenizer, example['source_label'], output_max_length, first_n)
    
    # Tokenize target (single or candidates)
    if use_candidates:
      result['target_labels_candidates'] = _tokenize_candidates(
          tokenizer, example['target_label_candidates'], 
          output_max_length, first_n, max_candidates)
      if keep_string_fields:
        result['target_label_candidates_str'] = '|'.join(example['target_label_candidates'])
        # Also preserve objective_target_label_candidates if present
        if 'objective_target_label_candidates' in example:
          result['objective_target_label_candidates_str'] = '|'.join(example['objective_target_label_candidates'])
    else:
      result['target_labels'] = _tokenize_label(
          tokenizer, example['target_label'], output_max_length, first_n)
    
    # Copy string fields for debugging/reporting
    if keep_string_fields:
      for key in ['base_input', 'base_label', 'source_input', 'source_label', 
                  'base_split', 'source_split']:
        if key in example:
          result[key] = example[key]
      if not use_candidates and 'target_label' in example:
        result['target_label'] = example['target_label']
    else:
      # Always keep split fields (needed for intervention locations)
      for key in ['base_split', 'source_split']:
        if key in example:
          result[key] = example[key]
    
    return result
  return tokenize_example


# ============================================================================
# Dataloader functions (now use shared tokenization)
# ============================================================================

def get_multitask_dataloader(eval_dataset, tokenizer, batch_size,
                             prompt_max_length, output_max_length,
                             cause_tasks, first_n=1, seed=0):
  """Create a dataloader for training with single target_label."""
  tokenize_fn = _make_tokenize_fn(
      tokenizer, prompt_max_length, output_max_length, first_n,
      use_candidates=False, keep_string_fields=True)
  
  eval_dataset = eval_dataset.map(tokenize_fn, load_from_cache_file=False, num_proc=1)
  eval_dataset = eval_dataset.with_format("torch")
  generator = torch.Generator()
  generator.manual_seed(seed)
  return DataLoader(eval_dataset, batch_size=batch_size, drop_last=True, shuffle=True, generator=generator)


def get_multitask_dataloader_with_candidates(eval_dataset, tokenizer, batch_size,
                                              prompt_max_length, output_max_length,
                                              cause_tasks, max_candidates=3, first_n=1, seed=0):
  """Create a dataloader for training with target_label_candidates."""
  tokenize_fn = _make_tokenize_fn(
      tokenizer, prompt_max_length, output_max_length, first_n,
      use_candidates=True, max_candidates=max_candidates, keep_string_fields=False)
  
  eval_dataset = eval_dataset.map(tokenize_fn, load_from_cache_file=False, num_proc=1)
  
  # Remove variable-length columns that can't be collated
  columns_to_keep = ['base_input_ids', 'base_attention_mask', 
                     'source_input_ids', 'source_attention_mask',
                     'base_labels', 'source_labels', 'target_labels_candidates',
                     'base_split', 'source_split']
  columns_to_remove = [col for col in eval_dataset.column_names if col not in columns_to_keep]
  eval_dataset = eval_dataset.remove_columns(columns_to_remove)
  
  eval_dataset = eval_dataset.with_format("torch")
  generator = torch.Generator()
  generator.manual_seed(seed)
  return DataLoader(eval_dataset, batch_size=batch_size, drop_last=True, shuffle=True, generator=generator)


def get_dataloader(eval_dataset, tokenizer, batch_size, prompt_max_length,
                   output_max_length, first_n=1, drop_last=False, shuffle=False, seed=0):
  """Create a dataloader for eval with single target_label."""
  tokenize_fn = _make_tokenize_fn(
      tokenizer, prompt_max_length, output_max_length, first_n,
      use_candidates=False, keep_string_fields=True)
  
  eval_dataset = eval_dataset.map(tokenize_fn, load_from_cache_file=False, num_proc=1)
  eval_dataset = eval_dataset.with_format("torch")
  generator = torch.Generator()
  generator.manual_seed(seed)
  return DataLoader(eval_dataset, batch_size=batch_size, drop_last=drop_last, shuffle=shuffle, generator=generator)


def get_dataloader_with_candidates(eval_dataset, tokenizer, batch_size,
                                   prompt_max_length, output_max_length,
                                   max_candidates=3, first_n=1, shuffle=False, seed=0):
  """Create a dataloader for eval with target_label_candidates."""
  tokenize_fn = _make_tokenize_fn(
      tokenizer, prompt_max_length, output_max_length, first_n,
      use_candidates=True, max_candidates=max_candidates, keep_string_fields=True)
  
  eval_dataset = eval_dataset.map(tokenize_fn, load_from_cache_file=False, num_proc=1)
  
  # Remove variable-length list fields that can't be collated
  columns_to_remove = []
  for col in ['target_label_candidates', 'objective_target_label_candidates']:
    if col in eval_dataset.column_names:
      columns_to_remove.append(col)
  if columns_to_remove:
    eval_dataset = eval_dataset.remove_columns(columns_to_remove)
  
  eval_dataset = eval_dataset.with_format("torch")
  generator = torch.Generator()
  generator.manual_seed(seed)
  return DataLoader(eval_dataset, batch_size=batch_size, drop_last=False, shuffle=shuffle, generator=generator)


def get_label_offset(tokenizer):
  if is_llama_tokenizer(tokenizer):
    return 3
  elif 'Llama-3' in tokenizer.name_or_path:
    # Tokenizer with the BOS token.
    return 1
  elif 'gemma' in tokenizer.name_or_path:
    # Tokenizer with the BOS token.
    return 1
  return 0

def is_llama_tokenizer(tokenizer):
  return isinstance(tokenizer, LlamaTokenizerFast)



def eval_with_interventions_batched_with_candidates(
  intervenable,
  split_to_dataset,
  split_to_inv_locations,
  tokenizer,
  max_new_tokens,
  max_input_length,
  eval_batch_size,
  max_candidates=3,
  baseline_label_ids=None,
  baseline_label_texts=None,
):
  """
  Evaluate with interventions on batched data, supporting multiple target candidates.
  
  Computes accuracy as: prediction matches ANY of the target candidates.
  """
  # Precompute tense token IDs (we use the first token ID if tokenization splits)
  tense_token_ids = []
  for t in TENSE_TOKEN_STRS:
    ids = tokenizer.encode(t, add_special_tokens=False)
    if len(ids) < 1:
      raise ValueError(f"Tense token {t!r} produced no token IDs under this tokenizer.")
    if len(ids) > 1:
      print(f"WARNING: Tense token {t!r} tokenized into multiple IDs {ids}; using the first token ID only.")
    tense_token_ids.append(ids[0])
  tense_token_ids_t = torch.tensor(tense_token_ids, device=intervenable.model.device)

  # Merge all splits into one dataset and track split boundaries
  merged_dataset = datasets.concatenate_datasets([split_to_dataset[s] for s in split_to_dataset])
  split_to_index = {}
  offset = 0
  for split_name in split_to_dataset:
    split_size = len(split_to_dataset[split_name])
    split_to_index[split_name] = [offset, offset + split_size]
    offset += split_size

  # Create dataloader with candidates
  padding_offset = get_label_offset(tokenizer)
  eval_dataloader = get_dataloader_with_candidates(
    merged_dataset,
    tokenizer=tokenizer,
    batch_size=eval_batch_size,
    prompt_max_length=max_input_length,
    output_max_length=padding_offset + max_new_tokens,
    max_candidates=max_candidates,
    first_n=max_new_tokens,
    shuffle=False,
  )

  # Track results per split
  split_to_eval_metrics = {}
  current_split = list(split_to_dataset)[0]
  
  # Accumulate data for current split
  all_intervention_preds = []
  all_base_preds = []
  all_source_preds = []
  all_target_candidates = []
  all_base_labels = []
  all_intervention_tense_probs = []
  texts = {'base_in': [], 'source_in': [], 'base_out': [], 'source_out': [], 'target_candidates': [], 'objective_target_candidates': []}

  with torch.no_grad():
    epoch_iterator = tqdm(eval_dataloader, desc="Eval")
    for step, inputs in enumerate(epoch_iterator):
      torch.cuda.empty_cache()

      # Organize batch data
      batch = {
        'base_input_ids': inputs['base_input_ids'].to(intervenable.model.device),
        'base_attention_mask': inputs['base_attention_mask'].to(intervenable.model.device),
        'base_labels': inputs['base_labels'].to(intervenable.model.device),
        'source_input_ids': inputs['source_input_ids'].to(intervenable.model.device),
        'source_attention_mask': inputs['source_attention_mask'].to(intervenable.model.device),
        'target_labels_candidates': inputs['target_labels_candidates'].to(intervenable.model.device),
        'base_split': inputs['base_split'],
        'source_split': inputs['source_split'],
      }
      batch_size = batch['base_input_ids'].shape[0]

      # Prepare position IDs from attention masks directly
      for prefix in ('base_', 'source_'):
        mask = batch[f'{prefix}attention_mask']
        pos_ids = mask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(mask == 0, 1)
        batch[f'{prefix}position_ids'] = pos_ids
      
      # Compute intervention locations
      num_inv = len(intervenable.interventions)
      intervention_locations = {
        'sources->base': (
          [[split_to_inv_locations[batch['source_split'][i]]['inv_position'] for i in range(batch_size)]] * num_inv,
          [[split_to_inv_locations[batch['base_split'][i]]['inv_position'] for i in range(batch_size)]] * num_inv,
        )
      }

      # Print intervened tokens for first batch
      if step == 0:
        preview_n = min(3, batch_size)
        base_intervention_positions = [split_to_inv_locations[batch['base_split'][i]]['inv_position'][0] for i in range(preview_n)]
        source_intervention_positions = [split_to_inv_locations[batch['source_split'][i]]['inv_position'][0] for i in range(preview_n)]
        
        base_intervened_tokens = []
        source_intervened_tokens = []
        base_inputs_decoded = tokenizer.batch_decode(batch['base_input_ids'][:preview_n], skip_special_tokens=True)
        source_inputs_decoded = tokenizer.batch_decode(batch['source_input_ids'][:preview_n], skip_special_tokens=True)
        
        for i in range(preview_n):
          base_pos = base_intervention_positions[i]
          source_pos = source_intervention_positions[i]
          base_token_id = batch['base_input_ids'][i, base_pos].item()
          source_token_id = batch['source_input_ids'][i, source_pos].item()
          base_intervened_tokens.append(tokenizer.decode([base_token_id]))
          source_intervened_tokens.append(tokenizer.decode([source_token_id]))
        
        print(f"\n[EVAL] First batch intervened tokens:")
        print(f"  Base inputs: {base_inputs_decoded}")
        print(f"  Base intervention positions: {base_intervention_positions}")
        print(f"  Base intervened tokens: {base_intervened_tokens}")
        print(f"  Source inputs: {source_inputs_decoded}")
        print(f"  Source intervention positions: {source_intervention_positions}")
        print(f"  Source intervened tokens: {source_intervened_tokens}")

      # Run model with interventions
      base_outputs, intervention_outputs = intervenable(
        base={
          'input_ids': batch['base_input_ids'],
          'attention_mask': batch['base_attention_mask'],
          'position_ids': batch['base_position_ids'],
        },
        sources=[{
          'input_ids': batch['source_input_ids'],
          'attention_mask': batch['source_attention_mask'],
          'position_ids': batch['source_position_ids'],
        }],
        unit_locations=intervention_locations,
        output_original_output=True,
      )
      
      # Extract only the last-token predictions (argmax) to save memory
      # Full logits are [batch, seq, vocab] ~100MB each; argmax is [batch] ~1KB
      base_pred_ids = torch.argmax(base_outputs.logits[:, -1, :], dim=-1).detach()  # [batch]
      intervention_pred_ids = torch.argmax(intervention_outputs.logits[:, -1, :], dim=-1).detach()  # [batch]

      # Also compute last-token probabilities for tense tokens: [" was", " were", " is", " are", " will"]
      intervention_last_logits = intervention_outputs.logits[:, -1, :]  # [batch, vocab]
      tense_logits = intervention_last_logits.index_select(dim=-1, index=tense_token_ids_t)  # [batch, 5]
      intervention_tense_probs = torch.softmax(tense_logits.float(), dim=-1).detach()  # [batch, 5]

      source_logits = intervenable.model(
        input_ids=batch['source_input_ids'],
        attention_mask=batch['source_attention_mask'],
        position_ids=batch['source_position_ids'],
      ).logits
      source_pred_ids = torch.argmax(source_logits[:, -1, :], dim=-1).detach()  # [batch]
      del source_logits  # Free immediately
      
      # Determine split boundaries for this batch
      global_start_idx = step * eval_batch_size
      actual_batch_size = len(intervention_pred_ids)  # Handle last incomplete batch
      split_end_idx = split_to_index[current_split][1] - global_start_idx
      start_idx = 0
      
      while True:
        is_last_batch = (step == len(eval_dataloader) - 1)
        split_ends_in_batch = (0 <= split_end_idx < actual_batch_size)
        
        if split_ends_in_batch or is_last_batch:
          end_idx = split_end_idx if split_ends_in_batch else actual_batch_size
          
          if end_idx > start_idx:
            all_intervention_preds.append(intervention_pred_ids[start_idx:end_idx].cpu())
            all_base_preds.append(base_pred_ids[start_idx:end_idx].cpu())
            all_source_preds.append(source_pred_ids[start_idx:end_idx].cpu())
            all_target_candidates.append(batch['target_labels_candidates'][start_idx:end_idx].cpu())
            all_base_labels.append(batch['base_labels'][start_idx:end_idx].cpu())
            all_intervention_tense_probs.append(intervention_tense_probs[start_idx:end_idx].cpu())
            texts['base_in'].extend(list(inputs['base_input'][start_idx:end_idx]))
            texts['source_in'].extend(list(inputs['source_input'][start_idx:end_idx]))
            texts['base_out'].extend(list(inputs['base_label'][start_idx:end_idx]))
            texts['source_out'].extend(list(inputs['source_label'][start_idx:end_idx]))
            texts['target_candidates'].extend(list(inputs['target_label_candidates_str'][start_idx:end_idx]))
            if 'objective_target_label_candidates_str' in inputs:
              texts['objective_target_candidates'].extend(list(inputs['objective_target_label_candidates_str'][start_idx:end_idx]))
          
          # Only compute metrics if we have data
          if len(all_intervention_preds) == 0:
            split_to_eval_metrics[current_split] = {'metrics': {}, 'interchanges': []}
          else:
            # Compute metrics from token IDs (not logits) to save memory
            metrics = compute_metrics_with_candidates_from_ids(
              intervention_ids=all_intervention_preds,
              base_ids=all_base_preds,
              source_ids=all_source_preds,
              target_candidates=all_target_candidates,
              baseline_label_ids=baseline_label_ids,
              baseline_label_texts=baseline_label_texts,
            )
            
            # Token IDs are already computed, just concatenate
            intervention_tokens = torch.cat(all_intervention_preds, dim=0)
            intervention_texts = [tokenizer.decode([t.item()]) for t in intervention_tokens]
            intervention_tense_probs_full = torch.cat(all_intervention_tense_probs, dim=0)  # [N, 5]
            
            interchanges = []
            has_objective = len(texts['objective_target_candidates']) > 0
            for i, (bi, si, bo, so, tc, io) in enumerate(zip(
              texts['base_in'], texts['source_in'], 
              texts['base_out'], texts['source_out'],
              texts['target_candidates'], intervention_texts
            )):
              p_was = float(intervention_tense_probs_full[i, 0].item())
              p_were = float(intervention_tense_probs_full[i, 1].item())
              p_is = float(intervention_tense_probs_full[i, 2].item())
              p_are = float(intervention_tense_probs_full[i, 3].item())
              p_will = float(intervention_tense_probs_full[i, 4].item())
              interchange = {
                'base_input': bi, 'source_input': si,
                'base_output': bo, 'source_output': so,
                'target_candidates': tc, 'intervention_output': io,
                'intervention_tense_token_probs': {
                  ' was': p_was,
                  ' were': p_were,
                  ' is': p_is,
                  ' are': p_are,
                  ' will': p_will,
                },
                'intervention_p_past': p_was + p_were,
                'intervention_p_present_future': p_is + p_are + p_will,
              }
              if has_objective:
                interchange['objective_target_candidates'] = texts['objective_target_candidates'][i]
              interchanges.append(interchange)
            
            split_to_eval_metrics[current_split] = {'metrics': metrics, 'interchanges': interchanges}
          
          # Reset accumulators
          all_intervention_preds = []
          all_base_preds = []
          all_source_preds = []
          all_target_candidates = []
          all_base_labels = []
          all_intervention_tense_probs = []
          texts = {'base_in': [], 'source_in': [], 'base_out': [], 'source_out': [], 'target_candidates': [], 'objective_target_candidates': []}
          garbage_collect()
          
          if len(split_to_eval_metrics) == len(split_to_dataset):
            break
          current_split = list(split_to_dataset)[len(split_to_eval_metrics)]
          start_idx = split_end_idx
          split_end_idx = split_to_index[current_split][1] - global_start_idx
        else:
          all_intervention_preds.append(intervention_pred_ids[start_idx:].cpu())
          all_base_preds.append(base_pred_ids[start_idx:].cpu())
          all_source_preds.append(source_pred_ids[start_idx:].cpu())
          all_target_candidates.append(batch['target_labels_candidates'][start_idx:].cpu())
          all_base_labels.append(batch['base_labels'][start_idx:].cpu())
          all_intervention_tense_probs.append(intervention_tense_probs[start_idx:].cpu())
          texts['base_in'].extend(list(inputs['base_input'][start_idx:]))
          texts['source_in'].extend(list(inputs['source_input'][start_idx:]))
          texts['base_out'].extend(list(inputs['base_label'][start_idx:]))
          texts['source_out'].extend(list(inputs['source_label'][start_idx:]))
          texts['target_candidates'].extend(list(inputs['target_label_candidates_str'][start_idx:]))
          if 'objective_target_label_candidates_str' in inputs:
            texts['objective_target_candidates'].extend(list(inputs['objective_target_label_candidates_str'][start_idx:]))
          break

      # Debug print first few batches
      if step < 3:
        print(f"\nBatch {step}:")
        print("  Base inputs:", list(inputs['base_input'][:3]))
        print("  Source inputs:", list(inputs['source_input'][:3]))
        print("  Outputs:")
        print("    Base:", tokenizer.batch_decode(base_pred_ids[:3]))
        print("    Source:", tokenizer.batch_decode(source_pred_ids[:3]))
        print("    Target candidates:", list(inputs['target_label_candidates_str'][:3]))
        if 'objective_target_label_candidates_str' in inputs:
          print("    Objective target candidates:", list(inputs['objective_target_label_candidates_str'][:3]))
        print("    Intervention:", tokenizer.batch_decode(intervention_pred_ids[:3]))

  # Finalize any remaining splits that have accumulated data but weren't finalized
  while len(split_to_eval_metrics) < len(split_to_dataset):
    current_split = list(split_to_dataset)[len(split_to_eval_metrics)]
    
    if len(all_intervention_preds) == 0:
      split_to_eval_metrics[current_split] = {'metrics': {}, 'interchanges': []}
    else:
      # Compute metrics from accumulated data
      metrics = compute_metrics_with_candidates_from_ids(
        intervention_ids=all_intervention_preds,
        base_ids=all_base_preds,
        source_ids=all_source_preds,
        target_candidates=all_target_candidates,
        baseline_label_ids=baseline_label_ids,
        baseline_label_texts=baseline_label_texts,
      )
      
      intervention_tokens = torch.cat(all_intervention_preds, dim=0)
      intervention_texts = [tokenizer.decode([t.item()]) for t in intervention_tokens]
      intervention_tense_probs_full = torch.cat(all_intervention_tense_probs, dim=0)
      
      interchanges = []
      has_objective = len(texts['objective_target_candidates']) > 0
      for i, (bi, si, bo, so, tc, io) in enumerate(zip(
        texts['base_in'], texts['source_in'], 
        texts['base_out'], texts['source_out'],
        texts['target_candidates'], intervention_texts
      )):
        p_was = float(intervention_tense_probs_full[i, 0].item())
        p_were = float(intervention_tense_probs_full[i, 1].item())
        p_is = float(intervention_tense_probs_full[i, 2].item())
        p_are = float(intervention_tense_probs_full[i, 3].item())
        p_will = float(intervention_tense_probs_full[i, 4].item())
        interchange = {
          'base_input': bi, 'source_input': si,
          'base_output': bo, 'source_output': so,
          'target_candidates': tc, 'intervention_output': io,
          'intervention_tense_token_probs': {
            ' was': p_was,
            ' were': p_were,
            ' is': p_is,
            ' are': p_are,
            ' will': p_will,
          },
          'intervention_p_past': p_was + p_were,
          'intervention_p_present_future': p_is + p_are + p_will,
        }
        if has_objective:
          interchange['objective_target_candidates'] = texts['objective_target_candidates'][i]
        interchanges.append(interchange)
      
      split_to_eval_metrics[current_split] = {'metrics': metrics, 'interchanges': interchanges}
    
    # Reset for next remaining split (in case there are multiple)
    all_intervention_preds = []
    all_base_preds = []
    all_source_preds = []
    all_target_candidates = []
    all_base_labels = []
    all_intervention_tense_probs = []
    texts = {'base_in': [], 'source_in': [], 'base_out': [], 'source_out': [], 'target_candidates': [], 'objective_target_candidates': []}

  return split_to_eval_metrics


def compute_metrics_with_candidates_from_ids(
  intervention_ids,
  base_ids,
  source_ids,
  target_candidates,
  baseline_label_ids=None,
  baseline_label_texts=None,
):
  """
  Compute metrics from pre-computed token IDs (memory-efficient version).
  
  Args:
    intervention_ids: list of tensors [B] with predicted token IDs
    base_ids: list of tensors [B] with predicted token IDs
    source_ids: list of tensors [B] with predicted token IDs
    target_candidates: list of tensors [B, N, K] where K is max candidates
    baseline_label_ids: optional list of token ids for baseline comparisons
    baseline_label_texts: optional list of text labels for baseline naming
  """
  
  def accuracy_ids_vs_candidates(pred_ids_list, candidates):
    """Compute accuracy: prediction matches ANY of the valid candidates."""
    total, correct = 0, 0
    for pred_ids, cand_ids in zip(pred_ids_list, candidates):
      # pred_ids: [B], cand_ids: [B, N, K]
      cand_first = cand_ids[:, 0, :] if cand_ids.dim() == 3 else cand_ids  # [B, K]
      
      for b in range(pred_ids.shape[0]):
        valid_cands = cand_first[b][cand_first[b] >= 0]
        if len(valid_cands) > 0:
          if pred_ids[b].item() in valid_cands.tolist():
            correct += 1
        total += 1
    
    return round(correct / total, 4) if total > 0 else 0.0
  
  def accuracy_ids_vs_ids(preds1, preds2):
    """Compute accuracy: two predictions match."""
    total, correct = 0, 0
    for ids1, ids2 in zip(preds1, preds2):
      matches = (ids1 == ids2).sum().item()
      correct += matches
      total += ids1.shape[0]
    return round(correct / total, 4) if total > 0 else 0.0
  
  def baseline_matches_candidates(baseline_id, candidates):
    """Check how often a constant baseline matches any valid candidate."""
    total, correct = 0, 0
    for cand_ids in candidates:
      cand_first = cand_ids[:, 0, :] if cand_ids.dim() == 3 else cand_ids
      for b in range(cand_first.shape[0]):
        valid_cands = cand_first[b][cand_first[b] >= 0]
        if len(valid_cands) > 0:
          if baseline_id in valid_cands.tolist():
            correct += 1
        total += 1
    return round(correct / total, 4) if total > 0 else 0.0
  
  metrics = {}
  
  # Prediction vs target (matches any candidate)
  metrics['intervention_vs_target'] = accuracy_ids_vs_candidates(intervention_ids, target_candidates)
  metrics['base_vs_target'] = accuracy_ids_vs_candidates(base_ids, target_candidates)
  
  # Prediction vs prediction comparisons
  metrics['intervention_vs_base'] = accuracy_ids_vs_ids(intervention_ids, base_ids)
  metrics['intervention_vs_source'] = accuracy_ids_vs_ids(intervention_ids, source_ids)
  metrics['base_vs_source'] = accuracy_ids_vs_ids(base_ids, source_ids)
  
  # Baseline metrics
  if baseline_label_ids is not None and baseline_label_texts is not None:
    for label_id, label_text in zip(baseline_label_ids, baseline_label_texts):
      metrics[f'baseline_{label_text}_vs_target'] = baseline_matches_candidates(label_id, target_candidates)
  
  return metrics




def remove_invalid_token_id(token_ids, pad_id=2):
  token_ids = token_ids.clone()
  token_ids[token_ids == -100] = pad_id
  return token_ids



def extract_tokens_from_output(
  mode, model_outputs, max_new_tokens, prompt_tokens=None
):
  # Model output could either be logits or token_ids depending on the mode.
  if mode == "generate":
    # Output the greedy decoded sequence.
    if prompt_tokens is not None:
      tokens = model_outputs[
        :, prompt_tokens.shape[1] : prompt_tokens.shape[1] + max_new_tokens
      ]
    else:
      tokens = model_outputs[:, -max_new_tokens:]

  elif mode == "forward":
    # Output the topK token.
    tokens = torch.argsort(model_outputs[:, -1, :], dim=-1, descending=True)[
      :, :max_new_tokens
    ]
  elif mode == "force_decode":
    # Output the force decoded sequence.
    tokens = torch.argsort(
      model_outputs[:, -max_new_tokens - 1 : -1, :], dim=-1, descending=True
    )[:, :, 0]
  else:
    raise ValueError(f"Unknown mode: {mode}")
  return tokens


class LowRankRotatedSpaceIntervention(pv.TrainableIntervention):
  """Intervene in the rotated subspace defined by (low-rank) DAS."""

  def __init__(self, embed_dim, **kwargs):
    super().__init__()
    self.rotate_layer = torch.nn.utils.parametrizations.orthogonal(
        torch.nn.Linear(embed_dim,
                        kwargs["low_rank_dimension"],
                        bias=False))
    self.embed_dim = embed_dim

  def forward(self, base, source, subspaces=None):
    input_dtype, model_dtype = base.dtype, self.rotate_layer.weight.dtype
    base, source = base.to(model_dtype), source.to(model_dtype)
    rotated_base = self.rotate_layer(base)
    rotated_source = self.rotate_layer(source)
    # Apply interchange interventions.
    output = base + torch.matmul(
        (rotated_source - rotated_base), self.rotate_layer.weight)
    return output.to(input_dtype)


class BiasLowRankRotatedSpaceIntervention(LowRankRotatedSpaceIntervention):
    def __init__(self, embed_dim, tense_basis=None, **kwargs):
        super().__init__(embed_dim, **kwargs)
        # tense_basis: [embed_dim, dim_T], orthonormal columns
        # Will be injected after creation if not provided
        if tense_basis is not None:
            self.register_buffer("tense_basis", tense_basis)
        else:
            self.tense_basis = None

    def _project_out_tense(self, x):
        # x: [batch, embed_dim]
        if self.tense_basis is None:
            raise ValueError(
                "tense_basis is None in BiasLowRankRotatedSpaceIntervention. "
                "The tense_basis should have been injected after initialization. "
                "Check that get_tense_basis_for_layer_dim was called and the basis was set."
            )
        U = self.tense_basis           # [embed_dim, dim_T]
        # Ensure U is in the same dtype as x
        U = U.to(dtype=x.dtype)
        return x - (x @ U) @ U.T       # x - (x U) U^T

    def forward(self, base, source, subspaces=None):
      base_dtype = base.dtype
      base = self._project_out_tense(base)
      source = self._project_out_tense(source)
      out = super().forward(base, source, subspaces=subspaces)
      return out.to(base_dtype)


class NoiseInSubspaceIntervention(pv.SourcelessIntervention):
    """
    Replace activation in a learned rotated subspace with noise.
    Unlike pyvene's NoiseIntervention which adds noise to the first N dimensions,
    this replaces the component in a learned subspace (defined by a rotation matrix) with noise.
    
    Inherits from SourcelessIntervention since we don't need source inputs.
    """
    
    def __init__(self, **kwargs):
        """
        Args (passed via kwargs):
            embed_dim: Full embedding dimension (required by parent class)
            
        Set after initialization:
            rotation_matrix: [dim, embed_dim] tensor defining the learned subspace
            noise_type: 'gaussian' or 'activation'
            noise_source_activation: If noise_type='activation', [dim] tensor to use as noise
        """
        super().__init__(**kwargs)
        # These will be set after initialization
        self.rotation_matrix = None
        self.subspace_dim = None
        self.noise_type = 'gaussian'
        self.noise_source_activation = None
    
    def set_noise_params(self, rotation_matrix, noise_type='gaussian', noise_source_activation=None, fixed_gaussian_noise=None):
        """Set the noise intervention parameters after initialization.
        
        Args:
            rotation_matrix: The rotation matrix defining the subspace
            noise_type: 'gaussian' or 'activation'
            noise_source_activation: If noise_type='activation', the activation to use
            fixed_gaussian_noise: Pre-generated Gaussian noise (REQUIRED for noise_type='gaussian')
        """
        # Direct assignment (not register_buffer) since we're setting after init
        self.rotation_matrix = rotation_matrix
        self.subspace_dim = rotation_matrix.shape[0]
        self.noise_type = noise_type
        self.noise_source_activation = noise_source_activation
        
        # For Gaussian noise, REQUIRE pre-generated noise (never regenerate to ensure consistency)
        if noise_type == 'gaussian':
            if fixed_gaussian_noise is None:
                raise ValueError(
                    "fixed_gaussian_noise is REQUIRED for noise_type='gaussian'. "
                    "Pre-generate the noise and pass it in to ensure consistency across the experiment."
                )
            self.fixed_gaussian_noise = fixed_gaussian_noise
        else:
            self.fixed_gaussian_noise = None
    
    def forward(self, base, source=None, subspaces=None):
        """
        Replace base activation in the learned subspace with noise.
        
        Args:
            base: [batch, embed_dim] - activation to modify
            source: Ignored (constant source intervention)
            subspaces: Ignored
            
        Returns:
            Modified activation with noise in the subspace
        """
        if self.rotation_matrix is None:
            raise RuntimeError("Must call set_noise_params() before using this intervention")
        
        input_dtype = base.dtype
        # Move rotation_matrix to same device as base if needed
        rotation_matrix = self.rotation_matrix.to(device=base.device, dtype=base.dtype)
        base_working = base
        
        # Project base into the learned subspace
        base_in_subspace = torch.matmul(base_working, rotation_matrix.T)  # [batch, dim]
        
        # Generate noise in the subspace
        if self.noise_type == 'gaussian':
            # Use fixed noise, broadcast to all samples in batch
            noise_in_subspace = self.fixed_gaussian_noise.to(device=base.device, dtype=base.dtype)
            noise_in_subspace = noise_in_subspace.unsqueeze(0).expand(base_in_subspace.shape[0], -1)
        elif self.noise_type == 'activation':
            if self.noise_source_activation is None:
                raise ValueError("noise_source_activation required for noise_type='activation'")
            noise_source = self.noise_source_activation.to(device=base.device, dtype=base.dtype)
            if noise_source.dim() == 1:
                noise_source = noise_source.unsqueeze(0).expand(base_in_subspace.shape[0], -1)
            noise_in_subspace = noise_source
        else:
            raise ValueError(f"Unknown noise_type: {self.noise_type}")
        
        # Replace: base - (projection onto subspace) + (noise in subspace)
        output = base_working - torch.matmul(base_in_subspace, rotation_matrix) + torch.matmul(noise_in_subspace, rotation_matrix)
        
        return output.to(input_dtype)


def get_intervention_config(model_type,
                            intervention_representations,
                            layers,
                            intervention_type,
                            intervention_units=None,
                            intervention_dimension=None,
                            num_unit=1):
  if isinstance(layers, int):
    layers = [layers]
  if isinstance(intervention_representations, str):
    intervention_representations = [intervention_representations] * len(layers)
  if isinstance(intervention_units, str) or intervention_units is None:
    intervention_units = [
        intervention_units if intervention_units is not None else 'pos']
  assert len(intervention_representations) == len(layers)
  assert len(intervention_representations) == len(intervention_units)
  inv_config = pv.IntervenableConfig(
      model_type=model_type,
      representations=[
          pv.RepresentationConfig(
              layer,  # layer
              intervention_representations[i],  # intervention repr
              intervention_units[i],  # intervention unit
              num_unit,  # max number of unit
              intervention_dimension)
          for i, layer in enumerate(layers)
      ],
      intervention_types=intervention_type,
  )
  return inv_config


def train_intervention_step(intervenable, inputs, split_to_inv_locations,
                            pad_token_id):
  inputs = copy.deepcopy(inputs)
  b_s = inputs["base_input_ids"].shape[0]
  # Set intervention locations.
  # These locations are invariant to the label appended later.
  num_inv = len(intervenable.interventions)
  intervention_locations = {
      "sources->base": ([[
          split_to_inv_locations[inputs["source_split"][i]]['inv_position']
          for i in range(b_s)
      ]] * num_inv, [[
          split_to_inv_locations[inputs["base_split"][i]]['inv_position']
          for i in range(b_s)
      ]] * num_inv)
  }
  # Append target label to input for teacher forcing.
  # We use the first candidate, but the choice doesn't matter because:
  # - The loss is computed at logits[-2], which predicts the token BEFORE the appended one
  # - Due to causal masking, logits[-2] cannot see the appended token
  # - So the appended token is just a placeholder to get the right tensor shape
  # Support both old format (target_labels) and new format (target_labels_candidates)
  if 'target_labels_candidates' in inputs:
    target_labels = inputs['target_labels_candidates'][:, :, 0].clone()
  else:
    target_labels = inputs['target_labels'].clone()
  target_labels[target_labels < 0] = pad_token_id
  inputs['base_input_ids'] = torch.cat([inputs['base_input_ids'], target_labels],
                                       dim=-1)
  inputs['base_attention_mask'] = torch.zeros(inputs['base_input_ids'].shape,
                                              dtype=inputs['base_attention_mask'].dtype,
                                              device=inputs['base_attention_mask'].device)
  inputs['base_attention_mask'][inputs['base_input_ids'] != pad_token_id] = 1
  
  # Prepare position IDs from attention masks directly
  # (prepare_inputs_for_generation requires cache_position in newer transformers)
  base_position_ids = inputs["base_attention_mask"].long().cumsum(-1) - 1
  base_position_ids.masked_fill_(inputs["base_attention_mask"] == 0, 1)
  source_position_ids = inputs["source_attention_mask"].long().cumsum(-1) - 1
  source_position_ids.masked_fill_(inputs["source_attention_mask"] == 0, 1)
  
  _, counterfactual_outputs = intervenable(
      {
          "input_ids": inputs["base_input_ids"],
          'attention_mask': inputs["base_attention_mask"],
          'position_ids': base_position_ids
      }, [{
          "input_ids": inputs["source_input_ids"],
          'attention_mask': inputs["source_attention_mask"],
          'position_ids': source_position_ids
      }] * num_inv, intervention_locations)
  return counterfactual_outputs




def remove_all_forward_hooks(model):
  for name, child in model._modules.items():
    if child is not None:
      if hasattr(child, "_forward_hooks") and len(child._forward_hooks) > 0:
        print(child._forward_hooks)
        print(name, child)
        child._forward_hooks = collections.OrderedDict()
      remove_all_forward_hooks(child)

def load_rotation_matrix_for_layer_dim(experiment_folder, model_id, revision, layer, dim, base_experiments_dir=EXPERIMENTS_BASE_DIR):
  """
  Load the trained rotation matrix for a specific layer and dimension from a DAS experiment.
  
  The .pt files are saved as: {0: rotation_matrix_tensor} where the matrix is [dim, embed_dim].
  
  Args:
    experiment_folder: Name of the experiment folder (e.g., 'full_run_olmo_7b_nov_30')
    model_id: Model identifier (e.g., 'allenai/OLMo-2-1124-7B')
    revision: Model revision (e.g., 'main')
    layer: Layer number
    dim: Dimension (low rank dimension)
    base_experiments_dir: Base directory containing experiments
    
  Returns:
    rotation_matrix: Tensor of shape [dim, embed_dim] representing the learned subspace
  """
  model_name = model_id.replace('/', '_')
  pt_filename = f"{model_name}_{revision}_layer{layer}_dim{dim}.pt"
  pt_path = os.path.join(base_experiments_dir, experiment_folder, "trained_das_output", pt_filename)
  
  if not os.path.exists(pt_path):
    raise FileNotFoundError(f"DAS matrix file not found: {pt_path}")
  
  # Load the state dict
  state_dict = torch.load(pt_path, map_location='cpu')
  assert isinstance(state_dict, dict), f"Expected dict, got {type(state_dict)}"
  
  # Get the rotation matrix (typically stored at key 0 for single-layer interventions)
  # Handle both direct tensor and OrderedDict formats
  key = 0 if 0 in state_dict else list(state_dict.keys())[0]
  rotation_matrix = state_dict[key]
  
  if isinstance(rotation_matrix, OrderedDict):
    rotation_matrix = rotation_matrix['rotate_layer.parametrizations.weight.0.base']
  
  print(f"Loaded rotation matrix for layer {layer}, dim {dim}: shape {rotation_matrix.shape}")
  return rotation_matrix


class PretrainedRotateLayer(torch.nn.Module):
  """A pretrained linear transformation."""

  def __init__(self, pretrained_weight_or_path):
    super().__init__()
    if isinstance(pretrained_weight_or_path, str):
      if pretrained_weight_or_path.endswith('.pt'):
        self.weight = torch.load(pretrained_weight_or_path)
      elif pretrained_weight_or_path.endswith('.npy'):
        self.weight = torch.tensor(np.load(pretrained_weight_or_path),
                                   device="cuda")
    else:
      self.weight = torch.tensor(pretrained_weight_or_path, device="cuda")
    if self.weight.shape[0] > self.weight.shape[1]:
      self.weight = self.weight.T

  def forward(self, x):
    return torch.matmul(x.to(self.weight.dtype), self.weight.T)


def load_intervenable(base_model, pretrained_weight_or_path, config):
  rotate_layers = {}
  inv_key_to_weights = torch.load(pretrained_weight_or_path)
  assert isinstance(inv_key_to_weights, dict)
  for k, v in inv_key_to_weights.items():
    if isinstance(v, OrderedDict):
      v = v['rotate_layer.parametrizations.weight.0.base']
    rotate_layer = PretrainedRotateLayer(v).eval()
    print(k)
    print('Loaded feature projection matrix shape:',
          rotate_layer.weight.shape)
    rotate_layers[k] = rotate_layer

  intervenable_config = get_intervention_config(
    type(base_model), config['intervenable_config']['intervenable_representation_type'],
    config['intervenable_config']['intervenable_layer'],
    config['intervenable_config']['intervenable_interventions_type'],
    intervention_dimension=config['intervention_dimension'])
  intervenable = pv.IntervenableModel(intervenable_config, base_model)
  intervenable.set_device("cuda")
  intervenable.disable_model_gradients()
  
  for k, v in rotate_layers.items():
    intervenable.interventions[k].rotate_layer = v
    intervenable.interventions[k].set_interchange_dim(
        interchange_dim=v.weight.shape[0])
  intervenable.model.eval()
  return intervenable
