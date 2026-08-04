# CHANGED BY SUZE

"""Re-runs OLMo2-1B SFT on modified Tulu3 data.

One script covers every variant in the paper; they differed only in which dataset they
read. The datasets themselves are built by scripts/training_data/.

    torchrun --nproc_per_node=6 train_sft.py --variant plus_200

Trained checkpoints for all variants are published, so this is provenance rather than
something you need to run: see the model table in the README.
"""

import argparse
import os, gc, random, shutil, numpy as np, time
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from datetime import datetime
import torch
import torch.distributed as dist

# variant -> the SFT dataset it trains on
_TULU = "aditijb/allenai_tulu-3-sft-olmo-2-mixture-0225"
VARIANTS = {
    "baseline": "allenai/tulu-3-sft-olmo-2-mixture-0225",
    "no_years": f"{_TULU}__no_examples_geq_1000",
    "system_prompt_current_year": f"{_TULU}__system_prompt_2023",
    "system_prompt_today_date": f"{_TULU}__system_prompt_today_date_2023",
    "plus_200": f"{_TULU}__200_years_future",
    "plus_35": f"{_TULU}__35_years_future",
    "minus_35": f"{_TULU}__-35_years_future",
    "plus_18": f"{_TULU}__18_years_future",
    "minus_18": f"{_TULU}__-18_years_future",
    "plus_6": f"{_TULU}__6_years_future",
    "minus_6": f"{_TULU}__-6_years_future",
    "minus_15": f"{_TULU}__-15_years_future",
}

_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
_parser.add_argument(
    "--save-dir",
    default=os.environ.get("SFT_SAVE_DIR", "sft_runs"),
    help="where to write checkpoints (default ./sft_runs, or $SFT_SAVE_DIR)",
)
_args = _parser.parse_args()

VARIANT = _args.variant
DATASETNAME = VARIANTS[VARIANT]
BASE_SAVE_DIR = _args.save_dir
SEED = 17
SUBSET_N = None  # set to None for full (this is for debugging, e.g. 5000, for real training should be None)
MAX_LENGTH = 1024
NUM_PROC = 16  # Number of processes for tokenization (match SLURM cpus-per-task)

# ------------------------------
# Helper
# ------------------------------
def is_main_process():
    # torchrun sets RANK; default to 0 for single-process runs
    return int(os.environ.get("RANK", "0")) == 0


# ------------------------------
# Seeds
# ------------------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------
# CUDA / memory setup
# ------------------------------
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
torch.backends.cuda.matmul.allow_tf32 = True


# ------------------------------
# Output directory
# ------------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"{BASE_SAVE_DIR}/olmo2_sft_{VARIANT}_seed{SEED}_{timestamp}"

WANDB_PROJECT = "olmo2-sft"
RUN_NAME = f"SFT_{VARIANT}_seed{SEED}_len{MAX_LENGTH}_subset{SUBSET_N}_{timestamp}"

os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_RUN_NAME"] = RUN_NAME  # wandb also respects this

# ------------------------------
# Model + tokenizer
# ------------------------------
model_id = "allenai/OLMo-2-0425-1B"
tokenizer_id = "allenai/OLMo-2-0425-1B-SFT"

tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
tokenizer.pad_token = tokenizer.eos_token

if is_main_process():
    print("\n=== Special Token Info ===")
    print(f"bos: {tokenizer.bos_token} (id: {tokenizer.bos_token_id})")
    print(f"eos: {tokenizer.eos_token} (id: {tokenizer.eos_token_id})")
    print(f"pad: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    print("==========================\n")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.bos_token_id = tokenizer.bos_token_id
model.config.eos_token_id = tokenizer.eos_token_id
model.config.use_cache = False  # Disable cache for training



# ------------------------------
# Dataset
# ------------------------------

suffix = f"_subset{SUBSET_N}" if SUBSET_N is not None else "_full"
cache_dir = f"{BASE_SAVE_DIR}/{DATASETNAME.replace('/', '_')}_exploded_cache{suffix}"
cache_done_marker = f"{cache_dir}/.done"

def explode_to_prompt_completion(batch):
    out_prompt = []
    out_completion = []

    for msgs in batch["messages"]:
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue

            prompt = msgs[:i]
            completion = [m]

            # optional safety: require at least one user in prompt
            if not any(x.get("role") == "user" for x in prompt):
                continue

            out_prompt.append(prompt)
            out_completion.append(completion)

    return {"prompt": out_prompt, "completion": out_completion}

dataset = load_dataset(DATASETNAME, split="train")
if SUBSET_N is not None:
    if is_main_process():
        print("using subset of size", SUBSET_N)
    dataset = dataset.select(range(SUBSET_N))

if is_main_process():
    if not os.path.exists(cache_done_marker):
        dataset_pc = dataset.map(
            explode_to_prompt_completion,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Exploding conversations into (prompt, completion) pairs",
        )
        dataset_pc.save_to_disk(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_done_marker, "w") as f:
            f.write("done")
        print("original rows:", len(dataset))
        print("exploded rows:", len(dataset_pc))
    else:
        print("Using existing exploded dataset:", cache_dir)
else:
    while not os.path.exists(cache_done_marker):
        time.sleep(1)
    time.sleep(1)

dataset_pc = load_from_disk(cache_dir)


# ------------------------------
# Tokenization (pre-tokenize for speed)
# ------------------------------
tokenized_cache_dir = f"{cache_dir}_tokenized"
tokenized_done_marker = f"{tokenized_cache_dir}/.done"
tokenized_ready_marker = f"{tokenized_cache_dir}/.ready_v2"

def tokenize_function(examples):
    """Tokenize prompt and completion separately, then mask the prompt tokens."""
    prompts = examples["prompt"]
    completions = examples["completion"]
    
    all_input_ids = []
    all_labels = []
    all_attention_mask = []
    
    for prompt, completion in zip(prompts, completions):
        # Tokenize prompt with generation prompt (adds assistant header)
        prompt_ids = tokenizer.apply_chat_template(
            prompt, tokenize=True, add_generation_prompt=True
        )
        
        # Tokenize full conversation (prompt + completion)
        full_ids = tokenizer.apply_chat_template(
            prompt + completion, tokenize=True, add_generation_prompt=False
        )
        
        # Create labels: mask prompt, train on completion
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        
        # Use full_ids as input_ids
        input_ids = full_ids
        attention_mask = [1] * len(input_ids)
        
        # Truncate if needed
        if len(input_ids) > MAX_LENGTH:
            input_ids = input_ids[:MAX_LENGTH]
            labels = labels[:MAX_LENGTH]
            attention_mask = attention_mask[:MAX_LENGTH]
        
        all_input_ids.append(input_ids)
        all_labels.append(labels)
        all_attention_mask.append(attention_mask)
    
    return {
        "input_ids": all_input_ids,
        "labels": all_labels,
        "attention_mask": all_attention_mask,
    }

def build_tokenized_cache():
    print(f"Tokenizing dataset with {NUM_PROC} processes...")
    dataset_tokenized_local = dataset_pc.map(
        tokenize_function,
        batched=True,
        batch_size=1000,
        num_proc=NUM_PROC,
        remove_columns=dataset_pc.column_names,
        desc="Tokenizing dataset",
    )
    dataset_tokenized_local.save_to_disk(tokenized_cache_dir)
    os.makedirs(tokenized_cache_dir, exist_ok=True)
    with open(tokenized_done_marker, "w") as f:
        f.write("done")
    print(f"Tokenized dataset saved to: {tokenized_cache_dir}")
    return dataset_tokenized_local


def tokenized_cache_is_valid(sample):
    input_ids = sample.get("input_ids")
    labels = sample.get("labels")
    attn = sample.get("attention_mask")

    if isinstance(input_ids, dict):
        nested_input_ids = input_ids.get("input_ids")
        nested_attn = input_ids.get("attention_mask")
        return isinstance(nested_input_ids, list) and isinstance(labels, list) and (
            isinstance(attn, list) or isinstance(nested_attn, list)
        )

    return isinstance(input_ids, list) and isinstance(labels, list) and isinstance(attn, list)


if is_main_process():
    if os.path.exists(tokenized_done_marker):
        print(f"Using existing tokenized dataset: {tokenized_cache_dir}")
        dataset_tokenized = load_from_disk(tokenized_cache_dir)
        if not tokenized_cache_is_valid(dataset_tokenized[0]):
            print("Detected incompatible tokenized cache format. Rebuilding cache...")
            shutil.rmtree(tokenized_cache_dir, ignore_errors=True)
            dataset_tokenized = build_tokenized_cache()
    else:
        dataset_tokenized = build_tokenized_cache()

    with open(tokenized_ready_marker, "w") as f:
        f.write("ready")
else:
    while not os.path.exists(tokenized_ready_marker):
        time.sleep(1)
    time.sleep(1)
    dataset_tokenized = load_from_disk(tokenized_cache_dir)


# ------------------------------
# Trainer config
# ------------------------------
args = SFTConfig(
    output_dir=output_dir,
    max_length=MAX_LENGTH,
    per_device_train_batch_size=4,
    num_train_epochs=1,
    gradient_accumulation_steps=8,
    max_grad_norm=1.0,
    save_strategy="epoch",
    save_only_model=True,
    report_to="wandb",
    logging_strategy="steps",
    logging_steps=10,
    learning_rate=5e-5,
    seed=SEED,
    # PERFORMANCE FLAGS
    bf16=True,                 # Use BFloat16 (native to OLMo/Ampere GPUs)
    fp16=False,                # Disable MP format
    tf32=True,                 # Allow TF32 matmul
    dataloader_num_workers=2,  # Prevent CPU bottleneck
    dataloader_pin_memory=True,
)

# ------------------------------
# Debug: Inspect processed examples before training
# ------------------------------

if is_main_process():
    sample = dataset_tokenized[0]
    # Some cached datasets store input_ids as a nested dict instead of a flat list.
    raw_input_ids = sample["input_ids"]
    if isinstance(raw_input_ids, dict):
        input_seq = raw_input_ids.get("input_ids", [])
        attn_seq = sample.get("attention_mask", raw_input_ids.get("attention_mask", []))
    else:
        input_seq = raw_input_ids
        attn_seq = sample["attention_mask"]

    input_ids = [int(x) for x in input_seq]
    labels = [int(x) for x in sample["labels"]]
    attn = [int(x) for x in attn_seq]

    seq_len = sum(attn)
    input_ids = input_ids[:seq_len]
    labels = labels[:seq_len]

    trained_ids = [tid for tid, lab in zip(input_ids, labels) if lab != -100]
    masked_nonpad_ids = [tid for tid, lab in zip(input_ids, labels) if lab == -100]

    print("\n=== TOKENIZATION DEBUG ===")
    print("FULL (no padding):")
    print(tokenizer.decode(input_ids, skip_special_tokens=False))

    print("\nMASKED (prompt, no padding):")
    print(tokenizer.decode(masked_nonpad_ids, skip_special_tokens=False))

    print("\nTRAINED (completion):")
    print(tokenizer.decode(trained_ids, skip_special_tokens=False))

    print("\nSUMMARY:")
    print("seq_len:", seq_len)
    print("masked:", sum(l == -100 for l in labels))
    print("trained:", sum(l != -100 for l in labels))

    num_masked = sum(l == -100 for l in labels)
    print(f"\nLabel boundary check:")
    print(f"Number of masked tokens (prompt): {num_masked}")

    first_trained_tokens = trained_ids[:min(30, len(trained_ids))]
    print(f"\nFirst 30 trained tokens:")
    print(tokenizer.decode(first_trained_tokens, skip_special_tokens=False))

    full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
    assistant_count = full_text.count("<|assistant|>")
    print(f"\nAssistant header count in FULL: {assistant_count}")
    print("==========================\n")

# ------------------------------
# Trainer
# ------------------------------
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset_tokenized,
    args=args,
    processing_class=tokenizer,
)

# ------------------------------
# Train
# ------------------------------
trainer.train()
