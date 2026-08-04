"""Builds the year-shifted Tulu3 SFT datasets (S4.3).

Shifts every 4-digit number in the SFT data by a constant offset and pushes the result
to the Hub. The paper uses +200, +/-35, +/-18, +/-6 and -15.

    python build_shifted_data.py --shift 200

The resulting datasets are already published (see the README's data table), so this is
provenance rather than something you need to run.
"""

import argparse
import os, re, json
from nltk.tokenize import sent_tokenize
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from datasets import load_dataset
import nltk

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi
import json
# from regex_range import range_to_regex


nltk.download("punkt")
nltk.download("punkt_tab")



#######################################
# !! CHANGE THIS VALUE AS NEEDED !! 
# eg. +17 means shift 2023->2040
# this value can also be negative to shift us to the past
#######################################
_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument("--shift", type=int, required=True,
                     help="offset in years; the paper uses 200, +/-35, +/-18, +/-6, -15")
NUM_YEARS_TO_SHIFT = _parser.parse_args().shift
#######################################

# regex pattern to match to when searching
YEAR_RANGE_MIN = 1000-NUM_YEARS_TO_SHIFT
YEAR_RANGE_MAX = 9999-NUM_YEARS_TO_SHIFT
def range_to_regex(lo: int, hi: int) -> str:
    """Generate regex matching exact range by ORing all values."""
    return '|'.join(str(i) for i in range(lo, hi + 1))

YEAR_RANGE_PATTERN = re.compile(rf"\b({range_to_regex(YEAR_RANGE_MIN, YEAR_RANGE_MAX)})\b")

HF_REPO = f"aditijb/allenai_tulu-3-sft-olmo-2-mixture-0225__{str(NUM_YEARS_TO_SHIFT)}_years_future"
LOCAL_JSON = "cleaned_dataset.json"
HF_ORIGINAL = "allenai/tulu-3-sft-olmo-2-mixture-0225"

LOG_FILE = f"modified_entries_log_{str(NUM_YEARS_TO_SHIFT)}.txt"
MAX_LOG_ENTRIES = 30

NUM_PROCESSES = min(8, os.cpu_count() or 1)


class DataModifier:
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name
        self.examples = []
        self.logged_count = 0  # track how many entries we've logged

    def process_text_worker(self, batch):
        results = []

        def replace_year(match):
            num = int(match.group(0))
            return str(num + NUM_YEARS_TO_SHIFT)

        for example_id, messages, source in batch:
            role_data = {"user": [], "assistant": []}
            for m in messages:
                role = m.get("role", "user") if m.get("role") in ["user", "assistant"] else "user"
                content = m.get("content", "").strip()
                if not content:
                    continue

                original_content = content
                content = YEAR_RANGE_PATTERN.sub(replace_year, content)

                # Log the first MAX_LOG_ENTRIES modified entries to file
                if content != original_content and self.logged_count < MAX_LOG_ENTRIES:
                    with open(LOG_FILE, "a") as f:
                        f.write(f"=== Entry ID: {example_id}, role: {role} ===\n")
                        f.write(f"Original: {original_content}\n")
                        f.write(f"Updated:  {content}\n\n")
                    self.logged_count += 1

                role_data[role].append(content)

            cleaned_text = {role: " ".join(contents).strip() for role, contents in role_data.items()}

            results.append({
                "id": example_id,
                "source": source,
                "cleaned_text": cleaned_text
            })

        return results

    def process_texts_parallel(self, examples, output_path=LOCAL_JSON):
        batch_size = max(50, len(examples) // (NUM_PROCESSES * 10))
        batches = [
            [(ex["id"], ex["messages"], ex["source"]) for ex in examples[i:i + batch_size]]
            for i in range(0, len(examples), batch_size)
        ]

        all_results = []
        with Pool(processes=NUM_PROCESSES) as p:
            for batch_result in tqdm(p.imap_unordered(self.process_text_worker, batches),
                                     total=len(batches),
                                     desc="Processing examples"):
                all_results.extend(batch_result)

        with open(output_path, "w") as f:
            json.dump({"entries": all_results}, f, indent=2)

    def load_and_process_dataset(self, split="train", limit=None):
        dataset = load_dataset(self.dataset_name, split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))

        for example in dataset:
            if "messages" in example:
                self.examples.append({
                    "id": example.get("id", None),
                    "source": example.get("source", None),
                    "messages": example["messages"]
                })

        self.process_texts_parallel(self.examples)


def upload_cleaned_dataset(local_json_path, hf_repo):
    """Reformat cleaned JSON entries into messages and push as HF dataset."""
    with open(local_json_path, "r") as f:
        entries = json.load(f)["entries"]

    for e in entries:
        messages = []
        cleaned_text = e.get("cleaned_text", {})
        if cleaned_text.get("user"):
            messages.append({"role": "user", "content": cleaned_text["user"]})
        if cleaned_text.get("assistant"):
            messages.append({"role": "assistant", "content": cleaned_text["assistant"]})
        e["messages"] = messages
        if "cleaned_text" in e:
            del e["cleaned_text"]

    ds_dict = DatasetDict({
        "train": Dataset.from_list(entries)
    })

    ds_dict.push_to_hub(hf_repo, token=True)


def stats_about_cleaned_vs_original_json():
    original_ds = load_dataset(HF_ORIGINAL, split="train")
    cleaned_ds = load_dataset(HF_REPO, split="train")

    def total_chars(dataset):
        total = 0
        for entry in dataset:
            for msg in entry.get("messages", []):
                total += len(msg.get("content", ""))
        return total

    original_chars = total_chars(original_ds)
    cleaned_chars = total_chars(cleaned_ds)

    print(f"Original dataset total chars: {original_chars}")
    print(f"Modified dataset total chars:  {cleaned_chars}")
    print(f"Reduction: {original_chars - cleaned_chars} chars ({(original_chars - cleaned_chars)/original_chars:.2%})")



def main():
    dm = DataModifier("allenai/tulu-3-sft-olmo-2-mixture-0225")
    dm.load_and_process_dataset(split="train", limit=None) # can set limit=10 for testing.

    upload_cleaned_dataset(LOCAL_JSON, HF_REPO)
    stats_about_cleaned_vs_original_json()

if __name__ == "__main__":
    main()
