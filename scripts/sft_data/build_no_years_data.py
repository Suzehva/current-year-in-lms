"""Builds the no-years Tulu3 SFT dataset (S4.3).

Drops every training example containing a number >= 1000, keeping 76% of the data.

    python build_no_years_data.py

Already published (see the README's data table); this is provenance.
"""

import os
import re
import json
from multiprocessing import Pool, Value, Lock
from tqdm import tqdm
from datasets import load_dataset, Dataset, DatasetDict

NUM_PROCESSES = min(8, os.cpu_count() or 1)

# ===============================
# Regex for ANY digit sequence
# ===============================
ANY_DIGIT_SEQ = re.compile(r"\d+")

LOCAL_JSON = "filtered_dataset_no_geq_1000.json"
STATS_LOG = "dataset_stats_no_geq_1000.txt"

# ===============================
# Global stats
# ===============================
STATS_LOCK = Lock()
TOTAL_EXAMPLES_SEEN = Value("q", 0)
TOTAL_EXAMPLES_REMOVED = Value("q", 0)


class DataModifier:
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name
        self.examples = []


    def example_has_number_geq_1000(self, messages):
        for m in messages:
            text = m.get("content", "")
            for match in ANY_DIGIT_SEQ.findall(text):
                # strip away all leading 0's in the number.
                stripped = match.lstrip("0")

                # value is 0 (e.g. "0000"), so post-stripping is empty.
                if not stripped:
                    continue

                # small numbers (< 1000)
                if len(stripped) <= 3:
                    continue

                # everything else is >= 1000
                return True

        return False



    def process_text_worker(self, batch):
        results = []

        for example_id, messages, source in batch:
            with STATS_LOCK:
                TOTAL_EXAMPLES_SEEN.value += 1

            if self.example_has_number_geq_1000(messages):
                with STATS_LOCK:
                    TOTAL_EXAMPLES_REMOVED.value += 1
                continue  # drop entire example

            results.append({
                "id": example_id,
                "source": source,
                "messages": messages
            })

        return results

    def process_texts_parallel(self, examples, output_path=LOCAL_JSON):
        batch_size = max(50, len(examples) // (NUM_PROCESSES * 10))
        batches = [
            [(ex["id"], ex["messages"], ex["source"])
             for ex in examples[i:i + batch_size]]
            for i in range(0, len(examples), batch_size)
        ]

        all_results = []
        with Pool(processes=NUM_PROCESSES) as p:
            for batch_result in tqdm(
                p.imap_unordered(self.process_text_worker, batches),
                total=len(batches),
                desc="Filtering examples"
            ):
                all_results.extend(batch_result)

        with open(output_path, "w") as f:
            json.dump({"entries": all_results}, f, indent=2)

        with open(STATS_LOG, "w") as f:
            f.write(f"Total examples seen: {TOTAL_EXAMPLES_SEEN.value}\n")
            f.write(f"Total examples removed (>=1000 or >4000-digit run): {TOTAL_EXAMPLES_REMOVED.value}\n")
            f.write(f"Total examples kept: {len(all_results)}\n")

    def load_and_process_dataset(self, split="train", limit=None):
        dataset = load_dataset(self.dataset_name, split=split)
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))

        for example in dataset:
            if "messages" in example:
                self.examples.append({
                    "id": example.get("id"),
                    "source": example.get("source"),
                    "messages": example["messages"]
                })

        self.process_texts_parallel(self.examples)


# ===============================
# Upload helper
# ===============================
def upload_cleaned_dataset(local_json_path, hf_repo):
    with open(local_json_path, "r") as f:
        entries = json.load(f)["entries"]

    ds_dict = DatasetDict({
        "train": Dataset.from_list(entries)
    })

    ds_dict.push_to_hub(hf_repo, token=True)


# ===============================
# Entrypoint
# ===============================
def main():
    dm = DataModifier("allenai/tulu-3-sft-olmo-2-mixture-0225")
    dm.load_and_process_dataset(split="train", limit=None)

    upload_cleaned_dataset(
        LOCAL_JSON,
        "aditijb/allenai_tulu-3-sft-olmo-2-mixture-0225__no_examples_geq_1000"
    )


if __name__ == "__main__":
    main()
