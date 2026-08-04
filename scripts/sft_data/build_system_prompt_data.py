"""Builds the system-prompt Tulu3 SFT datasets (S5.1).

Prepends a system message stating the current date to every training example, so the
model learns to read the year from its system prompt.

    python build_system_prompt_data.py --variant current_year

Already published (see the README's data table); this is provenance.
"""

import argparse

from datasets import Dataset, DatasetDict, load_dataset

HF_ORIGINAL = "allenai/tulu-3-sft-olmo-2-mixture-0225"

VARIANTS = {
    "current_year": (
        "The current year is 2023.",
        "aditijb/allenai_tulu-3-sft-olmo-2-mixture-0225__system_prompt_2023",
    ),
    "today_date": (
        "Today Date: 26 Jul 2023",
        "aditijb/allenai_tulu-3-sft-olmo-2-mixture-0225__system_prompt_today_date_2023",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    args = parser.parse_args()
    system_prompt, hf_repo = VARIANTS[args.variant]

    dataset = load_dataset(HF_ORIGINAL, split="train")
    entries = []
    for example in dataset:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(example.get("messages", []))
        entries.append({
            "id": example.get("id"),
            "source": example.get("source"),
            "messages": messages,
        })

    print(f"{len(entries)} examples -> {hf_repo}")
    DatasetDict({"train": Dataset.from_list(entries)}).push_to_hub(hf_repo, token=True)


if __name__ == "__main__":
    main()
