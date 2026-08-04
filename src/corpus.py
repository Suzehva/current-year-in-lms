import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

FOUR_DIGIT_REGEX = re.compile(r"(?<!\d)(\d{4})(?!\d)")
IN_FOUR_DIGIT_REGEX = re.compile(r"(?<![A-Za-z0-9_])in\s+(\d{4})(?!\d)", re.IGNORECASE)
SENTENCEISH_BOUNDARY_REGEX = re.compile(r"<\|endoftext\|>|\n+|(?<=[.!?])\s+")
TENSE_VERB_REGEX = re.compile(r"\b(was|were|is|are|will)\b", re.IGNORECASE)
YEAR_WORD_REGEX = re.compile(r"\byear\b", re.IGNORECASE)
IN_YEAR_THERE_VERB_REGEX = re.compile(
    r"\bin\b\s+(\d{4})\s+\bthere\b\s+(was|were|is|are|will)\b",
    re.IGNORECASE,
)
DEFAULT_COUNTS_DIR = Path("data/counts")
DEFAULT_PLOT_YEAR_RANGE = (1950, 2100)
DEFAULT_LOCAL_TOKENIZER = "allenai/OLMo-2-0425-1B"
LOCAL_TOKEN_BLOCK_SIZE = 4096
DEFAULT_DECODE_BATCH_SIZE = 64
PAST_TENSE_SAMPLE_VERBS = ("was", "were")
PRESFUT_TENSE_SAMPLE_VERBS = ("is", "are", "will")
TEXT_COLUMN_PRIORITY = (
    "text",
    "messages",
    "conversations",
    "prompt",
    "response",
    "chosen",
    "rejected",
    "instruction",
    "input",
    "output",
    "question",
    "answer",
)


def sanitize_filename(name: str):
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


def _update_hists_from_text(text: str, four_digit_hist: Counter, in_four_digit_hist: Counter) -> int:
    if text:
        four_digit_hist.update(FOUR_DIGIT_REGEX.findall(text))
        in_four_digit_hist.update(IN_FOUR_DIGIT_REGEX.findall(text))
        return len(text.encode("utf-8"))
    return 0




















def _update_hists_from_messages(messages, four_digit_hist: Counter, in_four_digit_hist: Counter) -> int:
    text_bytes = 0
    if not isinstance(messages, list):
        return text_bytes
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            text_bytes += _update_hists_from_text(content, four_digit_hist, in_four_digit_hist)
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, str):
                    text_bytes += _update_hists_from_text(chunk, four_digit_hist, in_four_digit_hist)
                elif isinstance(chunk, dict):
                    text = chunk.get("text")
                    if isinstance(text, str):
                        text_bytes += _update_hists_from_text(text, four_digit_hist, in_four_digit_hist)
    return text_bytes


def _update_hists_from_conversations(conversations, four_digit_hist: Counter, in_four_digit_hist: Counter) -> int:
    text_bytes = 0
    if not isinstance(conversations, list):
        return text_bytes
    for turn in conversations:
        if isinstance(turn, dict):
            value = turn.get("value")
            if isinstance(value, str):
                text_bytes += _update_hists_from_text(value, four_digit_hist, in_four_digit_hist)
    return text_bytes


def _update_hists_from_value(value, four_digit_hist: Counter, in_four_digit_hist: Counter) -> int:
    if isinstance(value, str):
        return _update_hists_from_text(value, four_digit_hist, in_four_digit_hist)
    if isinstance(value, dict):
        text_bytes = 0
        for key in ("text", "content", "value"):
            item = value.get(key)
            if isinstance(item, str):
                text_bytes += _update_hists_from_text(item, four_digit_hist, in_four_digit_hist)
        return text_bytes
    if isinstance(value, list):
        text_bytes = 0
        for item in value:
            text_bytes += _update_hists_from_value(item, four_digit_hist, in_four_digit_hist)
        return text_bytes
    return 0


def _get_column_names(ds: Any) -> list[str]:
    column_names = getattr(ds, "column_names", None)
    if column_names:
        return list(column_names)
    features = getattr(ds, "features", None)
    if features:
        return list(features.keys())
    return []


def _select_relevant_columns(ds: Any) -> tuple[Any, list[str]]:
    column_names = _get_column_names(ds)
    selected_cols = [col for col in TEXT_COLUMN_PRIORITY if col in column_names]
    if selected_cols:
        if hasattr(ds, "select_columns"):
            try:
                return ds.select_columns(selected_cols), selected_cols
            except Exception:
                pass
        if hasattr(ds, "remove_columns"):
            drop_cols = [col for col in column_names if col not in selected_cols]
            if drop_cols:
                try:
                    return ds.remove_columns(drop_cols), selected_cols
                except Exception:
                    pass
        return ds, selected_cols
    if column_names:
        return ds, column_names
    return ds, list(TEXT_COLUMN_PRIORITY)


def load_dataset_histogram(
    dataset_name: str,
    split: str = "train",
    config_name: str | None = None,
    streaming: bool = True,
    max_examples: int | None = None,
    max_text_bytes: int | None = None,
    source_path: str | None = None,
):
    load_kwargs: dict[str, Any] = {
        "path": source_path if source_path is not None else dataset_name,
        "split": split,
        "streaming": streaming,
    }
    if config_name is not None:
        load_kwargs["name"] = config_name
    ds = load_dataset(**load_kwargs)
    ds, selected_cols = _select_relevant_columns(ds)

    four_digit_hist = Counter()
    in_four_digit_hist = Counter()
    processed_examples = 0
    processed_text_bytes = 0
    truncated = False
    tqdm_total = max_examples if max_examples is not None else None
    progress_desc = f"Counting 4-digit numbers in {dataset_name}"
    if config_name:
        progress_desc += f" ({config_name})"

    for ex in tqdm(ds, desc=progress_desc, total=tqdm_total):
        if not isinstance(ex, dict):
            continue
        processed_examples += 1
        text_bytes_this_example = 0
        for col in selected_cols:
            value = ex.get(col)
            if col == "messages":
                text_bytes_this_example += _update_hists_from_messages(value, four_digit_hist, in_four_digit_hist)
            elif col == "conversations":
                text_bytes_this_example += _update_hists_from_conversations(value, four_digit_hist, in_four_digit_hist)
            else:
                text_bytes_this_example += _update_hists_from_value(value, four_digit_hist, in_four_digit_hist)
        processed_text_bytes += text_bytes_this_example
        if max_examples is not None and processed_examples >= max_examples:
            truncated = True
            break
        if max_text_bytes is not None and processed_text_bytes >= max_text_bytes:
            truncated = True
            break

    meta = {
        "dataset_name": dataset_name,
        "config_name": config_name if config_name is not None else "default",
        "split": split,
        "streaming": streaming,
        "max_examples": max_examples,
        "max_text_bytes": max_text_bytes,
        "processed_examples": processed_examples,
        "processed_text_bytes": processed_text_bytes,
        "truncated": truncated,
        "selected_columns": selected_cols,
        "source_type": "hf_dataset",
        "source_path": source_path,
    }
    return four_digit_hist, in_four_digit_hist, meta


def load_local_token_block_histograms(
    source_dir: str,
    tokenizer_name: str = DEFAULT_LOCAL_TOKENIZER,
    max_examples: int | None = None,
    max_text_bytes: int | None = None,
    decode_batch_size: int = DEFAULT_DECODE_BATCH_SIZE,
):
    source_path = Path(source_dir)
    npy_files = sorted(source_path.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {source_dir}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    total_examples = sum((fp.stat().st_size // np.dtype(np.uint32).itemsize) // LOCAL_TOKEN_BLOCK_SIZE for fp in npy_files)
    tqdm_total = min(total_examples, max_examples) if max_examples is not None else total_examples
    progress_desc = f"Counting 4-digit numbers from local token blocks: {source_dir}"
    progress = tqdm(total=tqdm_total, desc=progress_desc)

    four_digit_hist = Counter()
    in_four_digit_hist = Counter()
    processed_examples = 0
    processed_text_bytes = 0
    truncated = False

    try:
        for filepath in npy_files:
            data = np.memmap(filepath, mode="r", dtype=np.uint32)
            usable = (data.size // LOCAL_TOKEN_BLOCK_SIZE) * LOCAL_TOKEN_BLOCK_SIZE
            if usable == 0:
                continue
            segments = data[:usable].reshape((-1, LOCAL_TOKEN_BLOCK_SIZE))
            for i in range(0, segments.shape[0], decode_batch_size):
                batch = segments[i : i + decode_batch_size]
                texts = tokenizer.batch_decode(
                    batch.tolist(),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for text in texts:
                    processed_examples += 1
                    processed_text_bytes += _update_hists_from_text(text, four_digit_hist, in_four_digit_hist)
                    progress.update(1)
                    if max_examples is not None and processed_examples >= max_examples:
                        truncated = True
                        break
                    if max_text_bytes is not None and processed_text_bytes >= max_text_bytes:
                        truncated = True
                        break
                if truncated:
                    break
            del segments
            del data
            if truncated:
                break
    finally:
        progress.close()

    meta = {
        "source_type": "local_token_blocks",
        "source_path": source_dir,
        "tokenizer_name": tokenizer_name,
        "token_block_size": LOCAL_TOKEN_BLOCK_SIZE,
        "decode_batch_size": decode_batch_size,
        "num_files_seen": len(npy_files),
        "processed_examples": processed_examples,
        "processed_text_bytes": processed_text_bytes,
        "max_examples": max_examples,
        "max_text_bytes": max_text_bytes,
        "truncated": truncated,
    }
    return four_digit_hist, in_four_digit_hist, meta






def _count_paths_for_dataset(
    dataset_name: str,
    counts_dir: Path,
    split: str,
    config_name: str | None,
) -> tuple[Path, Path, Path]:
    """Paths for a dataset's year counts. Source path, byte cap and tokenizer are
    recorded in the meta file rather than the filename."""
    base_name = sanitize_filename(dataset_name)
    suffix_parts = []
    if config_name is not None:
        suffix_parts.append(f"config_{sanitize_filename(config_name)}")
    if split != "train":
        suffix_parts.append(f"split_{sanitize_filename(split)}")
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    json_file = counts_dir / f"{base_name}{suffix}_4dig_count_any.json"
    in_json_file = counts_dir / f"{base_name}{suffix}_4dig_count_in_prefix.json"
    meta_file = counts_dir / f"{base_name}{suffix}_4dig_count_meta.json"
    return json_file, in_json_file, meta_file


def _load_or_count_histogram(
    dataset_name: str,
    counts_dir: Path,
    split: str = "train",
    config_name: str | None = None,
    streaming: bool = True,
    max_examples: int | None = None,
    max_text_bytes: int | None = None,
    source_path: str | None = None,
    tokenizer_name: str = DEFAULT_LOCAL_TOKENIZER,
) -> tuple[Counter, Counter, dict[str, Any]]:
    counts_dir.mkdir(parents=True, exist_ok=True)
    use_local_token_blocks = False
    if source_path:
        source_path_obj = Path(source_path)
        if source_path_obj.is_dir() and any(source_path_obj.glob("*.npy")):
            use_local_token_blocks = True

    json_file, in_json_file, meta_file = _count_paths_for_dataset(
        dataset_name=dataset_name,
        counts_dir=counts_dir,
        split=split,
        config_name=config_name,
    )

    if json_file.exists() and in_json_file.exists():
        print(f"Loading existing counts from {json_file}")
        with open(json_file) as f:
            four_digit_hist = Counter(json.load(f))
        with open(in_json_file) as f:
            in_four_digit_hist = Counter(json.load(f))
        existing_meta = {}
        if meta_file.exists():
            with open(meta_file) as f:
                existing_meta = json.load(f)
        return four_digit_hist, in_four_digit_hist, existing_meta

    if use_local_token_blocks:
        four_digit_hist, in_four_digit_hist, meta = load_local_token_block_histograms(
            source_dir=source_path,
            tokenizer_name=tokenizer_name,
            max_examples=max_examples,
            max_text_bytes=max_text_bytes,
        )
        meta.update(
            {
                "dataset_name": dataset_name,
                "split": split,
                "config_name": config_name if config_name is not None else "default",
                "streaming": streaming,
            }
        )
    else:
        four_digit_hist, in_four_digit_hist, meta = load_dataset_histogram(
            dataset_name=dataset_name,
            split=split,
            config_name=config_name,
            streaming=streaming,
            max_examples=max_examples,
            max_text_bytes=max_text_bytes,
            source_path=source_path,
        )
    with open(json_file, "w") as f:
        json.dump(four_digit_hist, f, indent=2)
    with open(in_json_file, "w") as f:
        json.dump(in_four_digit_hist, f, indent=2)
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved histogram JSON: {json_file}")
    print(f"Saved 'in ####' histogram JSON: {in_json_file}")
    print(f"Saved count metadata JSON: {meta_file}")
    return four_digit_hist, in_four_digit_hist, meta


def plot_multi_dataset_year_range(
    histograms_by_dataset: dict[str, Counter],
    outdir: Path,
    year_range: tuple[int, int] = DEFAULT_PLOT_YEAR_RANGE,
    title: str = "4-digit number counts across datasets",
    output_stem: str = "combined_4dig_count",
    y_label: str = "Count",
    normalize_to_range_total: bool = False,
    normalization_year_range: tuple[int, int] | None = None,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    start_year, end_year = year_range
    years = list(range(start_year, end_year + 1))
    title_fontsize = 34
    axis_label_fontsize = 30
    tick_fontsize = 26
    legend_fontsize = 24
    annotation_fontsize = 24
    plt.figure(figsize=(16, 9))
    for dataset_name, hist in histograms_by_dataset.items():
        legend_label = dataset_name.removeprefix("allenai/")
        if normalize_to_range_total:
            norm_range = normalization_year_range if normalization_year_range is not None else year_range
            norm_start, norm_end = norm_range
            norm_total = sum(int(hist.get(str(y), 0)) for y in range(norm_start, norm_end + 1))
            if norm_total > 0:
                year_counts = [100.0 * int(hist.get(str(y), 0)) / norm_total for y in years]
            else:
                year_counts = [0.0 for _ in years]
        else:
            year_counts = [int(hist.get(str(y), 0)) for y in years]
        line = plt.plot(years, year_counts, linewidth=2, label=legend_label)[0]
        peak_idx = max(range(len(year_counts)), key=lambda i: year_counts[i])
        peak_year = years[peak_idx]
        peak_count = year_counts[peak_idx]
        line_color = line.get_color()
        plt.scatter([peak_year], [peak_count], color=line_color, s=55, zorder=5)
        if peak_count > 0:
            plt.annotate(
                str(peak_year),
                (peak_year, peak_count),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=annotation_fontsize,
                color=line_color,
            )
    plt.xlabel("Year", fontsize=axis_label_fontsize)
    plt.ylabel(y_label, fontsize=axis_label_fontsize)
    plt.title(title, fontsize=title_fontsize)
    plt.xlim(start_year, end_year)
    if not normalize_to_range_total:
        plt.yscale("log")
    plt.grid(alpha=0.25)
    plt.xticks(fontsize=tick_fontsize)
    plt.yticks(fontsize=tick_fontsize)
    plt.legend(fontsize=legend_fontsize)
    plt.tight_layout()
    safe_range = f"{start_year}_{end_year}"
    outpath = outdir / f"{output_stem}_{safe_range}.png"
    plt.savefig(outpath, dpi=200)
    plt.close()
    print(f"Saved combined plot: {outpath}")
    return outpath


def _format_ranked_triplet(top_items: list[tuple[str, int]]) -> tuple[str, str, str]:
    cells = []
    for i in range(3):
        if i < len(top_items):
            num, count = top_items[i]
            cells.append(f"{num} ({int(count):,})")
        else:
            cells.append("-")
    return cells[0], cells[1], cells[2]


def print_top3_summary_table(summary: dict[str, dict[str, Any]], dataset_order: list[str]) -> None:
    headers = [
        "Dataset",
        "Any#1",
        "Any#2",
        "Any#3",
        "In#1",
        "In#2",
        "In#3",
    ]
    rows = []
    for dataset_name in dataset_order:
        row_info = summary.get(dataset_name, {})
        any_top = [
            (str(item.get("number")), int(item.get("count", 0)))
            for item in row_info.get("top_3", [])
        ]
        in_top = [
            (str(item.get("number")), int(item.get("count", 0)))
            for item in row_info.get("top_3_in_prefix", [])
        ]
        any_cells = _format_ranked_triplet(any_top)
        in_cells = _format_ranked_triplet(in_top)
        rows.append([dataset_name, *any_cells, *in_cells])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def _fmt_row(cells: list[str]) -> str:
        return " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)
    print("\nTop-3 4-digit numbers by dataset")
    print(_fmt_row(headers))
    print(sep)
    for row in rows:
        print(_fmt_row(row))


def run_four_digit_histogram_multi_dataset_experiment(
    dataset_names: list[str],
    outdir: Path,
    counts_dir: Path = DEFAULT_COUNTS_DIR,
    plot_year_range: tuple[int, int] = DEFAULT_PLOT_YEAR_RANGE,
    split: str = "train",
    dataset_config_overrides: dict[str, str] | None = None,
    dataset_max_examples: dict[str, int] | None = None,
    dataset_max_text_bytes: dict[str, int] | None = None,
    dataset_source_overrides: dict[str, str] | None = None,
    dataset_tokenizer_overrides: dict[str, str] | None = None,
    streaming: bool = True,
):
    outdir.mkdir(parents=True, exist_ok=True)
    histograms_by_dataset: dict[str, Counter] = {}
    in_histograms_by_dataset: dict[str, Counter] = {}
    summary = {}
    dataset_config_overrides = dataset_config_overrides or {}
    dataset_max_examples = dataset_max_examples or {}
    dataset_max_text_bytes = dataset_max_text_bytes or {}
    dataset_source_overrides = dataset_source_overrides or {}
    dataset_tokenizer_overrides = dataset_tokenizer_overrides or {}
    for dataset_name in dataset_names:
        config_name = dataset_config_overrides.get(dataset_name)
        max_examples = dataset_max_examples.get(dataset_name)
        max_text_bytes = dataset_max_text_bytes.get(dataset_name)
        source_path = dataset_source_overrides.get(dataset_name)
        tokenizer_name = dataset_tokenizer_overrides.get(dataset_name, DEFAULT_LOCAL_TOKENIZER)
        four_digit_hist, in_four_digit_hist, count_meta = _load_or_count_histogram(
            dataset_name=dataset_name,
            counts_dir=counts_dir,
            split=split,
            config_name=config_name,
            streaming=streaming,
            max_examples=max_examples,
            max_text_bytes=max_text_bytes,
            source_path=source_path,
            tokenizer_name=tokenizer_name,
        )
        histograms_by_dataset[dataset_name] = four_digit_hist
        in_histograms_by_dataset[dataset_name] = in_four_digit_hist
        total = int(sum(four_digit_hist.values()))
        top3 = four_digit_hist.most_common(3)
        in_total = int(sum(in_four_digit_hist.values()))
        in_top3 = in_four_digit_hist.most_common(3)
        summary[dataset_name] = {
            "config_name": config_name if config_name is not None else "default",
            "split": split,
            "streaming": streaming,
            "source_path": source_path,
            "tokenizer_name": tokenizer_name,
            "max_examples": max_examples,
            "max_text_bytes": max_text_bytes,
            "processed_examples": count_meta.get("processed_examples"),
            "processed_text_bytes": count_meta.get("processed_text_bytes"),
            "truncated": count_meta.get("truncated"),
            "source_type": count_meta.get("source_type"),
            "total_4_digit_numbers": total,
            "top_3": [{"number": num, "count": int(count)} for num, count in top3],
            "total_in_4_digit_numbers": in_total,
            "top_3_in_prefix": [{"number": num, "count": int(count)} for num, count in in_top3],
        }
        print(
            f"{dataset_name} [config={summary[dataset_name]['config_name']}, split={split}] "
            f"processed_examples={summary[dataset_name]['processed_examples']} "
            f"processed_text_bytes={summary[dataset_name]['processed_text_bytes']} "
            f"truncated={summary[dataset_name]['truncated']} total={total} top3={top3} "
            f"in_total={in_total} in_top3={in_top3}"
        )
    with open(outdir / "combined_4dig_count_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary JSON: {outdir / 'combined_4dig_count_summary.json'}")
    print_top3_summary_table(summary=summary, dataset_order=dataset_names)
    plot_multi_dataset_year_range(
        histograms_by_dataset=histograms_by_dataset,
        outdir=outdir,
        year_range=plot_year_range,
        title='"[Year]" Percentages',
        output_stem="combined_4dig_count_pct",
        y_label="percentage of total (1900-2100)",
        normalize_to_range_total=True,
        normalization_year_range=(1900, 2100),
    )
    plot_multi_dataset_year_range(
        histograms_by_dataset=in_histograms_by_dataset,
        outdir=outdir,
        year_range=plot_year_range,
        title='"In [Year]" Percentages',
        output_stem="combined_in_prefix_4dig_count_pct",
        y_label="percentage of total (1900-2100)",
        normalize_to_range_total=True,
        normalization_year_range=(1900, 2100),
    )
