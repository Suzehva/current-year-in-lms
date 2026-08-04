"""Counts year-tense associations in pre-tokenized training-data shards.

This is the counting method of record for the n-gram and co-occurrence models behind
Table 4 and the tense-distribution analysis. It is **reference code**: it cannot be run
from the shipped release, because it consumes pre-tokenized OLMo2 `.npy` shards
(4096-token blocks) that are not distributable. Point OLMO_DATA_DIR at such a directory
to use it.

  in_year_tense_counts           "in [year]" co-occurring with a tense verb in the same
                                 sentence chunk        -> co-occurrence model
  in_year_there_tense_counts     tense verb directly after "In [year] there"
                                                       -> n-gram model

What is verified: `count_shard` reproduces the original per-shard ground-truth counts
**exactly** -- zero per-year, per-tense differences on both models, confirmed twice on a
recovered shard slice.

What is not: `data/aggregated_counts.json` was produced by this counting logic plus a
dataset-keyed aggregation step (`olmo` / `dolmino` / `unknown`, each carrying
prompt_exact_match_counts, prompt_continuations, files_processed, total_files) that is
not part of this module -- see aggregate_shards below. Treat the shipped aggregate as
the artifact and this file as the documentation of how the counting was done.

Year frequency counts are in corpus.py.
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

TOKENIZER = "allenai/OLMo-2-0425-1B"
TOKEN_BLOCK_SIZE = 4096
DECODE_BATCH_SIZE = 100
YEAR_RANGE = (1000, 9999)
TENSES = ("was", "were", "is", "are", "will")
SENTENCE_CHUNK_WORDS = 20

def _compile_patterns(year_range=YEAR_RANGE, tenses=TENSES):
    years = "|".join(str(y) for y in range(year_range[0], year_range[1] + 1))
    variants = []
    for t in tenses:
        variants.extend([t.lower(), t.title(), t.upper()])
    tense = "|".join(re.escape(v) for v in variants)
    return {
        "tenses": re.compile(rf"\b({tense})\b"),
        "in_year": re.compile(rf"\bin\s+({years})\b", re.IGNORECASE),
        "in_year_there_tense": re.compile(
            rf"\bin\s+({years})\s+there\s+({tense})\b", re.IGNORECASE
        ),
    }


def _chunk_sentence(sentence: str, max_words: int = SENTENCE_CHUNK_WORDS) -> list[str]:
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [
        " ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)
    ]


def _count_text(text, patterns, sent_tokenize, counts) -> int:
    """Accumulate all four measures for one decoded block. Returns text size in bytes."""
    if not text:
        return 0

    # Co-occurrence: a tense verb sharing a sentence chunk with "in [year]".
    for sentence in sent_tokenize(text):
        for chunk in _chunk_sentence(sentence):
            years = patterns["in_year"].findall(chunk)
            if not years:
                continue
            tenses = patterns["tenses"].findall(chunk)
            if not tenses:
                continue
            for year in years:
                per_year = counts["in_year_tense_counts"].setdefault(year, Counter())
                for t in tenses:
                    per_year[t.lower()] += 1

    # N-gram: tense verb directly following "In [year] there", over the whole block.
    for year, tense in patterns["in_year_there_tense"].findall(text):
        counts["in_year_there_tense_counts"].setdefault(year, Counter())[tense.lower()] += 1

    return len(text.encode("utf-8"))


def _empty_counts():
    return {
        "in_year_tense_counts": {},
        "in_year_there_tense_counts": {},
    }


def _to_jsonable(counts, **meta):
    out = {
        "in_year_tense_counts": {y: dict(c) for y, c in counts["in_year_tense_counts"].items()},
        "in_year_there_tense_counts": {y: dict(c) for y, c in counts["in_year_there_tense_counts"].items()},
    }
    out.update(meta)
    return out


def count_shard(
    npy_path,
    max_blocks: int | None = None,
    tokenizer_name: str = TOKENIZER,
    show_progress: bool = True,
) -> dict:
    """Count one .npy shard of uint32 token blocks."""
    from nltk.tokenize import sent_tokenize

    npy_path = Path(npy_path)
    patterns = _compile_patterns()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    data = np.memmap(npy_path, mode="r", dtype=np.uint32)
    usable = (data.size // TOKEN_BLOCK_SIZE) * TOKEN_BLOCK_SIZE
    blocks = data[:usable].reshape((-1, TOKEN_BLOCK_SIZE))
    if max_blocks is not None:
        blocks = blocks[:max_blocks]

    counts = _empty_counts()
    n_blocks = blocks.shape[0]
    text_bytes = 0
    progress = tqdm(total=n_blocks, desc=npy_path.name, disable=not show_progress)
    try:
        for i in range(0, n_blocks, DECODE_BATCH_SIZE):
            batch = blocks[i : i + DECODE_BATCH_SIZE]
            for text in tokenizer.batch_decode(batch.tolist(), skip_special_tokens=True):
                text_bytes += _count_text(text, patterns, sent_tokenize, counts)
                progress.update(1)
    finally:
        progress.close()
        del blocks, data

    return _to_jsonable(
        counts,
        shard=npy_path.name,
        blocks_counted=n_blocks,
        text_bytes=text_bytes,
        tokenizer_name=tokenizer_name,
        token_block_size=TOKEN_BLOCK_SIZE,
        year_range=list(YEAR_RANGE),
        tenses=list(TENSES),
    )


def count_corpus(source_dir, shard_dir, max_shards: int | None = None) -> list[Path]:
    """Count every .npy shard in source_dir, one JSON per shard in shard_dir.

    Skips shards already counted so an interrupted scan can resume; delete a
    shard's JSON to recount it.
    """
    source_dir, shard_dir = Path(source_dir), Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    npy_files = sorted(source_dir.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files in {source_dir}")
    if max_shards is not None:
        npy_files = npy_files[:max_shards]

    written = []
    for npy_path in npy_files:
        out_path = shard_dir / f"{npy_path.stem}.json"
        if out_path.exists():
            print(f"Skipping {npy_path.name} (already counted)")
        else:
            with open(out_path, "w") as f:
                json.dump(count_shard(npy_path), f)
            print(f"Wrote {out_path}")
        written.append(out_path)
    return written


def aggregate_shards(shard_dir, out_path) -> dict:
    """Not shipped: this is not the aggregation that produced data/aggregated_counts.json.

    The original version summed per-shard counts into a single flat payload. The shipped
    aggregate is keyed by dataset (`olmo` / `dolmino` / `unknown`), and each entry carries
    prompt_exact_match_counts, prompt_continuations, files_processed and total_files, none
    of which this module produces. Shipping the flat version would imply the aggregate is
    reproducible from it, which it is not.

    Use `count_shard` for the per-shard counts (that part is verified exact against the
    original ground truth) and treat data/aggregated_counts.json as the artifact.
    """
    raise NotImplementedError(
        "aggregate_shards is not the aggregation used for data/aggregated_counts.json; "
        "see this function's docstring. count_shard is the verified part of this module."
    )
