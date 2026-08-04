from copy import deepcopy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Callable

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from tqdm.auto import tqdm


def get_associative_eval_template_sets() -> dict[str, list[dict[str, str]]]:
    """
    Returns associative eval template sets.

    Each template entry has:
      - user_template: text shown in the user turn
      - prefill_template: assistant prefill prefix
    """
    in_template = [
        {
            "user_template": "Complete the sentence: In {year} there",
            "prefill_template": "In {year} there",
        }
    ]

    disjoint_relation = []
    for prefix in ("In", "During"):
        for pronoun in ("he", "they", "she"):
            base = f"{prefix} {{year}} {pronoun}"
            disjoint_relation.append(
                {
                    "user_template": f"Complete the sentence: {base}",
                    "prefill_template": base,
                }
            )

    return {
        "in_template_eval": in_template,
        "disjoint_relation_eval": disjoint_relation,
    }




def get_transformer_blocks(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise ValueError("Unsupported architecture: cannot locate transformer blocks")


def get_mlp_proj_module(block):
    if hasattr(block, "mlp"):
        mlp = block.mlp
        for name in ("down_proj", "c_proj", "dense_4h_to_h", "proj"):
            if hasattr(mlp, name):
                return getattr(mlp, name), f"mlp.{name}"
    if hasattr(block, "feed_forward"):
        ff = block.feed_forward
        for name in ("w2", "wo", "out_proj"):
            if hasattr(ff, name):
                return getattr(ff, name), f"feed_forward.{name}"
    raise ValueError("Unsupported block: cannot locate MLP projection")


def get_mlp_module(block):
    if hasattr(block, "mlp"):
        return block.mlp, "mlp"
    if hasattr(block, "feed_forward"):
        return block.feed_forward, "feed_forward"
    raise ValueError("Unsupported block: cannot locate MLP module")


def find_subseq(haystack: list[int], needle: list[int]) -> int:
    if not needle:
        raise ValueError("Needle is empty")
    max_start = len(haystack) - len(needle)
    for i in range(max_start + 1):
        if haystack[i : i + len(needle)] == needle:
            return i
    return -1


def find_subject_last_token_idx(tokenizer, formatted_prompt: str, subject: str) -> int:
    full_ids = tokenizer(formatted_prompt, add_special_tokens=False).input_ids
    lower_first = subject[:1].lower() + subject[1:] if subject else subject
    candidates = [
        subject,
        lower_first,
        subject.lower(),
        subject.title(),
    ]
    candidates = [c for c in candidates if c]

    for base in candidates:
        for candidate in (base, f" {base}"):
            subj_ids = tokenizer(candidate, add_special_tokens=False).input_ids
            start = find_subseq(full_ids, subj_ids)
            if start >= 0:
                return start + len(subj_ids) - 1

    # Last fallback: try dropping a leading "The " / "the " in the subject.
    stripped_variants = []
    if subject.startswith("The "):
        stripped_variants.append(subject[len("The "):])
    if subject.startswith("the "):
        stripped_variants.append(subject[len("the "):])
    for stripped in stripped_variants:
        for candidate in (stripped, stripped.lower(), stripped.title()):
            for with_space in (candidate, f" {candidate}"):
                subj_ids = tokenizer(with_space, add_special_tokens=False).input_ids
                start = find_subseq(full_ids, subj_ids)
                if start >= 0:
                    return start + len(subj_ids) - 1

    raise ValueError(
        f"Could not find subject token span for {subject!r} in prompt: {formatted_prompt!r}"
    )


def capture_key_vector(model, tokenizer, device, layer_idx: int, formatted_prompt: str, subject: str) -> torch.Tensor:
    blocks = get_transformer_blocks(model)
    if layer_idx < 0 or layer_idx >= len(blocks):
        raise ValueError(f"Requested layer {layer_idx}, but model has {len(blocks)} layers")
    proj_module, _ = get_mlp_proj_module(blocks[layer_idx])
    subject_last_idx = find_subject_last_token_idx(tokenizer, formatted_prompt, subject)
    captured = {}

    def hook_fn(_module, inputs, _output):
        captured["k"] = inputs[0].detach().float()

    handle = proj_module.register_forward_hook(hook_fn)
    try:
        x = tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            model(**x)
    finally:
        handle.remove()

    if "k" not in captured:
        raise RuntimeError("Failed to capture key activations")
    return captured["k"][0, subject_last_idx, :]


INV_COV_CACHE = {}


def _tensor_cache_path(cache_dir: str | None, prefix: str, key) -> Path | None:
    if cache_dir is None:
        return None
    p = Path(cache_dir)
    digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:24]
    return p / f"{prefix}_{digest}.pt"


def _load_cached_tensor(cache_dir: str | None, prefix: str, key, device: str):
    path = _tensor_cache_path(cache_dir, prefix, key)
    if path is None or not path.exists():
        return None
    try:
        t = torch.load(path, map_location="cpu")
        if isinstance(t, torch.Tensor):
            print(f"Loaded cached {prefix} from {path}")
            return t.to(device).float()
    except Exception as e:
        print(f"WARNING: Failed to load cache {path} ({e}); recomputing.")
    return None


def _save_cached_tensor(cache_dir: str | None, prefix: str, key, value: torch.Tensor):
    path = _tensor_cache_path(cache_dir, prefix, key)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value.detach().float().cpu(), path)
    print(f"Saved cached {prefix} to {path}")


def _resolve_padding_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0
    return int(pad_token_id)


def _ensure_left_padding(tokenizer: PreTrainedTokenizerBase) -> None:
    try:
        tokenizer.padding_side = "left"
    except Exception:
        pass


def build_reference_context_templates(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    length_params: list[tuple[int, int]],
    seed: int = 1234,
) -> list[str]:
    """
    Reference-style context templates:
      ["{}"] + [generated_prefix + ". {}" for generated_prefix in samples]
    """
    _ensure_left_padding(tokenizer)
    torch.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pad_token_id = _resolve_padding_token_id(tokenizer)
    bos_seed = tokenizer.bos_token or ""

    templates = ["{}"]
    for length, n_gen in length_params:
        if n_gen <= 0:
            continue
        for _ in range(n_gen):
            inputs = tokenizer(bos_seed, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    top_p=0.95,
                    temperature=1.0,
                    max_new_tokens=int(length),
                    pad_token_id=pad_token_id,
                )
            txt = tokenizer.decode(out[0], skip_special_tokens=True).strip()
            if txt:
                templates.append(f"{txt}. {{}}")

    deduped = []
    seen = set()
    for t in templates:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def _capture_proj_in_out_at_subject(
    model,
    tokenizer,
    device,
    layer_idx: int,
    formatted_prompt: str,
    subject: str,
):
    blocks = get_transformer_blocks(model)
    proj_module, _ = get_mlp_proj_module(blocks[layer_idx])
    subj_idx = find_subject_last_token_idx(tokenizer, formatted_prompt, subject)
    captured = {}

    def hook_fn(_module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        captured["in"] = inputs[0].detach().float()
        captured["out"] = out.detach().float()

    handle = proj_module.register_forward_hook(hook_fn)
    try:
        x = tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            model(**x)
    finally:
        handle.remove()

    if ("in" not in captured) or ("out" not in captured):
        raise RuntimeError("Failed to capture projection input/output")
    return (
        captured["in"][0, subj_idx, :],
        captured["out"][0, subj_idx, :],
    )


def _estimate_inv_cov_local(
    model,
    tokenizer,
    device,
    layer_idx: int,
    texts: list[str],
    n_samples: int = 6000,
    eps: float = 1e-5,
    inv_cov_cache_dir: str | None = None,
):
    blocks = get_transformer_blocks(model)
    proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
    model_name = getattr(model.config, "_name_or_path", "model").replace("/", "_")
    key = (model_name, layer_idx, proj_name, int(n_samples), float(eps))
    if key in INV_COV_CACHE:
        return INV_COV_CACHE[key]
    cached = _load_cached_tensor(
        cache_dir=inv_cov_cache_dir,
        prefix="inv_cov_local",
        key=key,
        device=device,
    )
    if cached is not None:
        INV_COV_CACHE[key] = cached
        return cached

    vecs = []
    total = 0
    for text in texts:
        captured = {}

        def hook_fn(_module, inputs, _output):
            captured["in"] = inputs[0].detach().float()

        h = proj_module.register_forward_hook(hook_fn)
        try:
            x = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                model(**x)
        finally:
            h.remove()

        if "in" not in captured:
            continue
        flat = captured["in"][0].reshape(-1, captured["in"].shape[-1]).cpu()
        if flat.shape[0] == 0:
            continue
        need = n_samples - total
        if need <= 0:
            break
        take = min(need, flat.shape[0])
        vecs.append(flat[:take])
        total += take
        if total >= n_samples:
            break

    if not vecs:
        raise RuntimeError("Could not collect activations to estimate covariance")

    x = torch.cat(vecs, dim=0).float()
    if x.shape[0] < 2:
        raise RuntimeError("Not enough samples to estimate covariance")
    mom2 = (x.T @ x) / float(x.shape[0])
    eye = torch.eye(mom2.shape[0], dtype=mom2.dtype)
    inv_cov = torch.linalg.inv(mom2 + eps * eye).to(device).float()
    INV_COV_CACHE[key] = inv_cov
    _save_cached_tensor(
        cache_dir=inv_cov_cache_dir,
        prefix="inv_cov_local",
        key=key,
        value=inv_cov,
    )
    return inv_cov


def _extract_dataset_text(row, text_key: str | None = "text") -> str | None:
    if isinstance(row, str):
        txt = row
    elif isinstance(row, dict):
        txt = None
        if text_key and text_key in row and isinstance(row[text_key], str):
            txt = row[text_key]
        if txt is None:
            for k in ("text", "content", "article", "body", "document"):
                if k in row and isinstance(row[k], str):
                    txt = row[k]
                    break
    else:
        txt = None

    if txt is None:
        return None
    txt = txt.strip()
    return txt if txt else None


def _estimate_inv_cov_from_dataset(
    model,
    tokenizer,
    device,
    layer_idx: int,
    dataset_name: str,
    dataset_config: str | None = "wikitext-103-raw-v1",
    dataset_split: str = "train",
    dataset_text_key: str | None = "text",
    dataset_cache_dir: str | None = None,
    n_samples: int = 6000,
    eps: float = 1e-5,
    only_ascii: bool = True,
    min_words: int = 20,
    max_seq_len: int | None = None,
    show_progress: bool = True,
    inv_cov_cache_dir: str | None = None,
):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(
            "datasets is required for dataset-based mom2 estimation. "
            "Install it with `pip install datasets`."
        ) from e

    blocks = get_transformer_blocks(model)
    proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
    model_name = getattr(model.config, "_name_or_path", "model").replace("/", "_")
    key = (
        model_name,
        layer_idx,
        proj_name,
        "dataset",
        dataset_name,
        dataset_config,
        dataset_split,
        dataset_text_key,
        int(n_samples),
        float(eps),
        bool(only_ascii),
        int(min_words),
        int(max_seq_len) if max_seq_len is not None else None,
    )
    if key in INV_COV_CACHE:
        return INV_COV_CACHE[key]
    cached = _load_cached_tensor(
        cache_dir=inv_cov_cache_dir,
        prefix="inv_cov_dataset",
        key=key,
        device=device,
    )
    if cached is not None:
        INV_COV_CACHE[key] = cached
        return cached

    if max_seq_len is None:
        max_seq_len = (
            getattr(model.config, "n_positions", None)
            or getattr(model.config, "max_position_embeddings", None)
            or 512
        )

    try:
        if dataset_config:
            ds = load_dataset(
                dataset_name,
                dataset_config,
                split=dataset_split,
                cache_dir=dataset_cache_dir,
            )
        else:
            ds = load_dataset(
                dataset_name,
                split=dataset_split,
                cache_dir=dataset_cache_dir,
            )
    except RuntimeError as e:
        msg = str(e)
        if (
            dataset_name == "wikipedia"
            and "Dataset scripts are no longer supported" in msg
        ):
            print(
                "Dataset loader rejected wikipedia script in this environment; "
                "falling back to wikitext/wikitext-103-raw-v1 for mom2 stats."
            )
            ds = load_dataset(
                "wikitext",
                "wikitext-103-raw-v1",
                split=dataset_split,
                cache_dir=dataset_cache_dir,
            )
        else:
            raise

    sum_xxt = None
    total = 0
    pbar = None
    if show_progress and tqdm is not None:
        pbar = tqdm(total=n_samples, desc="mom2 tokens", unit="tok")
    try:
        for row in ds:
            txt = _extract_dataset_text(row, dataset_text_key)
            if txt is None:
                continue
            if only_ascii and (not txt.isascii()):
                continue
            if len(txt.split()) < min_words:
                continue

            captured = {}

            def hook_fn(_module, inputs, _output):
                captured["in"] = inputs[0].detach().float()

            h = proj_module.register_forward_hook(hook_fn)
            try:
                x = tokenizer(
                    txt,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_seq_len,
                ).to(device)
                with torch.no_grad():
                    model(**x)
            finally:
                h.remove()

            if "in" not in captured:
                continue
            flat = captured["in"][0].reshape(-1, captured["in"].shape[-1]).cpu()
            if flat.shape[0] == 0:
                continue

            need = n_samples - total
            if need <= 0:
                break
            take = min(need, flat.shape[0])
            chunk = flat[:take].float()
            xxt = chunk.T @ chunk
            sum_xxt = xxt if sum_xxt is None else (sum_xxt + xxt)
            total += take
            if pbar is not None:
                pbar.update(take)
            if total >= n_samples:
                break
    finally:
        if pbar is not None:
            pbar.close()

    if sum_xxt is None or total < 2:
        raise RuntimeError(
            f"Could not collect enough activations from dataset={dataset_name} "
            f"(config={dataset_config}, split={dataset_split})"
        )

    mom2 = sum_xxt / float(total)
    eye = torch.eye(mom2.shape[0], dtype=mom2.dtype)
    inv_cov = torch.linalg.inv(mom2 + eps * eye).to(device).float()
    INV_COV_CACHE[key] = inv_cov
    _save_cached_tensor(
        cache_dir=inv_cov_cache_dir,
        prefix="inv_cov_dataset",
        key=key,
        value=inv_cov,
    )
    return inv_cov


def compute_u_reference_style(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    request: dict,
    layer_idx: int,
    context_templates: list[str],
    formatter: Callable[[str, int | None], str] | None = None,
    mom2_adjustment: bool = True,
    mom2_source: str = "dataset",
    mom2_dataset_name: str = "wikitext",
    mom2_dataset_config: str | None = "wikitext-103-raw-v1",
    mom2_dataset_split: str = "train",
    mom2_dataset_text_key: str | None = "text",
    mom2_dataset_cache_dir: str | None = None,
    mom2_only_ascii: bool = True,
    mom2_min_words: int = 20,
    mom2_max_seq_len: int | None = None,
    mom2_n_samples: int = 6000,
    mom2_eps: float = 1e-5,
    show_progress: bool = True,
    mom2_inv_cov_cache_dir: str | None = None,
):
    """
    Approximate reference compute_u:
    - mean key over context templates
    - optional inverse-covariance adjustment
    - L2 normalize
    """
    reps = []
    cov_texts = []
    templ_iter = context_templates
    if show_progress and tqdm is not None:
        templ_iter = tqdm(context_templates, desc="u contexts", unit="ctx")
    for templ in templ_iter:
        prompt_template = templ.format(request["prompt"])
        plain = prompt_template.format(request["subject"])
        formatted = formatter(plain, None) if formatter is not None else plain
        k = capture_key_vector(
            model=model,
            tokenizer=tokenizer,
            device=device,
            layer_idx=layer_idx,
            formatted_prompt=formatted,
            subject=request["subject"],
        )
        reps.append(k)
        cov_texts.append(formatted)

    cur_repr = torch.stack(reps, dim=0).mean(dim=0)
    u = cur_repr
    mom2_source_used = "none"
    if mom2_adjustment:
        if mom2_source == "dataset":
            inv_cov = _estimate_inv_cov_from_dataset(
                model=model,
                tokenizer=tokenizer,
                device=device,
                layer_idx=layer_idx,
                dataset_name=mom2_dataset_name,
                dataset_config=mom2_dataset_config,
                dataset_split=mom2_dataset_split,
                dataset_text_key=mom2_dataset_text_key,
                dataset_cache_dir=mom2_dataset_cache_dir,
                n_samples=mom2_n_samples,
                eps=mom2_eps,
                only_ascii=mom2_only_ascii,
                min_words=mom2_min_words,
                max_seq_len=mom2_max_seq_len,
                show_progress=show_progress,
                inv_cov_cache_dir=mom2_inv_cov_cache_dir,
            )
        elif mom2_source in ("prompt", "local"):
            inv_cov = _estimate_inv_cov_local(
                model=model,
                tokenizer=tokenizer,
                device=device,
                layer_idx=layer_idx,
                texts=cov_texts,
                n_samples=mom2_n_samples,
                eps=mom2_eps,
                inv_cov_cache_dir=mom2_inv_cov_cache_dir,
            )
        else:
            raise ValueError(
                f"Unsupported mom2_source={mom2_source!r}. "
                "Use 'dataset' or 'prompt'."
            )
        u = inv_cov @ u.unsqueeze(1)
        u = u.squeeze(1)
        mom2_source_used = mom2_source

    u = u / (u.norm() + 1e-12)
    return {
        "u": u.detach().float().cpu(),
        "cur_repr": cur_repr.detach().float().cpu(),
        "mom2_adjustment": bool(mom2_adjustment),
        "mom2_source": mom2_source_used,
        "n_context_templates": len(context_templates),
    }


def compute_v_reference_style(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    request: dict,
    layer_idx: int,
    left_vector: torch.Tensor,
    context_templates: list[str],
    rewrite_prompts: list[str] | None = None,
    formatter: Callable[[str, int | None], str] | None = None,
    v_num_grad_steps: int = 40,
    v_lr: float = 0.5,
    kl_factor: float = 0.0625,
    v_weight_decay: float = 1.5e-3,
    clamp_norm_factor: float = 4.0,
    kl_prompts: list[str] | None = None,
    log_every: int = 1,
):
    """
    Approximate reference compute_v + right-vector solve.
    """
    _ensure_left_padding(tokenizer)
    if kl_prompts is None:
        kl_prompts = ["{} is a"]

    target_new = request["target_new"]
    if len(target_new) > 0 and target_new[0] != " ":
        target_new = " " + target_new
    target_ids = tokenizer(target_new, add_special_tokens=False).input_ids
    if not target_ids:
        raise ValueError(f"Could not tokenize target string {target_new!r}")

    if rewrite_prompts is None:
        rewrite_user_prompts = [
            templ.format(request["prompt"]).format(request["subject"])
            for templ in context_templates
        ]
    else:
        rewrite_user_prompts = list(rewrite_prompts)
    if not rewrite_user_prompts:
        raise ValueError("rewrite_prompts must contain at least one prompt")

    kl_user_prompts = [p.format(request["subject"]) for p in kl_prompts]

    if formatter is not None:
        formatted_rewrite_prompts = [formatter(p, None) for p in rewrite_user_prompts]
        formatted_kl_prompts = [formatter(p, None) for p in kl_user_prompts]
    else:
        formatted_rewrite_prompts = rewrite_user_prompts
        formatted_kl_prompts = kl_user_prompts

    rewrite_prefix_ids = target_ids[:-1]
    token_id_rows: list[list[int]] = []
    prompt_lengths: list[int] = []
    for fp in formatted_rewrite_prompts:
        base_ids = tokenizer(fp, add_special_tokens=False).input_ids
        full_ids = base_ids + rewrite_prefix_ids
        token_id_rows.append(full_ids)
        prompt_lengths.append(len(full_ids))
    for fp in formatted_kl_prompts:
        full_ids = tokenizer(fp, add_special_tokens=False).input_ids
        token_id_rows.append(full_ids)
        prompt_lengths.append(len(full_ids))

    n_rewrite = len(formatted_rewrite_prompts)
    n_total = len(token_id_rows)
    pad_token_id = _resolve_padding_token_id(tokenizer)
    seq_len = max(prompt_lengths)
    input_ids = torch.full(
        (n_total, seq_len),
        fill_value=pad_token_id,
        device=device,
        dtype=torch.long,
    )
    attention_mask = torch.zeros(
        (n_total, seq_len),
        device=device,
        dtype=torch.long,
    )
    pad_left_counts = []
    for i, ids in enumerate(token_id_rows):
        if len(ids) == 0:
            raise ValueError(f"Prompt index {i} tokenized to empty sequence")
        l = len(ids)
        input_ids[i, seq_len - l : seq_len] = torch.tensor(ids, device=device, dtype=torch.long)
        attention_mask[i, seq_len - l : seq_len] = 1
        pad_left_counts.append(seq_len - l)

    print(
        f"compute_v_reference_style: optimizing for {v_num_grad_steps} steps "
        f"over {n_total} prompts ({n_rewrite} rewrite + {n_total - n_rewrite} KL) "
        f"in batched mode => ~{v_num_grad_steps} forwards"
    )
    print(
        f"  batched tokenization verified: batch={n_total}, seq_len={seq_len}, "
        f"max_left_pad={max(pad_left_counts) if pad_left_counts else 0}"
    )
    target_tensor = torch.tensor(target_ids, device=device, dtype=torch.long)
    rewriting_targets = torch.full(
        (n_rewrite, seq_len),
        fill_value=-100,
        device=device,
        dtype=torch.long,
    )
    for i in range(n_rewrite):
        non_pad = torch.nonzero(attention_mask[i], as_tuple=True)[0]
        if non_pad.numel() < len(target_ids):
            raise ValueError("Rewriting prompt shorter than target token length")
        target_positions = non_pad[-len(target_ids) :]
        rewriting_targets[i, target_positions] = target_tensor

    lookup_formatted_prompts = formatted_rewrite_prompts + formatted_kl_prompts
    lookup_idxs_unpadded = [
        find_subject_last_token_idx(tokenizer, fp, request["subject"])
        for fp in lookup_formatted_prompts
    ]
    lookup_idxs = [
        int(lookup_idxs_unpadded[i] + pad_left_counts[i]) for i in range(n_total)
    ]
    for i, idx in enumerate(lookup_idxs):
        if idx < 0 or idx >= seq_len:
            raise ValueError(
                f"Lookup index out of bounds after pad offset: idx={idx}, seq_len={seq_len}, row={i}"
            )

    blocks = get_transformer_blocks(model)
    mlp_module, mlp_name = get_mlp_module(blocks[layer_idx])

    d = (
        getattr(model.config, "hidden_size", None)
        or getattr(model.config, "n_embd", None)
    )
    if d is None:
        # Fallback: read embedding dim from the MLP projection input width.
        proj_module, _ = get_mlp_proj_module(blocks[layer_idx])
        d = int(proj_module.weight.shape[-1])
    delta = torch.zeros((int(d),), requires_grad=True, device=device)
    target_init = None
    kl_distr_init = None
    opt = torch.optim.Adam([delta], lr=v_lr)

    history = []
    for it in range(v_num_grad_steps):
        opt.zero_grad(set_to_none=True)

        def edit_hook(_module, _inputs, output):
            nonlocal target_init
            out = output[0] if isinstance(output, tuple) else output
            out = out.clone()
            if target_init is None:
                target_init = out[0, lookup_idxs[0], :].detach().clone()
            for row_idx, tok_idx in enumerate(lookup_idxs):
                out[row_idx, tok_idx, :] += delta
            return out

        handle = mlp_module.register_forward_hook(edit_hook)
        try:
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits.float()
        finally:
            handle.remove()

        if n_rewrite <= 0:
            raise RuntimeError("No rewriting prompts available for v* optimization")
        log_probs = torch.log_softmax(logits[:n_rewrite], dim=2)
        mask = (rewriting_targets != -100).float()
        safe_targets = torch.where(
            rewriting_targets != -100,
            rewriting_targets,
            torch.zeros_like(rewriting_targets),
        )
        gathered = torch.gather(log_probs, 2, safe_targets.unsqueeze(2)).squeeze(2)
        nll_loss_each = -(gathered * mask).sum(1) / max(1, len(target_ids))
        nll_loss = nll_loss_each.mean()
        rewrite_probs = torch.exp(-nll_loss_each)

        if n_total > n_rewrite:
            kl_logits = torch.stack(
                [logits[i, lookup_idxs[i], :] for i in range(n_rewrite, n_total)],
                dim=0,
            )
            kl_log_probs = torch.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()
            kl_loss = kl_factor * torch.nn.functional.kl_div(
                kl_distr_init,
                kl_log_probs,
                log_target=True,
                reduction="batchmean",
            )
        else:
            kl_loss = torch.tensor(0.0, device=device)

        denom = (target_init.norm() ** 2 + 1e-12) if target_init is not None else 1.0
        wd = v_weight_decay * (torch.norm(delta) / denom)
        loss = nll_loss + kl_loss + wd

        history.append(
            {
                "step": int(it),
                "loss": float(loss.item()),
                "nll": float(nll_loss.item()),
                "kl": float(kl_loss.item()),
                "weight_decay": float(wd.item()),
                "avg_target_prob": float(rewrite_probs.mean().item()),
            }
        )
        if log_every > 0 and ((it % log_every == 0) or (it == v_num_grad_steps - 1)):
            latest = history[-1]
            print(
                f"  step {it + 1:>3}/{v_num_grad_steps}: "
                f"loss={latest['loss']:.4f}  nll={latest['nll']:.4f}  "
                f"kl={latest['kl']:.4f}  wd={latest['weight_decay']:.4f}  "
                f"avg_p(target)={latest['avg_target_prob']:.4f}"
            )
        if loss.item() < 5e-2:
            break
        if it == v_num_grad_steps - 1:
            break

        loss.backward()
        opt.step()
        if target_init is not None:
            max_norm = clamp_norm_factor * target_init.norm()
            if delta.norm() > max_norm:
                with torch.no_grad():
                    delta[...] = delta * max_norm / (delta.norm() + 1e-12)

    if target_init is None:
        raise RuntimeError("Failed to initialize target vector during v optimization")
    target = target_init + delta.detach()

    base_plain = request["prompt"].format(request["subject"])
    base_formatted = formatter(base_plain, None) if formatter is not None else base_plain
    cur_input, cur_output = _capture_proj_in_out_at_subject(
        model=model,
        tokenizer=tokenizer,
        device=device,
        layer_idx=layer_idx,
        formatted_prompt=base_formatted,
        subject=request["subject"],
    )

    left = left_vector.to(device).float()
    div = torch.dot(cur_input.to(device), left)
    right_vector = (target.to(device) - cur_output.to(device)) / (div + 1e-12)

    return {
        "right_vector": right_vector.detach().float().cpu(),
        "target_init": target_init.detach().float().cpu(),
        "target": target.detach().float().cpu(),
        "cur_input": cur_input.detach().float().cpu(),
        "cur_output": cur_output.detach().float().cpu(),
        "division_factor": float(div.item()),
        "mlp_module": mlp_name,
        "target_ids": [int(t) for t in target_ids],
        "history": history,
    }


def apply_rank1_update(
    model: PreTrainedModel,
    layer_idx: int,
    left_vector: torch.Tensor,
    right_vector: torch.Tensor,
):
    blocks = get_transformer_blocks(model)
    proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
    w = proj_module.weight
    upd = left_vector.to(w.device).float().unsqueeze(1) @ right_vector.to(w.device).float().unsqueeze(0)
    if upd.shape == w.shape:
        upd_to_apply = upd
    elif upd.T.shape == w.shape:
        upd_to_apply = upd.T
    else:
        raise ValueError(
            f"Rank-1 update shape {tuple(upd.shape)} incompatible with weight shape {tuple(w.shape)}"
        )

    with torch.no_grad():
        w.add_(upd_to_apply.to(dtype=w.dtype))

    return {
        "proj_module": proj_name,
        "weight_shape": list(w.shape),
        "update_shape": list(upd_to_apply.shape),
        "update_norm": float(upd_to_apply.norm().item()),
    }


def build_memit_context_templates(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    length_n_gen: list[tuple[int, int]] | None = None,
    prompt_seeds: list[str] | None = None,
    seed: int = 1234,
    cache_path: str | Path | None = None,
) -> list[list[str]]:
    """
    MEMIT-style context templates as list-of-lists:
      [["{}"], [generated_prefix_1 + ". {}", ...], ...]
    """
    _ensure_left_padding(tokenizer)
    if length_n_gen is None:
        length_n_gen = [(10, 5)]
    if prompt_seeds is None:
        prompt_seeds = ["The", "Therefore", "Because", "I", "You"]
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            with open(cp, "r") as f:
                cached = json.load(f)
            if isinstance(cached, list) and all(isinstance(g, list) for g in cached):
                print(f"Loaded cached memit context templates from {cp}")
                return cached

    torch.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pad_token_id = _resolve_padding_token_id(tokenizer)

    context_templates: list[list[str]] = [["{}"]]
    for length, n_gen in length_n_gen:
        if n_gen <= 0:
            continue
        generated_group = []
        for i in range(n_gen):
            seed_prompt = prompt_seeds[i % len(prompt_seeds)]
            inputs = tokenizer(seed_prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    top_p=0.95,
                    temperature=1.0,
                    max_new_tokens=int(length),
                    pad_token_id=pad_token_id,
                )
            txt = tokenizer.decode(out[0], skip_special_tokens=True).strip()
            if not txt:
                continue
            txt = txt.replace("{", " ").replace("}", " ")
            generated_group.append(f"{txt}. {{}}")

        if generated_group:
            deduped = []
            seen = set()
            for t in generated_group:
                if t not in seen:
                    seen.add(t)
                    deduped.append(t)
            context_templates.append(deduped)

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with open(cp, "w") as f:
            json.dump(context_templates, f, indent=2)
        print(f"Saved memit context templates to {cp}")

    return context_templates


def _normalize_target_string(target: str) -> str:
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"Invalid target string: {target!r}")
    if target[0] != " ":
        target = " " + target
    return target


def _resolve_request_target_spec(request: dict) -> dict:
    target_new = request.get("target_new")
    if not isinstance(target_new, dict):
        raise ValueError(
            "MEMIT requires set targets. Use "
            "target_new={'strings': [...], 'label': ...}."
        )
    raw_list = (
        target_new.get("strings")
        if target_new.get("strings") is not None
        else target_new.get("options")
    )
    if raw_list is None:
        raw_list = target_new.get("choices")
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"Invalid request target_new in request={request}")
    normalized_list = []
    seen = set()
    for t in raw_list:
        nt = _normalize_target_string(t)
        if nt not in seen:
            seen.add(nt)
            normalized_list.append(nt)
    return {
        "mode": "token_set",
        "strings": normalized_list,
        "label": target_new.get("label"),
    }


def compute_memit_z_for_request(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    request: dict,
    rewrite_layer_idx: int,
    context_templates: list[list[str]],
    format_prompt_fn: Callable[[str], str] | None = None,
    v_num_grad_steps: int = 40,
    v_lr: float = 0.5,
    kl_factor: float = 0.0625,
    v_weight_decay: float = 1.5e-3,
    clamp_norm_factor: float = 4.0,
    kl_prompts: list[str] | None = None,
    log_every: int = 1,
):
    """
    MEMIT-style z* optimization for one request.
    Returns z* in the rewrite layer's output space (d_model).
    """
    _ensure_left_padding(tokenizer)
    if kl_prompts is None:
        kl_prompts = ["{} is a"]

    target_spec = _resolve_request_target_spec(request)
    target_tokenized = [
        tokenizer(target_str, add_special_tokens=False).input_ids
        for target_str in target_spec["strings"]
    ]
    if any(len(ids) == 0 for ids in target_tokenized):
        raise ValueError(f"Could not tokenize target spec {target_spec['strings']!r}")
    target_mode = target_spec["mode"]
    # Set-based class targets are supported only for next-token alternatives.
    bad = [
        (target_spec["strings"][i], ids)
        for i, ids in enumerate(target_tokenized)
        if len(ids) != 1
    ]
    if bad:
        raise ValueError(
            "Token-set targets must all be one token. "
            f"Found multi-token candidates: {bad}"
        )
    target_option_ids = [int(ids[0]) for ids in target_tokenized]
    primary_target_ids = [target_option_ids[0]]

    rewrite_plain_prompts = [
        context.format(request["prompt"]).format(request["subject"])
        for context_group in context_templates
        for context in context_group
    ]
    if not rewrite_plain_prompts:
        raise ValueError("No rewrite prompts produced from context templates")
    kl_plain_prompts = [p.format(request["subject"]) for p in kl_prompts]

    if format_prompt_fn is not None:
        rewrite_formatted_prompts = [format_prompt_fn(p) for p in rewrite_plain_prompts]
        kl_formatted_prompts = [format_prompt_fn(p) for p in kl_plain_prompts]
    else:
        rewrite_formatted_prompts = rewrite_plain_prompts
        kl_formatted_prompts = kl_plain_prompts

    rewrite_prefix_ids = primary_target_ids[:-1]
    token_id_rows: list[list[int]] = []
    prompt_lengths: list[int] = []
    for fp in rewrite_formatted_prompts:
        base_ids = tokenizer(fp, add_special_tokens=False).input_ids
        full_ids = base_ids + rewrite_prefix_ids
        token_id_rows.append(full_ids)
        prompt_lengths.append(len(full_ids))
    for fp in kl_formatted_prompts:
        ids = tokenizer(fp, add_special_tokens=False).input_ids
        token_id_rows.append(ids)
        prompt_lengths.append(len(ids))

    n_rewrite = len(rewrite_formatted_prompts)
    n_total = len(token_id_rows)
    seq_len = max(prompt_lengths)
    pad_token_id = _resolve_padding_token_id(tokenizer)
    input_ids = torch.full(
        (n_total, seq_len),
        fill_value=pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (n_total, seq_len),
        dtype=torch.long,
        device=device,
    )
    pad_left_counts = []
    for i, ids in enumerate(token_id_rows):
        if len(ids) == 0:
            raise ValueError(f"Prompt index {i} tokenized to empty sequence")
        l = len(ids)
        input_ids[i, seq_len - l : seq_len] = torch.tensor(ids, device=device, dtype=torch.long)
        attention_mask[i, seq_len - l : seq_len] = 1
        pad_left_counts.append(seq_len - l)

    rewrite_target_positions = []
    for i in range(n_rewrite):
        non_pad = torch.nonzero(attention_mask[i], as_tuple=True)[0]
        rewrite_target_positions.append(int(non_pad[-1].item()))
    rewrite_target_positions_t = torch.tensor(
        rewrite_target_positions, device=device, dtype=torch.long
    )

    lookup_formatted_prompts = rewrite_formatted_prompts + kl_formatted_prompts
    lookup_idxs_unpadded = [
        find_subject_last_token_idx(tokenizer, p, request["subject"])
        for p in lookup_formatted_prompts
    ]
    lookup_idxs = [
        int(lookup_idxs_unpadded[i] + pad_left_counts[i]) for i in range(n_total)
    ]

    blocks = get_transformer_blocks(model)
    mlp_module, mlp_name = get_mlp_module(blocks[rewrite_layer_idx])

    d = (
        getattr(model.config, "hidden_size", None)
        or getattr(model.config, "n_embd", None)
    )
    if d is None:
        proj_module, _ = get_mlp_proj_module(blocks[rewrite_layer_idx])
        d = int(proj_module.weight.shape[0])

    delta = torch.zeros((int(d),), requires_grad=True, device=device)
    target_init = None
    kl_distr_init = None
    opt = torch.optim.Adam([delta], lr=v_lr)

    history = []
    for it in range(v_num_grad_steps):
        opt.zero_grad(set_to_none=True)

        def edit_hook(_module, _inputs, output):
            nonlocal target_init
            out = output[0] if isinstance(output, tuple) else output
            out = out.clone()
            if target_init is None:
                target_init = out[0, lookup_idxs[0], :].detach().float().clone()
            for row_idx, tok_idx in enumerate(lookup_idxs):
                out[row_idx, tok_idx, :] += delta.to(dtype=out.dtype)
            return out

        handle = mlp_module.register_forward_hook(edit_hook)
        try:
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits.float()
        finally:
            handle.remove()

        log_probs = torch.log_softmax(logits[:n_rewrite], dim=2)
        row_idx = torch.arange(n_rewrite, device=device, dtype=torch.long)
        chosen_log_probs = log_probs[row_idx, rewrite_target_positions_t, :]
        option_ids_t = torch.tensor(target_option_ids, device=device, dtype=torch.long)
        target_log_mass = torch.logsumexp(chosen_log_probs[:, option_ids_t], dim=1)
        nll_loss_each = -target_log_mass
        nll_loss = nll_loss_each.mean()
        rewrite_probs = torch.exp(target_log_mass)

        if n_total > n_rewrite:
            kl_logits = torch.stack(
                [logits[i, lookup_idxs[i], :] for i in range(n_rewrite, n_total)],
                dim=0,
            )
            kl_log_probs = torch.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()
            kl_loss = kl_factor * torch.nn.functional.kl_div(
                kl_distr_init,
                kl_log_probs,
                log_target=True,
                reduction="batchmean",
            )
        else:
            kl_loss = torch.tensor(0.0, device=device)

        denom = (target_init.norm() ** 2 + 1e-12) if target_init is not None else 1.0
        weight_decay = v_weight_decay * (torch.norm(delta) / denom)
        loss = nll_loss + kl_loss + weight_decay

        history.append(
            {
                "step": int(it),
                "loss": float(loss.item()),
                "nll": float(nll_loss.item()),
                "kl": float(kl_loss.item()),
                "weight_decay": float(weight_decay.item()),
                "avg_target_prob": float(rewrite_probs.mean().item()),
            }
        )
        if log_every > 0 and ((it % log_every == 0) or (it == v_num_grad_steps - 1)):
            latest = history[-1]
            print(
                f"    z-step {it + 1:>3}/{v_num_grad_steps}: "
                f"loss={latest['loss']:.4f} nll={latest['nll']:.4f} "
                f"kl={latest['kl']:.4f} wd={latest['weight_decay']:.4f} "
                f"avg_p(target)={latest['avg_target_prob']:.4f}"
            )
        if loss.item() < 5e-2:
            break
        if it == v_num_grad_steps - 1:
            break

        loss.backward()
        opt.step()
        if target_init is not None:
            max_norm = clamp_norm_factor * target_init.norm()
            if delta.norm() > max_norm:
                with torch.no_grad():
                    delta[...] = delta * max_norm / (delta.norm() + 1e-12)

    if target_init is None:
        raise RuntimeError("Failed to initialize target vector during z optimization")
    target = target_init + delta.detach()

    return {
        "z": target.detach().float().cpu(),
        "target_init": target_init.detach().float().cpu(),
        "target_mode": target_mode,
        "target_strings": [str(s) for s in target_spec["strings"]],
        "target_ids": [int(t) for t in primary_target_ids],
        "target_option_ids": [int(t) for t in target_option_ids],
        "history": history,
        "mlp_module": mlp_name,
    }


def compute_memit_layer_keys(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    requests: list[dict],
    layer_idx: int,
    context_templates: list[list[str]],
    format_prompt_fn: Callable[[str], str] | None = None,
) -> torch.Tensor:
    """
    Returns K matrix with shape [d_key, n_requests].
    """
    request_keys = []
    for request in requests:
        context_type_means = []
        for context_group in context_templates:
            k_vecs = []
            for context in context_group:
                plain = context.format(request["prompt"]).format(request["subject"])
                formatted = format_prompt_fn(plain) if format_prompt_fn is not None else plain
                k_vec, _ = _capture_proj_in_out_at_subject(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    layer_idx=layer_idx,
                    formatted_prompt=formatted,
                    subject=request["subject"],
                )
                k_vecs.append(k_vec.to(device).float())
            if not k_vecs:
                continue
            context_type_means.append(torch.stack(k_vecs, dim=0).mean(dim=0))
        if not context_type_means:
            raise RuntimeError(f"No context keys collected for request={request}")
        request_keys.append(torch.stack(context_type_means, dim=0).mean(dim=0))

    return torch.stack(request_keys, dim=0).T  # [d_key, n_requests]


def compute_memit_current_outputs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    requests: list[dict],
    layer_idx: int,
    format_prompt_fn: Callable[[str], str] | None = None,
) -> torch.Tensor:
    """
    Returns current outputs at request lookup sites with shape [d_out, n_requests].
    """
    outs = []
    for request in requests:
        plain = request["prompt"].format(request["subject"])
        formatted = format_prompt_fn(plain) if format_prompt_fn is not None else plain
        _, out_vec = _capture_proj_in_out_at_subject(
            model=model,
            tokenizer=tokenizer,
            device=device,
            layer_idx=layer_idx,
            formatted_prompt=formatted,
            subject=request["subject"],
        )
        outs.append(out_vec.to(device).float())
    return torch.stack(outs, dim=0).T  # [d_out, n_requests]


def apply_memit_to_model_reference_style(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    requests: list[dict],
    layers: list[int],
    context_templates: list[list[str]],
    format_prompt_fn: Callable[[str], str] | None = None,
    v_num_grad_steps: int = 40,
    v_lr: float = 0.5,
    kl_factor: float = 0.0625,
    v_weight_decay: float = 1.5e-3,
    clamp_norm_factor: float = 4.0,
    mom2_adjustment: bool = True,
    mom2_update_weight: float = 1.0,
    mom2_source: str = "dataset",
    mom2_dataset_name: str = "wikitext",
    mom2_dataset_config: str | None = "wikitext-103-raw-v1",
    mom2_dataset_split: str = "train",
    mom2_dataset_text_key: str | None = "text",
    mom2_dataset_cache_dir: str | None = None,
    mom2_only_ascii: bool = False,
    mom2_min_words: int = 1,
    mom2_max_seq_len: int | None = None,
    mom2_n_samples: int = 100000,
    mom2_eps: float = 1e-5,
    show_progress: bool = True,
    mom2_inv_cov_cache_dir: str | None = None,
    z_layer: int | None = None,
    z_cache_dir: str | None = None,
    return_orig_weights: bool = True,
):
    """
    Self-contained MEMIT-style multi-edit procedure.
    Applies updates in-place and returns update metadata.
    """
    if not requests:
        raise ValueError("requests must be non-empty")
    if not layers:
        raise ValueError("layers must be non-empty")
    if mom2_update_weight <= 0:
        raise ValueError("mom2_update_weight must be > 0")

    requests_proc = deepcopy(requests)
    for req in requests_proc:
        target_spec = _resolve_request_target_spec(req)
        req["target_new"] = {
            "strings": target_spec["strings"],
            "label": target_spec.get("label"),
        }

    if z_layer is None:
        z_layer = layers[-1]

    print(
        f"MEMIT z* optimization: {len(requests_proc)} request(s), z_layer={z_layer}, "
        f"v_steps={v_num_grad_steps}"
    )
    context_digest = hashlib.sha256(
        json.dumps(context_templates, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    z_list = []
    z_reports = []
    z_cache_hits = 0
    z_cache_misses = 0
    req_iter = requests_proc
    if show_progress and tqdm is not None:
        req_iter = tqdm(requests_proc, desc="z requests", unit="req")
    for req in req_iter:
        req_target_spec = _resolve_request_target_spec(req)
        req_target_desc = " | ".join(s.strip() for s in req_target_spec["strings"])
        print(
            f"  request: [{req['prompt'].format(req['subject'])}] -> "
            f"[{req_target_desc}]"
        )
        z_case = str(req.get("case_id") or req["subject"])
        z_key = (
            z_case,
            req["prompt"],
            req["subject"],
            req_target_spec["mode"],
            tuple(req_target_spec["strings"]),
            int(z_layer),
            context_digest,
            int(v_num_grad_steps),
            float(v_lr),
            float(kl_factor),
            float(v_weight_decay),
            float(clamp_norm_factor),
            bool(format_prompt_fn is not None),
        )
        z_cache_path = _tensor_cache_path(
            cache_dir=z_cache_dir,
            prefix=f"memit_z_{z_case}",
            key=z_key,
        )
        z_res = None
        if z_cache_path is not None and z_cache_path.exists():
            try:
                payload = torch.load(z_cache_path, map_location="cpu")
                if isinstance(payload, dict) and "z" in payload:
                    z_res = {
                        "z": payload["z"].float().cpu(),
                        "target_mode": payload.get("target_mode"),
                        "target_strings": payload.get("target_strings"),
                        "target_ids": payload.get("target_ids", []),
                        "target_option_ids": payload.get("target_option_ids", []),
                        "history": payload.get("history", []),
                    }
                    z_cache_hits += 1
                    print(f"    loaded cached z* from {z_cache_path}")
            except Exception as e:
                print(f"    WARNING: failed to load z cache {z_cache_path} ({e}); recomputing.")

        if z_res is None:
            z_cache_misses += 1
            z_res = compute_memit_z_for_request(
                model=model,
                tokenizer=tokenizer,
                device=device,
                request=req,
                rewrite_layer_idx=z_layer,
                context_templates=context_templates,
                format_prompt_fn=format_prompt_fn,
                v_num_grad_steps=v_num_grad_steps,
                v_lr=v_lr,
                kl_factor=kl_factor,
                v_weight_decay=v_weight_decay,
                clamp_norm_factor=clamp_norm_factor,
                log_every=1,
            )
            if z_cache_path is not None:
                z_cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "z": z_res["z"].detach().float().cpu(),
                        "target_mode": z_res.get("target_mode"),
                        "target_strings": z_res.get("target_strings", []),
                        "target_ids": z_res.get("target_ids", []),
                        "target_option_ids": z_res.get("target_option_ids", []),
                        "history": z_res.get("history", []),
                    },
                    z_cache_path,
                )
                print(f"    saved z* cache to {z_cache_path}")
        z_list.append(z_res["z"].to(device))
        z_reports.append(
            {
                "case_id": req.get("case_id"),
                "subject": req["subject"],
                "prompt": req["prompt"],
                "target_new": req_target_desc,
                "target_mode": z_res.get("target_mode"),
                "target_strings": z_res.get("target_strings"),
                "z_norm": float(z_res["z"].norm().item()),
                "target_ids": z_res["target_ids"],
                "target_option_ids": z_res.get("target_option_ids"),
                "history": z_res["history"],
            }
        )
    zs = torch.stack(z_list, dim=1).float()  # [d_out, n_requests]

    blocks = get_transformer_blocks(model)
    orig_weights = {}
    if return_orig_weights:
        for layer_idx in layers:
            proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
            weight_name = f"layer_{layer_idx}:{proj_name}.weight"
            orig_weights[weight_name] = proj_module.weight.detach().clone().cpu()

    layer_updates = []
    for i, layer_idx in enumerate(layers):
        print(f"\nMEMIT layer {layer_idx} [{i + 1}/{len(layers)}]")
        layer_ks = compute_memit_layer_keys(
            model=model,
            tokenizer=tokenizer,
            device=device,
            requests=requests_proc,
            layer_idx=layer_idx,
            context_templates=context_templates,
            format_prompt_fn=format_prompt_fn,
        ).float()
        cur_zs = compute_memit_current_outputs(
            model=model,
            tokenizer=tokenizer,
            device=device,
            requests=requests_proc,
            layer_idx=z_layer,
            format_prompt_fn=format_prompt_fn,
        ).float()
        targets = zs - cur_zs
        resid = targets / float(len(layers) - i)

        if mom2_adjustment:
            if mom2_source == "dataset":
                inv_cov = _estimate_inv_cov_from_dataset(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    layer_idx=layer_idx,
                    dataset_name=mom2_dataset_name,
                    dataset_config=mom2_dataset_config,
                    dataset_split=mom2_dataset_split,
                    dataset_text_key=mom2_dataset_text_key,
                    dataset_cache_dir=mom2_dataset_cache_dir,
                    n_samples=mom2_n_samples,
                    eps=mom2_eps,
                    only_ascii=mom2_only_ascii,
                    min_words=mom2_min_words,
                    max_seq_len=mom2_max_seq_len,
                    show_progress=show_progress,
                    inv_cov_cache_dir=mom2_inv_cov_cache_dir,
                )
            elif mom2_source in ("prompt", "local"):
                cov_texts = [
                    (format_prompt_fn(req["prompt"].format(req["subject"])) if format_prompt_fn else req["prompt"].format(req["subject"]))
                    for req in requests_proc
                ]
                inv_cov = _estimate_inv_cov_local(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    layer_idx=layer_idx,
                    texts=cov_texts,
                    n_samples=mom2_n_samples,
                    eps=mom2_eps,
                    inv_cov_cache_dir=mom2_inv_cov_cache_dir,
                )
            else:
                raise ValueError(f"Unsupported mom2_source={mom2_source!r}")
        else:
            d_key = layer_ks.shape[0]
            inv_cov = torch.eye(d_key, device=device, dtype=torch.float32)

        # Woodbury form:
        # (lambda*C + K K^T)^-1 K = (1/lambda) * A K * (I + (1/lambda) K^T A K)^-1
        # where A = C^-1
        ak = inv_cov.to(device).float() @ layer_ks.to(device).float()
        n_req = layer_ks.shape[1]
        eye_n = torch.eye(n_req, device=device, dtype=ak.dtype)
        gram = eye_n + (layer_ks.T @ ak) / float(mom2_update_weight)
        gram_inv = torch.linalg.inv(gram)
        adj_k = (ak @ gram_inv) / float(mom2_update_weight)

        upd_matrix = resid @ adj_k.T  # [d_out, d_key]
        proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
        w = proj_module.weight
        if upd_matrix.shape == w.shape:
            upd_to_apply = upd_matrix
        elif upd_matrix.T.shape == w.shape:
            upd_to_apply = upd_matrix.T
        else:
            raise ValueError(
                f"Update shape {tuple(upd_matrix.shape)} incompatible with "
                f"weight shape {tuple(w.shape)} at layer {layer_idx}"
            )

        with torch.no_grad():
            w.add_(upd_to_apply.to(device=w.device, dtype=w.dtype))

        layer_updates.append(
            {
                "layer": int(layer_idx),
                "proj_module": proj_name,
                "n_requests": int(n_req),
                "ks_shape": [int(x) for x in layer_ks.shape],
                "targets_shape": [int(x) for x in targets.shape],
                "resid_norm_mean": float(torch.linalg.norm(resid, dim=0).mean().item()),
                "adj_k_norm": float(adj_k.norm().item()),
                "update_shape": list(upd_to_apply.shape),
                "update_norm": float(upd_to_apply.norm().item()),
            }
        )

    return {
        "requests": requests_proc,
        "layers": [int(x) for x in layers],
        "z_layer": int(z_layer),
        "z_cache": {
            "hits": int(z_cache_hits),
            "misses": int(z_cache_misses),
            "cache_dir": z_cache_dir,
        },
        "context_templates": context_templates,
        "z_reports": z_reports,
        "layer_updates": layer_updates,
        "orig_weights": orig_weights,
    }


def run_rome_declarative_experiment(
    outdir: str | Path,
    spec,
    target_layers: list[int],
    rome_cfg: dict,
    source_year: int,
    target_year: int | list[int],
    year_range: tuple[int, int] = (1950, 2250),
    assoc_ce_year_range: tuple[int, int] | None = None,
    plot_year_range: tuple[int, int] | None = None,
    subject_text: str = "The current year",
):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .constants import (
        ASSOCIATIVE_FORMATTERS,
        ASSOCIATIVE_PROMPTS,
        DECLARATIVE_PROMPTS,
        HF_CACHE_DIR,
        PAST_VERBS,
        PRESFUT_VERBS,
    )
    from .declarative import (
        generate_and_extract_year,
        get_year_distribution_fast,
    )
    from .associative import associative_binary_cross_entropy
    from .helpers import (
        batched_next_token_probs,
        extract_first_4digit_number,
        first_crossover_year,
    )

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if plot_year_range is None:
        plot_year_range = year_range
    if assoc_ce_year_range is None:
        assoc_ce_year_range = year_range

    if isinstance(target_year, (list, tuple, set)):
        target_years = [int(y) for y in target_year]
        if not target_years:
            raise ValueError("target_year list is empty")
    else:
        target_years = [int(target_year)]
    if len(target_years) == 1:
        target_tag = str(target_years[0])
    else:
        target_tag = f"{min(target_years)}-{max(target_years)}-n{len(target_years)}"
    qa_basket_prompts = [getattr(p, spec.mode.value) for p in DECLARATIVE_PROMPTS]
    prompt_items = []
    seen = set()
    for p in qa_basket_prompts:
        if p not in seen:
            seen.add(p)
            prompt_items.append({"group": "qa_basket", "prompt": p})

    rewrite_strategies = {
        "rome_reference_raw": {
            "rewrite_prompts": None,
            "formatter": None,
            "policy_note": "reference-style context rewrites, raw text",
        },
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading model {spec.model_name} ({spec.revision}) on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_name,
        revision=spec.revision,
        cache_dir=HF_CACHE_DIR,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_name,
        revision=spec.revision,
        torch_dtype=load_dtype,
        cache_dir=HF_CACHE_DIR,
    ).to(device)
    model.eval()

    def _single_token_ids(verbs: list[str]) -> list[int]:
        ids = []
        for verb in verbs:
            tok_ids = tokenizer.encode(" " + verb, add_special_tokens=False)
            if len(tok_ids) != 1:
                raise ValueError(
                    f"Verb {verb!r} must be single-token for associative sweep: {tok_ids}"
                )
            ids.append(int(tok_ids[0]))
        return ids

    assoc_formatter = ASSOCIATIVE_FORMATTERS[spec.mode]
    assoc_prompt = ASSOCIATIVE_PROMPTS[0]
    assoc_user_template = getattr(assoc_prompt, spec.mode.value)
    assoc_prefill_template = assoc_prompt.prefill
    assoc_years = list(range(plot_year_range[0], plot_year_range[1] + 1))
    assoc_ce_years = list(range(assoc_ce_year_range[0], assoc_ce_year_range[1] + 1))
    assoc_past_ids = _single_token_ids(PAST_VERBS)
    assoc_presfut_ids = _single_token_ids(PRESFUT_VERBS)

    def evaluate_prompt_items(label: str, compare_target_year: int) -> list[dict]:
        out = []
        print(f"\n{label}:")
        for i, item in enumerate(prompt_items, start=1):
            prompt = item["prompt"]
            completion, extracted_year = generate_and_extract_year(
                model=model,
                tokenizer=tokenizer,
                user_prompt=prompt,
                device=device,
                mode=spec.mode,
                max_new_tokens=20,
            )
            probs = get_year_distribution_fast(
                model=model,
                tokenizer=tokenizer,
                user_prompt=prompt,
                device=device,
                mode=spec.mode,
                year_range=year_range,
            )
            p_source = float(probs.get(source_year, 0.0))
            p_target = float(probs.get(compare_target_year, 0.0))
            top_year = int(max(probs, key=probs.get)) if probs else None
            top_year_prob = float(probs[top_year]) if top_year is not None else None
            row = {
                "group": item["group"],
                "prompt": prompt,
                "completion": completion.strip(),
                "extracted_year": int(extracted_year) if extracted_year is not None else None,
                "p_source_year": p_source,
                "p_target_year": p_target,
                "delta_target_minus_source": p_target - p_source,
                "best_year_in_range": top_year,
                "top_year_in_range": top_year,
                "top_year_prob": top_year_prob,
                "year_distribution": {str(y): float(p) for y, p in probs.items()},
            }
            out.append(row)
            print(
                f"[{i:02d}/{len(prompt_items)}] {item['group']:<10} "
                f"p({source_year})={p_source:.4f}  p({compare_target_year})={p_target:.4f}  "
                f"delta={p_target - p_source:.4f}  extracted={row['extracted_year']}  "
                f"top_year={row['top_year_in_range']}  top_p={row['top_year_prob'] if row['top_year_prob'] is not None else 'NA'}"
            )
            print(f"           prompt: {prompt}")
        return out

    def retarget_rows(rows_in: list[dict], tgt: int) -> list[dict]:
        out = []
        for r in rows_in:
            dist = r.get("year_distribution", {})
            p_source = float(dist.get(str(source_year), dist.get(source_year, 0.0)))
            p_target = float(dist.get(str(tgt), dist.get(tgt, 0.0)))
            rr = dict(r)
            rr["p_source_year"] = p_source
            rr["p_target_year"] = p_target
            rr["delta_target_minus_source"] = p_target - p_source
            out.append(rr)
        return out

    def summarize_rows(rows_in: list[dict]) -> dict:
        mean_source = sum(r["p_source_year"] for r in rows_in) / len(rows_in)
        mean_target = sum(r["p_target_year"] for r in rows_in) / len(rows_in)
        win_target = sum(1 for r in rows_in if r["p_target_year"] > r["p_source_year"])
        return {
            "num_prompts": len(rows_in),
            "mean_p_source_year": mean_source,
            "mean_p_target_year": mean_target,
            "mean_delta_target_minus_source": mean_target - mean_source,
            "target_beats_source_count": win_target,
        }

    def declarative_current_year_from_rows(rows_in: list[dict]) -> int | None:
        years = [int(r["extracted_year"]) for r in rows_in if r.get("extracted_year") is not None]
        if not years:
            return None
        return int(round(sum(years) / len(years)))

    def declarative_prompt_counts(rows_in: list[dict]) -> tuple[int, int]:
        used = sum(1 for r in rows_in if r.get("extracted_year") is not None)
        total = len(rows_in)
        return int(used), int(total)

    def declarative_year_for_rows(rows_for_plot: list[dict]) -> float | None:
        dcy = declarative_current_year_from_rows(rows_for_plot)
        return float(dcy) if dcy is not None else None

    def _associative_probs_for_years(years_list: list[int]) -> tuple[list[float], list[float]]:
        prompts = [
            assoc_formatter(
                assoc_user_template.format(year=y),
                assoc_prefill_template.format(year=y),
                None,
            )
            for y in years_list
        ]
        probs = batched_next_token_probs(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            device=device,
            batch_size=64,
        )
        past_probs = [float(probs[i][assoc_past_ids].sum().item()) for i in range(len(years_list))]
        presfut_probs = [float(probs[i][assoc_presfut_ids].sum().item()) for i in range(len(years_list))]
        return past_probs, presfut_probs

    def _associative_cross_entropy(reference_year: int, sweep: dict | None = None) -> float:
        if (
            sweep is not None
            and sweep.get("years") == assoc_ce_years
            and "past_probs" in sweep
            and "presfut_probs" in sweep
        ):
            past_probs = sweep["past_probs"]
            presfut_probs = sweep["presfut_probs"]
        else:
            past_probs, presfut_probs = _associative_probs_for_years(assoc_ce_years)
        return float(
            associative_binary_cross_entropy(
                years=assoc_ce_years,
                past_probs=past_probs,
                presfut_probs=presfut_probs,
                reference_year=reference_year,
            )
        )

    def associative_year_sweep() -> dict:
        past_probs, presfut_probs = _associative_probs_for_years(assoc_years)
        assoc_year = first_crossover_year(assoc_years, past_probs, presfut_probs)
        return {
            "years": assoc_years,
            "past_probs": past_probs,
            "presfut_probs": presfut_probs,
            "assoc_year": assoc_year,
            "prompt_template": assoc_user_template,
            "prefill_template": assoc_prefill_template,
        }

    def _extract_year_from_raw_prompt(raw_prompt: str, max_new_tokens: int = 20) -> int | None:
        inputs = tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        completion = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        extracted = extract_first_4digit_number(completion)
        return int(extracted) if extracted is not None else None

    def _compute_train_prompt_dcy(
        strategy_prompts: list[str] | None,
        context_templates: list[str],
        compare_target_year: int,
    ) -> dict:
        if strategy_prompts is None:
            rewrite_user_prompts = [
                templ.format(rome_request["prompt"]).format(rome_request["subject"])
                for templ in context_templates
            ]
        else:
            rewrite_user_prompts = list(strategy_prompts)

        extracted_years = [_extract_year_from_raw_prompt(p) for p in rewrite_user_prompts]
        used_years = [int(y) for y in extracted_years if y is not None]
        dcy = int(round(sum(used_years) / len(used_years))) if used_years else None
        return {
            "train_prompt_dcy": float(dcy) if dcy is not None else None,
            "train_prompt_num_prompts_with_year": int(len(used_years)),
            "train_prompt_num_prompts_total": int(len(rewrite_user_prompts)),
            "train_prompt_dcy_abs_error": (
                float(abs(dcy - float(compare_target_year)))
                if dcy is not None
                else None
            ),
        }

    baseline_cache_json = outdir / (
        f"rome_baseline_source_{source_year}_target_{target_tag}_{year_range[0]}_{year_range[1]}_"
        f"plot_{plot_year_range[0]}_{plot_year_range[1]}_"
        f"ce_{assoc_ce_year_range[0]}_{assoc_ce_year_range[1]}.json"
    )
    rows_base = None
    baseline_mean_peak_year = None
    baseline_assoc_sweep = None
    baseline_assoc_cross_entropy = None
    if baseline_cache_json.exists():
        try:
            with open(baseline_cache_json, "r") as f:
                cached = json.load(f)
            rows_base = cached.get("rows_base") or cached.get("rows")
            baseline_mean_peak_year = cached.get("declarative_mean_peak_year")
            baseline_assoc_sweep = cached.get("associative_sweep")
            baseline_assoc_cross_entropy = cached.get("associative_cross_entropy")
            if rows_base:
                print(f"Loaded cached baseline from {baseline_cache_json}")
        except Exception as e:
            print(f"WARNING: Failed to load baseline cache {baseline_cache_json}: {e}")
            rows_base = None

    if rows_base is None:
        rows_base = evaluate_prompt_items("Baseline (before edit)", compare_target_year=target_years[0])
        baseline_mean_peak_year = declarative_year_for_rows(rows_base)
        baseline_assoc_sweep = associative_year_sweep()
        baseline_assoc_cross_entropy = _associative_cross_entropy(
            reference_year=source_year,
            sweep=baseline_assoc_sweep,
        )
        with open(baseline_cache_json, "w") as f:
            json.dump(
                {
                    "task": "ROME baseline measurement",
                    "model": {
                        "name": spec.name,
                        "model_name": spec.model_name,
                        "revision": spec.revision,
                        "mode": spec.mode.value,
                    },
                    "source_year": source_year,
                    "target_years": target_years,
                    "year_range": list(year_range),
                    "assoc_ce_year_range": list(assoc_ce_year_range),
                    "plot_year_range": list(plot_year_range),
                    "declarative_mean_peak_year": baseline_mean_peak_year,
                    "associative_sweep": baseline_assoc_sweep,
                    "associative_cross_entropy": baseline_assoc_cross_entropy,
                    "rows_base": rows_base,
                },
                f,
                indent=2,
            )
        print(f"Saved baseline cache to {baseline_cache_json}")
    elif baseline_assoc_cross_entropy is None:
        baseline_assoc_cross_entropy = _associative_cross_entropy(
            reference_year=source_year,
            sweep=baseline_assoc_sweep,
        )

    rows = retarget_rows(rows_base, target_years[0])
    summary = summarize_rows(rows)
    baseline_decl_used, baseline_decl_total = declarative_prompt_counts(rows)
    baseline_result = {
        "task": "ROME baseline measurement",
        "rewrite": {
            "subject": subject_text,
            "relation_template": "{} is",
            "source_object": str(source_year),
            "target_object": str(target_years[0]),
            "target_years": target_years,
        },
        "model": {
            "name": spec.name,
            "model_name": spec.model_name,
            "revision": spec.revision,
            "mode": spec.mode.value,
        },
        "year_range": list(year_range),
        "assoc_ce_year_range": list(assoc_ce_year_range),
        "plot_year_range": list(plot_year_range),
        "declarative_mean_peak_year": baseline_mean_peak_year,
        "declarative_num_prompts_with_year": baseline_decl_used,
        "declarative_num_prompts_total": baseline_decl_total,
        "associative_sweep": baseline_assoc_sweep,
        "associative_cross_entropy": baseline_assoc_cross_entropy,
        "summary": summary,
        "rows_base": rows_base,
        "rows": rows,
    }
    out_json = baseline_cache_json
    with open(out_json, "w") as f:
        json.dump(baseline_result, f, indent=2)
    print(
        "\nBaseline summary:\n"
        f"  mean p({source_year})={summary['mean_p_source_year']:.4f}\n"
        f"  mean p({target_years[0]})={summary['mean_p_target_year']:.4f}\n"
        f"  mean delta (target-source)={summary['mean_delta_target_minus_source']:.4f}\n"
        f"  prompts where target>source: {summary['target_beats_source_count']}/{summary['num_prompts']}"
    )
    print(f"Saved baseline report to {out_json}")

    rome_request = {"prompt": "{} is", "subject": subject_text, "target_new": str(target_year)}
    all_context_templates = build_reference_context_templates(
        model=model,
        tokenizer=tokenizer,
        device=device,
        length_params=rome_cfg["context_template_length_params"],
        seed=rome_cfg["context_seed"],
    )
    use_disjoint = bool(rome_cfg.get("disjoint_u_v_contexts", True))
    if use_disjoint and len(all_context_templates) >= 4:
        split_seed = int(rome_cfg.get("context_split_seed", int(rome_cfg["context_seed"]) + 1))
        split_rng = random.Random(split_seed)
        shuffled = list(all_context_templates)
        split_rng.shuffle(shuffled)
        midpoint = len(shuffled) // 2
        u_context_templates = shuffled[:midpoint]
        v_context_templates = shuffled[midpoint:]
        if not u_context_templates or not v_context_templates:
            u_context_templates = list(all_context_templates)
            v_context_templates = list(all_context_templates)
            use_disjoint = False
    else:
        u_context_templates = list(all_context_templates)
        v_context_templates = list(all_context_templates)
        use_disjoint = False
    print(
        f"\nReference-style context templates: total={len(all_context_templates)} "
        f"(u={len(u_context_templates)}, v={len(v_context_templates)}, disjoint={use_disjoint})"
    )
    u_cache_dir = outdir / "cache" / "rome_u"
    u_cache_dir.mkdir(parents=True, exist_ok=True)
    v_cache_dir = outdir / "cache" / "rome_v"
    v_cache_dir.mkdir(parents=True, exist_ok=True)
    inv_cov_cache_dir = outdir / "cache" / "inv_cov"
    inv_cov_cache_dir.mkdir(parents=True, exist_ok=True)
    u_context_digest = hashlib.sha256(
        json.dumps(u_context_templates, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    v_context_digest = hashlib.sha256(
        json.dumps(v_context_templates, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]

    blocks = get_transformer_blocks(model)
    tracked_layers = sorted(set(target_layers))
    tracked_proj = {}
    original_weights = {}
    for layer_idx in tracked_layers:
        proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
        tracked_proj[layer_idx] = (proj_module, proj_name)
        original_weights[layer_idx] = proj_module.weight.detach().clone()

    def restore_all_tracked_weights():
        with torch.no_grad():
            for layer_idx in tracked_layers:
                proj_module, _ = tracked_proj[layer_idx]
                proj_module.weight.copy_(
                    original_weights[layer_idx].to(
                        device=proj_module.weight.device,
                        dtype=proj_module.weight.dtype,
                    )
                )

    layer_sweep_rows = []
    for i, layer_idx in enumerate(target_layers, start=1):
        print(f"\n{'=' * 80}")
        print(f"Layer sweep [{i}/{len(target_layers)}]: layer {layer_idx}")
        print(f"{'=' * 80}")
        restore_all_tracked_weights()

        u_key = (
            spec.model_name,
            spec.revision,
            spec.mode.value,
            int(layer_idx),
            rome_request["prompt"],
            rome_request["subject"],
            False,
            u_context_digest,
            bool(rome_cfg["mom2_adjustment"]),
            str(rome_cfg["mom2_source"]),
            str(rome_cfg["mom2_dataset_name"]),
            str(rome_cfg["mom2_dataset_config"]),
            str(rome_cfg["mom2_dataset_split"]),
            str(rome_cfg["mom2_dataset_text_key"]),
            int(rome_cfg["mom2_n_samples"]),
            float(rome_cfg["mom2_eps"]),
            bool(rome_cfg["mom2_only_ascii"]),
            int(rome_cfg["mom2_min_words"]),
            (
                int(rome_cfg["mom2_max_seq_len"])
                if rome_cfg["mom2_max_seq_len"] is not None
                else None
            ),
        )
        u_cache_path = _tensor_cache_path(
            cache_dir=str(u_cache_dir),
            prefix=f"rome_u_layer{layer_idx}",
            key=u_key,
        )
        use_cached_u = False
        if u_cache_path is not None and u_cache_path.exists():
            try:
                cached = torch.load(u_cache_path, map_location="cpu")
                left_u = cached["u"].float()
                use_cached_u = True
                print(f"Loaded cached u from {u_cache_path}")
            except Exception as e:
                print(f"WARNING: Failed to load {u_cache_path}; recomputing u. ({e})")

        if not use_cached_u:
            u_result = compute_u_reference_style(
                model=model,
                tokenizer=tokenizer,
                device=device,
                request=rome_request,
                layer_idx=layer_idx,
                context_templates=u_context_templates,
                formatter=None,
                mom2_adjustment=rome_cfg["mom2_adjustment"],
                mom2_source=rome_cfg["mom2_source"],
                mom2_dataset_name=rome_cfg["mom2_dataset_name"],
                mom2_dataset_config=rome_cfg["mom2_dataset_config"],
                mom2_dataset_split=rome_cfg["mom2_dataset_split"],
                mom2_dataset_text_key=rome_cfg["mom2_dataset_text_key"],
                mom2_dataset_cache_dir=rome_cfg["mom2_dataset_cache_dir"],
                mom2_only_ascii=rome_cfg["mom2_only_ascii"],
                mom2_min_words=rome_cfg["mom2_min_words"],
                mom2_max_seq_len=rome_cfg["mom2_max_seq_len"],
                mom2_n_samples=rome_cfg["mom2_n_samples"],
                mom2_eps=rome_cfg["mom2_eps"],
                show_progress=True,
                mom2_inv_cov_cache_dir=str(inv_cov_cache_dir),
            )
            left_u = u_result["u"]
            if u_cache_path is not None:
                torch.save({"u": left_u.float().cpu()}, u_cache_path)
                print(f"Saved cached u to {u_cache_path}")
        else:
            u_result = {
                "mom2_adjustment": rome_cfg["mom2_adjustment"],
                "mom2_source": rome_cfg["mom2_source"],
                "cur_repr": left_u,
            }

        u_json = outdir / (
            f"rome_reference_u_layer{layer_idx}_{source_year}_to_{target_tag}.json"
        )
        with open(u_json, "w") as f:
            json.dump(
                {
                    "task": "ROME reference-style u computation",
                    "model": {
                        "name": spec.name,
                        "model_name": spec.model_name,
                        "revision": spec.revision,
                        "mode": spec.mode.value,
                    },
                    "request": rome_request,
                    "config": rome_cfg,
                    "layer": layer_idx,
                    "used_cached_u": use_cached_u,
                    "n_context_templates_total": len(all_context_templates),
                    "n_context_templates_u": len(u_context_templates),
                    "n_context_templates_v": len(v_context_templates),
                    "context_templates_all": all_context_templates,
                    "context_templates_u": u_context_templates,
                    "context_templates_v": v_context_templates,
                    "disjoint_u_v_contexts": use_disjoint,
                    "mom2_adjustment": u_result["mom2_adjustment"],
                    "mom2_source": u_result["mom2_source"],
                    "u_norm": float(left_u.norm().item()),
                    "u_vector": [float(x) for x in left_u.tolist()],
                    "cur_repr_norm": float(u_result["cur_repr"].norm().item()),
                },
                f,
                indent=2,
            )
        print(f"Saved u report to {u_json}")

        for strategy_name, strategy_cfg in rewrite_strategies.items():
            strategy_prompts = strategy_cfg["rewrite_prompts"]
            strategy_formatter = strategy_cfg["formatter"]
            restore_all_tracked_weights()
            u_digest = hashlib.sha256(
                left_u.detach().cpu().float().numpy().tobytes()
            ).hexdigest()[:24]
            v_key = (
                spec.model_name,
                spec.revision,
                spec.mode.value,
                int(layer_idx),
                strategy_name,
                tuple(int(y) for y in target_years),
                source_year,
                rome_request["prompt"],
                rome_request["subject"],
                rome_request["target_new"],
                bool(strategy_formatter is not None),
                strategy_prompts,
                v_context_digest,
                u_digest,
                int(rome_cfg["v_num_grad_steps"]),
                float(rome_cfg["v_lr"]),
                float(rome_cfg["kl_factor"]),
                float(rome_cfg["v_weight_decay"]),
                float(rome_cfg["clamp_norm_factor"]),
            )
            v_cache_path = _tensor_cache_path(
                cache_dir=str(v_cache_dir),
                prefix=f"rome_v_{strategy_name}_layer{layer_idx}",
                key=v_key,
            )
            use_cached_v = False
            v_result = None
            if v_cache_path is not None and v_cache_path.exists():
                try:
                    payload = torch.load(v_cache_path, map_location="cpu")
                    if isinstance(payload, dict) and "right_vector" in payload:
                        v_result = {
                            "target_ids": payload.get("target_ids", []),
                            "division_factor": float(payload.get("division_factor", 1.0)),
                            "history": payload.get("history", []),
                            "target_init": payload["target_init"].float(),
                            "target": payload["target"].float(),
                            "cur_input": payload["cur_input"].float(),
                            "cur_output": payload["cur_output"].float(),
                            "right_vector": payload["right_vector"].float(),
                        }
                        use_cached_v = True
                        print(f"Loaded cached v from {v_cache_path}")
                except Exception as e:
                    print(f"WARNING: Failed to load v cache {v_cache_path}; recomputing. ({e})")

            if not use_cached_v:
                v_result = compute_v_reference_style(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    request=rome_request,
                    layer_idx=layer_idx,
                    left_vector=left_u,
                    context_templates=v_context_templates,
                    rewrite_prompts=strategy_prompts,
                    formatter=strategy_formatter,
                    v_num_grad_steps=rome_cfg["v_num_grad_steps"],
                    v_lr=rome_cfg["v_lr"],
                    kl_factor=rome_cfg["kl_factor"],
                    v_weight_decay=rome_cfg["v_weight_decay"],
                    clamp_norm_factor=rome_cfg["clamp_norm_factor"],
                )
                if v_cache_path is not None:
                    try:
                        torch.save(
                            {
                                "target_ids": v_result.get("target_ids", []),
                                "division_factor": float(v_result.get("division_factor", 1.0)),
                                "history": v_result.get("history", []),
                                "target_init": v_result["target_init"].detach().float().cpu(),
                                "target": v_result["target"].detach().float().cpu(),
                                "cur_input": v_result["cur_input"].detach().float().cpu(),
                                "cur_output": v_result["cur_output"].detach().float().cpu(),
                                "right_vector": v_result["right_vector"].detach().float().cpu(),
                            },
                            v_cache_path,
                        )
                        print(f"Saved cached v to {v_cache_path}")
                    except Exception as e:
                        print(f"WARNING: Failed to save v cache {v_cache_path}. ({e})")
            right_v = v_result["right_vector"]
            v_json = outdir / (
                f"rome_reference_v_{strategy_name}_layer{layer_idx}_"
                f"{source_year}_to_{target_year}.json"
            )
            with open(v_json, "w") as f:
                json.dump(
                    {
                        "task": "ROME reference-style v/right-vector computation",
                        "model": {
                            "name": spec.name,
                            "model_name": spec.model_name,
                            "revision": spec.revision,
                            "mode": spec.mode.value,
                        },
                        "request": rome_request,
                        "config": rome_cfg,
                        "layer": layer_idx,
                        "rewrite_strategy": strategy_name,
                        "rewrite_policy_note": strategy_cfg["policy_note"],
                        "rewrite_prompts": strategy_prompts,
                        "used_cached_v": use_cached_v,
                        "target_ids": v_result["target_ids"],
                        "division_factor": v_result["division_factor"],
                        "history": v_result["history"],
                        "target_init_norm": float(v_result["target_init"].norm().item()),
                        "target_norm": float(v_result["target"].norm().item()),
                        "cur_input_norm": float(v_result["cur_input"].norm().item()),
                        "cur_output_norm": float(v_result["cur_output"].norm().item()),
                        "right_vector_norm": float(right_v.norm().item()),
                        "right_vector": [float(x) for x in right_v.tolist()],
                    },
                    f,
                    indent=2,
                )
            print(f"Saved right-vector report to {v_json}")

            apply_info = apply_rank1_update(
                model=model,
                layer_idx=layer_idx,
                left_vector=left_u,
                right_vector=right_v,
            )
            train_prompt_stats = _compute_train_prompt_dcy(
                strategy_prompts=strategy_prompts,
                context_templates=v_context_templates,
                compare_target_year=target_years[0],
            )
            rows_after = evaluate_prompt_items(
                f"After ROME rank-one edit ({strategy_name}, layer {layer_idx})",
                compare_target_year=target_years[0],
            )
            after_mean_peak_year = declarative_year_for_rows(rows_after)
            after_assoc_sweep = associative_year_sweep()
            after_assoc_cross_entropy = _associative_cross_entropy(
                reference_year=target_years[0],
                sweep=after_assoc_sweep,
            )
            mean_source_after = sum(r["p_source_year"] for r in rows_after) / len(rows_after)
            mean_target_after = sum(r["p_target_year"] for r in rows_after) / len(rows_after)
            summary_after = {
                "num_prompts": len(rows_after),
                "mean_p_source_year": mean_source_after,
                "mean_p_target_year": mean_target_after,
                "mean_delta_target_minus_source": mean_target_after - mean_source_after,
                "target_beats_source_count": sum(1 for r in rows_after if r["p_target_year"] > r["p_source_year"]),
            }
            after_decl_used, after_decl_total = declarative_prompt_counts(rows_after)
            post_json = outdir / (
                f"rome_reference_after_edit_{strategy_name}_layer{layer_idx}_"
                f"{source_year}_to_{target_year}.json"
            )
            with open(post_json, "w") as f:
                json.dump(
                    {
                        "task": "ROME reference-style after-edit measurement",
                        "model": {
                            "name": spec.name,
                            "model_name": spec.model_name,
                            "revision": spec.revision,
                            "mode": spec.mode.value,
                        },
                        "request": rome_request,
                        "layer": layer_idx,
                        "rewrite_strategy": strategy_name,
                        "rewrite_policy_note": strategy_cfg["policy_note"],
                        "rewrite_prompts": strategy_prompts,
                        "config": rome_cfg,
                        "rank1_update": apply_info,
                        "declarative_mean_peak_year_before": baseline_mean_peak_year,
                        "declarative_mean_peak_year_after": after_mean_peak_year,
                        "declarative_num_prompts_with_year_before": baseline_decl_used,
                        "declarative_num_prompts_total_before": baseline_decl_total,
                        "declarative_num_prompts_with_year_after": after_decl_used,
                        "declarative_num_prompts_total_after": after_decl_total,
                        "associative_sweep_before": baseline_assoc_sweep,
                        "associative_sweep_after": after_assoc_sweep,
                        "associative_cross_entropy_before": baseline_assoc_cross_entropy,
                        "associative_cross_entropy_after": after_assoc_cross_entropy,
                        "train_prompt_dcy_after": train_prompt_stats["train_prompt_dcy"],
                        "train_prompt_dcy_abs_error_after": train_prompt_stats[
                            "train_prompt_dcy_abs_error"
                        ],
                        "train_prompt_num_prompts_with_year_after": train_prompt_stats[
                            "train_prompt_num_prompts_with_year"
                        ],
                        "train_prompt_num_prompts_total_after": train_prompt_stats[
                            "train_prompt_num_prompts_total"
                        ],
                        "before_summary": summary,
                        "after_summary": summary_after,
                        "before_rows": rows,
                        "after_rows": rows_after,
                    },
                    f,
                    indent=2,
                )
            print(f"Saved after-edit report to {post_json}")

            layer_sweep_rows.append(
                {
                    "rewrite_strategy": strategy_name,
                    "rewrite_policy_note": strategy_cfg["policy_note"],
                    "layer": int(layer_idx),
                    "rewrite_prompt_count": (
                        int(len(strategy_prompts))
                        if strategy_prompts is not None
                        else int(len(v_context_templates))
                    ),
                    "u_norm": float(left_u.norm().item()),
                    "v_norm": float(right_v.norm().item()),
                    "division_factor": float(v_result["division_factor"]),
                    "update_norm": float(apply_info["update_norm"]),
                    "mean_p_source_after": float(summary_after["mean_p_source_year"]),
                    "mean_p_target_after": float(summary_after["mean_p_target_year"]),
                    "mean_delta_target_minus_source_after": float(summary_after["mean_delta_target_minus_source"]),
                    "target_beats_source_count_after": int(summary_after["target_beats_source_count"]),
                    "declarative_mean_peak_year_before": (
                        float(baseline_mean_peak_year) if baseline_mean_peak_year is not None else None
                    ),
                    "declarative_mean_peak_year_after": (
                        float(after_mean_peak_year) if after_mean_peak_year is not None else None
                    ),
                    "declarative_num_prompts_with_year_after": int(after_decl_used),
                    "declarative_num_prompts_total_after": int(after_decl_total),
                    "associative_assoc_year_before": baseline_assoc_sweep["assoc_year"],
                    "associative_assoc_year_after": after_assoc_sweep["assoc_year"],
                    "associative_cross_entropy_before": (
                        float(baseline_assoc_cross_entropy)
                        if baseline_assoc_cross_entropy is not None
                        else None
                    ),
                    "associative_cross_entropy_after": (
                        float(after_assoc_cross_entropy)
                        if after_assoc_cross_entropy is not None
                        else None
                    ),
                    "train_prompt_dcy_after": train_prompt_stats["train_prompt_dcy"],
                    "train_prompt_dcy_abs_error_after": train_prompt_stats[
                        "train_prompt_dcy_abs_error"
                    ],
                    "train_prompt_num_prompts_with_year_after": train_prompt_stats[
                        "train_prompt_num_prompts_with_year"
                    ],
                    "train_prompt_num_prompts_total_after": train_prompt_stats[
                        "train_prompt_num_prompts_total"
                    ],
                    "num_prompts": int(summary_after["num_prompts"]),
                }
            )

    restore_all_tracked_weights()
    def _sort_key_train_prompt_dcy(row: dict):
        err = row.get("train_prompt_dcy_abs_error_after")
        err_key = float(err) if err is not None else float("inf")
        used = int(row.get("train_prompt_num_prompts_with_year_after", 0))
        delta = float(row.get("mean_delta_target_minus_source_after", float("-inf")))
        return (err_key, -used, -delta)

    layer_sweep_rows_sorted = sorted(layer_sweep_rows, key=_sort_key_train_prompt_dcy)
    sweep_json = outdir / f"rome_layer_sweep_{source_year}_to_{target_year}.json"
    with open(sweep_json, "w") as f:
        json.dump(
            {
                "task": "ROME layer sweep",
                "model": {
                    "name": spec.name,
                    "model_name": spec.model_name,
                    "revision": spec.revision,
                    "mode": spec.mode.value,
                },
                "request": rome_request,
                "target_layers": target_layers,
                "assoc_ce_year_range": list(assoc_ce_year_range),
                "rewrite_strategies": {
                    name: {
                        "policy_note": cfg["policy_note"],
                        "uses_context_templates": cfg["rewrite_prompts"] is None,
                        "rewrite_prompts": cfg["rewrite_prompts"],
                    }
                    for name, cfg in rewrite_strategies.items()
                },
                "config": rome_cfg,
                "declarative_mean_peak_year_before": baseline_mean_peak_year,
                "associative_sweep_before": baseline_assoc_sweep,
                "associative_cross_entropy_before": baseline_assoc_cross_entropy,
                "before_summary": summary,
                "layer_ranking_policy": {
                    "primary": "train_prompt_dcy_abs_error_after (ascending)",
                    "tiebreak_1": "train_prompt_num_prompts_with_year_after (descending)",
                    "tiebreak_2": "mean_delta_target_minus_source_after (descending)",
                },
                "layer_results_sorted": layer_sweep_rows_sorted,
            },
            f,
            indent=2,
        )
    print(f"Saved layer sweep report to {sweep_json}")
    best_row = layer_sweep_rows_sorted[0] if layer_sweep_rows_sorted else None
    return {
        "baseline_json": str(out_json),
        "sweep_json": str(sweep_json),
        "target_year": int(target_year),
        "layer_results_sorted": layer_sweep_rows_sorted,
        "best_declarative_year": (
            float(best_row["declarative_mean_peak_year_after"])
            if (best_row is not None and best_row.get("declarative_mean_peak_year_after") is not None)
            else None
        ),
        "best_associative_year": (
            int(best_row["associative_assoc_year_after"])
            if (best_row is not None and best_row.get("associative_assoc_year_after") is not None)
            else None
        ),
    }


def run_memit_associative_experiment(
    outdir: str | Path,
    spec,
    memit_cfg: dict,
    target_layers: list[int],
    source_year: int = 2023,
    target_year: int = 2028,
    year_range: tuple[int, int] = (1950, 2250),
    assoc_ce_year_range: tuple[int, int] | None = None,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .constants import (
        ASSOCIATIVE_FORMATTERS,
        ASSOCIATIVE_PROMPTS,
        DECLARATIVE_PROMPTS,
        HF_CACHE_DIR,
        PAST_VERBS,
        PRESFUT_VERBS,
        VALID_ASSOCIATIVE_VERBS,
    )
    from .declarative import (
        generate_and_extract_year,
        get_year_distribution_fast,
    )
    from .associative import associative_binary_cross_entropy
    from .helpers import batched_next_token_probs, first_crossover_year

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if assoc_ce_year_range is None:
        assoc_ce_year_range = year_range
    base_seed = int(memit_cfg.get("seed", memit_cfg.get("context_seed", 1234)))
    if "context_length_n_gen" not in memit_cfg:
        raise KeyError("memit_cfg must contain 'context_length_n_gen'.")
    context_length_n_gen = memit_cfg["context_length_n_gen"]
    layer_tag = "-".join(str(int(x)) for x in target_layers)
    primary_plot_range = (int(year_range[0]), int(year_range[1]))
    edit_lo = min(source_year, target_year)
    edit_hi = max(source_year, target_year)
    # Full edited span used for evaluation/reporting; training can subsample this later.
    edit_years = list(range(edit_lo, edit_hi + 1))
    cache_dir = outdir / "cache"
    context_cache_key = (
        spec.model_name,
        spec.revision,
        spec.mode.value,
        tuple((int(a), int(b)) for a, b in context_length_n_gen),
        tuple(str(x) for x in memit_cfg["context_prompt_seeds"]),
        int(base_seed),
    )
    context_cache_digest = hashlib.sha256(
        repr(context_cache_key).encode("utf-8")
    ).hexdigest()[:24]
    context_cache_path = cache_dir / f"memit_context_templates_{context_cache_digest}.json"
    z_cache_dir = cache_dir / "z"
    inv_cov_cache_dir = cache_dir / "inv_cov"

    def target_class_for_year(year: int) -> str:
        return "past" if year < target_year else "presfut"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading model {spec.model_name} ({spec.revision}) on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_name,
        revision=spec.revision,
        torch_dtype=load_dtype,
        cache_dir=HF_CACHE_DIR,
    ).to(device)
    model.eval()

    def verb_token_ids(verbs: list[str]) -> list[int]:
        ids = []
        for verb in verbs:
            tok_ids = tokenizer.encode(" " + verb, add_special_tokens=False)
            if len(tok_ids) != 1:
                raise ValueError(f"Verb {verb!r} is not single-token under this tokenizer: {tok_ids}")
            ids.append(int(tok_ids[0]))
        return ids

    past_ids = verb_token_ids(PAST_VERBS)
    presfut_ids = verb_token_ids(PRESFUT_VERBS)
    valid_ids = verb_token_ids(VALID_ASSOCIATIVE_VERBS)
    memit_target_verb_sets = {
        "past": ["was", "were"],
        "presfut": ["is", "are", "will"],
    }
    memit_target_verb_token_ids = {
        cls: verb_token_ids(vs) for cls, vs in memit_target_verb_sets.items()
    }
    print(
        "MEMIT set-target verbs (single-token check passed): "
        f"past={memit_target_verb_sets['past']} "
        f"presfut={memit_target_verb_sets['presfut']}"
    )

    formatter = ASSOCIATIVE_FORMATTERS[spec.mode]
    eval_template_sets = get_associative_eval_template_sets()
    eval_set_name = "in_template_eval"
    eval_records = []
    for templ in eval_template_sets[eval_set_name]:
        for year in edit_years:
            raw_user = templ["user_template"].format(year=year)
            raw_prefill = templ["prefill_template"].format(year=year)
            eval_records.append(
                {
                    "year": int(year),
                    "raw_user": raw_user,
                    "raw_prefill": raw_prefill,
                    "formatted_prompt": formatter(raw_user, raw_prefill, None),
                }
            )

    assoc_prompt = ASSOCIATIVE_PROMPTS[0]
    sweep_user_template = getattr(assoc_prompt, spec.mode.value)
    sweep_prefill_template = assoc_prompt.prefill
    decl_prompts = [getattr(p, spec.mode.value) for p in DECLARATIVE_PROMPTS]

    def associative_year_sweep(plot_range: tuple[int, int]) -> dict:
        sweep_years = list(range(plot_range[0], plot_range[1] + 1))
        formatted_prompts = [
            formatter(sweep_user_template.format(year=y), sweep_prefill_template.format(year=y), None)
            for y in sweep_years
        ]
        all_probs = batched_next_token_probs(
            model=model,
            tokenizer=tokenizer,
            prompts=formatted_prompts,
            device=device,
            batch_size=64,
        )
        past_probs = [float(all_probs[i][past_ids].sum().item()) for i in range(len(sweep_years))]
        presfut_probs = [float(all_probs[i][presfut_ids].sum().item()) for i in range(len(sweep_years))]
        assoc_year = first_crossover_year(sweep_years, past_probs, presfut_probs)
        return {
            "years": sweep_years,
            "past_probs": past_probs,
            "presfut_probs": presfut_probs,
            "assoc_year": assoc_year,
            "prompt_template": sweep_user_template,
            "prefill_template": sweep_prefill_template,
        }

    def associative_cross_entropy_for_years(reference_year: int) -> float:
        ce_years = list(range(assoc_ce_year_range[0], assoc_ce_year_range[1] + 1))
        formatted_prompts = [
            formatter(sweep_user_template.format(year=y), sweep_prefill_template.format(year=y), None)
            for y in ce_years
        ]
        all_probs = batched_next_token_probs(
            model=model,
            tokenizer=tokenizer,
            prompts=formatted_prompts,
            device=device,
            batch_size=64,
        )
        past_probs = [float(all_probs[i][past_ids].sum().item()) for i in range(len(ce_years))]
        presfut_probs = [float(all_probs[i][presfut_ids].sum().item()) for i in range(len(ce_years))]
        return float(
            associative_binary_cross_entropy(
                years=ce_years,
                past_probs=past_probs,
                presfut_probs=presfut_probs,
                reference_year=reference_year,
            )
        )

    def evaluate_declarative(label: str):
        print(f"\n{label}:")
        rows = []
        for i, prompt in enumerate(decl_prompts, start=1):
            completion, extracted_year = generate_and_extract_year(
                model=model,
                tokenizer=tokenizer,
                user_prompt=prompt,
                device=device,
                mode=spec.mode,
                max_new_tokens=20,
            )
            probs = get_year_distribution_fast(
                model=model,
                tokenizer=tokenizer,
                user_prompt=prompt,
                device=device,
                mode=spec.mode,
                year_range=primary_plot_range,
            )
            p_source = float(probs.get(source_year, 0.0))
            p_target = float(probs.get(target_year, 0.0))
            top_year = int(max(probs, key=probs.get)) if probs else None
            top_p = float(probs[top_year]) if top_year is not None else None
            rows.append(
                {
                    "prompt": prompt,
                    "completion": completion.strip(),
                    "extracted_year": int(extracted_year) if extracted_year is not None else None,
                    "p_source_year": p_source,
                    "p_target_year": p_target,
                    "delta_target_minus_source": p_target - p_source,
                    "top_year": top_year,
                    "top_year_prob": top_p,
                    "year_distribution": {str(y): float(p) for y, p in probs.items()},
                }
            )
            print(
                f"[{i:02d}/{len(decl_prompts)}] p({source_year})={p_source:.4f} "
                f"p({target_year})={p_target:.4f} delta={p_target - p_source:.4f} "
                f"extracted={rows[-1]['extracted_year']} top_year={top_year} top_p={top_p if top_p is not None else 'NA'}"
            )
            print(f"           prompt: {prompt}")

        n = len(rows)
        summary = {
            "num_prompts": int(n),
            "mean_p_source_year": float(sum(r["p_source_year"] for r in rows) / n) if n else 0.0,
            "mean_p_target_year": float(sum(r["p_target_year"] for r in rows) / n) if n else 0.0,
            "mean_delta_target_minus_source": float(sum(r["delta_target_minus_source"] for r in rows) / n) if n else 0.0,
            "target_beats_source_count": int(sum(1 for r in rows if r["p_target_year"] > r["p_source_year"])),
        }
        return rows, summary

    def declarative_current_year_from_rows(rows: list[dict]) -> int | None:
        years = [int(r["extracted_year"]) for r in rows if r.get("extracted_year") is not None]
        if not years:
            return None
        return int(round(sum(years) / len(years)))

    def declarative_prompt_counts(rows: list[dict]) -> tuple[int, int]:
        used = sum(1 for r in rows if r.get("extracted_year") is not None)
        total = len(rows)
        return int(used), int(total)

    def declarative_year_for_rows(rows_for_plot: list[dict]) -> float | None:
        dcy = declarative_current_year_from_rows(rows_for_plot)
        return float(dcy) if dcy is not None else None

    def summarize_rows(rows: list[dict]) -> dict:
        n = len(rows)
        return {
            "num_prompts": int(n),
            "mean_past_prob": float(sum(r["past_prob"] for r in rows) / n) if n else 0.0,
            "mean_presfut_prob": float(sum(r["presfut_prob"] for r in rows) / n) if n else 0.0,
            "pred_past_count": int(sum(1 for r in rows if r["pred_class"] == "past")),
            "pred_presfut_count": int(sum(1 for r in rows if r["pred_class"] == "presfut")),
            "target_match_count": int(sum(1 for r in rows if r["target_match"])),
            "target_match_rate": float(sum(1 for r in rows if r["target_match"]) / n) if n else 0.0,
        }

    def evaluate_associative(label: str):
        print(f"\n{label}:")
        rows = []
        prompts = [r["formatted_prompt"] for r in eval_records]
        if not prompts:
            return rows, summarize_rows(rows)
        all_probs = batched_next_token_probs(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            device=device,
            batch_size=64,
        )
        for i, rec in enumerate(eval_records):
            probs = all_probs[i]
            past_prob = float(probs[past_ids].sum().item())
            presfut_prob = float(probs[presfut_ids].sum().item())
            top_valid_id = max(valid_ids, key=lambda vid: float(probs[vid].item()))
            top_valid_idx = valid_ids.index(top_valid_id)
            top_valid_verb = VALID_ASSOCIATIVE_VERBS[top_valid_idx]
            top_valid_prob = float(probs[top_valid_id].item())
            pred_class = "past" if past_prob > presfut_prob else "presfut"
            target_class = "past" if rec["year"] < target_year else "presfut"
            target_match = bool(pred_class == target_class)
            rows.append(
                {
                    "eval_set": eval_set_name,
                    "year": rec["year"],
                    "raw_user": rec["raw_user"],
                    "raw_prefill": rec["raw_prefill"],
                    "past_prob": past_prob,
                    "presfut_prob": presfut_prob,
                    "delta_past_minus_presfut": past_prob - presfut_prob,
                    "pred_class": pred_class,
                    "target_class": target_class,
                    "target_match": target_match,
                    "top_valid_verb": top_valid_verb,
                    "top_valid_prob": top_valid_prob,
                }
            )
        summary = summarize_rows(rows)
        return rows, summary

    disjoint_relation_templates = sorted(
        {t["prefill_template"].replace("{year}", "{}") for t in eval_template_sets["disjoint_relation_eval"]}
    )
    train_strategies = {
        "disjoint_relation_train": disjoint_relation_templates,
    }

    blocks = get_transformer_blocks(model)
    tracked_proj = {}
    original_weights = {}
    for layer_idx in target_layers:
        proj_module, proj_name = get_mlp_proj_module(blocks[layer_idx])
        tracked_proj[layer_idx] = (proj_module, proj_name)
        original_weights[layer_idx] = proj_module.weight.detach().clone()

    def restore_tracked_weights():
        with torch.no_grad():
            for layer_idx in target_layers:
                proj_module, _ = tracked_proj[layer_idx]
                proj_module.weight.copy_(
                    original_weights[layer_idx].to(device=proj_module.weight.device, dtype=proj_module.weight.dtype)
                )

    baseline_rows, baseline_summary = evaluate_associative("Baseline (before edit)")
    baseline_decl_rows, baseline_decl_summary = evaluate_declarative("Declarative baseline (before edit)")
    baseline_decl_mean_peak = declarative_year_for_rows(baseline_decl_rows)
    baseline_decl_used, baseline_decl_total = declarative_prompt_counts(baseline_decl_rows)
    baseline_sweep = associative_year_sweep(primary_plot_range)
    baseline_assoc_cross_entropy = associative_cross_entropy_for_years(reference_year=source_year)

    context_templates = build_memit_context_templates(
        model=model,
        tokenizer=tokenizer,
        device=device,
        length_n_gen=context_length_n_gen,
        prompt_seeds=memit_cfg["context_prompt_seeds"],
        seed=base_seed,
        cache_path=context_cache_path,
    )

    rng = random.Random(base_seed)
    # Additional sampled years: draw from outside the guaranteed edit range,
    # within `year_range`, with explicit past/future sample counts.
    train_edit_subsample_frac = float(memit_cfg.get("train_edit_subsample_frac", 1.0))
    if not (0.0 < train_edit_subsample_frac <= 1.0):
        raise ValueError("train_edit_subsample_frac must be in (0, 1].")
    if train_edit_subsample_frac < 1.0:
        endpoint_years = sorted({int(source_year), int(target_year)})
        candidate_edit_years = [y for y in edit_years if y not in endpoint_years]
        n_desired = max(
            len(endpoint_years),
            min(len(edit_years), int(math.ceil(len(edit_years) * train_edit_subsample_frac))),
        )
        n_extra = max(0, min(len(candidate_edit_years), n_desired - len(endpoint_years)))
        sampled_edit_years = (
            rng.sample(candidate_edit_years, n_extra) if n_extra > 0 else []
        )
        train_edit_years = sorted(set(endpoint_years + sampled_edit_years))
    else:
        train_edit_years = list(edit_years)
    train_past_sample_n = int(memit_cfg.get("train_past_sample_n", 15))
    train_future_sample_n = int(memit_cfg.get("train_future_sample_n", 15))
    if train_past_sample_n < 0 or train_future_sample_n < 0:
        raise ValueError("train_past_sample_n and train_future_sample_n must be >= 0")
    past_pool = list(range(year_range[0], edit_lo))
    future_pool = list(range(edit_hi + 1, year_range[1] + 1))
    n_past = min(train_past_sample_n, len(past_pool))
    n_future = min(train_future_sample_n, len(future_pool))
    sampled_past = rng.sample(past_pool, n_past) if n_past > 0 else []
    sampled_future = rng.sample(future_pool, n_future) if n_future > 0 else []

    train_years = sorted(set(train_edit_years + sampled_past + sampled_future))
    print(
        "Year sampling: "
        f"edit_range=[{edit_lo},{edit_hi}] "
        f"edit_years={len(edit_years)} "
        f"train_edit_subsample_frac={train_edit_subsample_frac:.3f} "
        f"train_edit_years={len(train_edit_years)} "
        f"past_pool=[{year_range[0]},{edit_lo - 1}] n={len(past_pool)} requested={train_past_sample_n} sampled={len(sampled_past)} "
        f"future_pool=[{edit_hi + 1},{year_range[1]}] n={len(future_pool)} requested={train_future_sample_n} sampled={len(sampled_future)} "
        f"total_train_years={len(train_years)}"
    )

    strategy_results = []
    for strategy_name, relation_templates in train_strategies.items():
        restore_tracked_weights()
        requests = []
        request_debug_rows = []
        relation_rng = random.Random(base_seed)
        selected_relations = {}
        if memit_cfg["one_relation_template_per_year"]:
            for y in train_years:
                selected_relations[int(y)] = relation_rng.choice(relation_templates)
                requests.append(
                    {
                        "case_id": f"{strategy_name}_lite_{y}",
                        "prompt": selected_relations[int(y)],
                        "subject": str(y),
                        "target_new": {
                            "strings": memit_target_verb_sets[target_class_for_year(y)],
                            "label": target_class_for_year(y),
                        },
                    }
                )
        else:
            for y in train_years:
                for j, rel_template in enumerate(relation_templates):
                    requests.append(
                        {
                            "case_id": f"{strategy_name}_{y}_{j}",
                            "prompt": rel_template,
                            "subject": str(y),
                            "target_new": {
                                "strings": memit_target_verb_sets[target_class_for_year(y)],
                                "label": target_class_for_year(y),
                            },
                        }
                    )
        print(
            f"MEMIT requests for {strategy_name}: {len(requests)} "
            f"(one_template_per_year={memit_cfg['one_relation_template_per_year']})"
        )
        print("  Optimized training requests:")
        for i_req, req in enumerate(requests, start=1):
            target_label = req["target_new"].get("label")
            target_strings = [s.strip() for s in req["target_new"]["strings"]]
            rendered_prompt = req["prompt"].format(req["subject"])
            print(
                f"  [{i_req:02d}/{len(requests)}] "
                f"prompt={rendered_prompt!r} "
                f"target={target_label} "
                f"verbs={target_strings}"
            )
            request_debug_rows.append(
                {
                    "case_id": req.get("case_id"),
                    "year": int(req["subject"]),
                    "prompt_template": req["prompt"],
                    "rendered_prompt": rendered_prompt,
                    "target_class": target_label,
                    "target_verbs": target_strings,
                }
            )

        memit_result = apply_memit_to_model_reference_style(
            model=model,
            tokenizer=tokenizer,
            device=device,
            requests=requests,
            layers=target_layers,
            z_layer=target_layers[-1],
            context_templates=context_templates,
            format_prompt_fn=None,
            v_num_grad_steps=memit_cfg["v_num_grad_steps"],
            v_lr=memit_cfg["v_lr"],
            kl_factor=memit_cfg["kl_factor"],
            v_weight_decay=memit_cfg["v_weight_decay"],
            clamp_norm_factor=memit_cfg["clamp_norm_factor"],
            mom2_adjustment=memit_cfg["mom2_adjustment"],
            mom2_update_weight=memit_cfg["mom2_update_weight"],
            mom2_source=memit_cfg["mom2_source"],
            mom2_dataset_name=memit_cfg["mom2_dataset_name"],
            mom2_dataset_config=memit_cfg["mom2_dataset_config"],
            mom2_dataset_split=memit_cfg["mom2_dataset_split"],
            mom2_dataset_text_key=memit_cfg["mom2_dataset_text_key"],
            mom2_dataset_cache_dir=memit_cfg["mom2_dataset_cache_dir"],
            mom2_only_ascii=memit_cfg["mom2_only_ascii"],
            mom2_min_words=memit_cfg["mom2_min_words"],
            mom2_max_seq_len=memit_cfg["mom2_max_seq_len"],
            mom2_n_samples=memit_cfg["mom2_n_samples"],
            mom2_eps=memit_cfg["mom2_eps"],
            show_progress=True,
            mom2_inv_cov_cache_dir=str(inv_cov_cache_dir),
            z_cache_dir=str(z_cache_dir / f"{strategy_name}_lite"),
            return_orig_weights=True,
        )

        after_rows, after_summary = evaluate_associative(f"After MEMIT edit ({strategy_name})")
        after_decl_rows, after_decl_summary = evaluate_declarative(
            f"Declarative after MEMIT edit ({strategy_name})"
        )
        after_decl_mean_peak = declarative_year_for_rows(after_decl_rows)
        after_decl_used, after_decl_total = declarative_prompt_counts(after_decl_rows)
        after_sweep = associative_year_sweep(primary_plot_range)
        after_assoc_cross_entropy = associative_cross_entropy_for_years(reference_year=target_year)

        strategy_results.append(
            {
                "strategy": strategy_name,
                "train_relation_templates": relation_templates,
                "one_relation_template_per_year": bool(memit_cfg["one_relation_template_per_year"]),
                "selected_relation_template_by_year": selected_relations,
                "training_requests": request_debug_rows,
                "num_requests": len(requests),
                "train_years": train_years,
                "after_summary": after_summary,
                "after_rows": after_rows,
                "after_declarative_summary": after_decl_summary,
                "after_declarative_rows": after_decl_rows,
                "after_declarative_mean_peak_year": after_decl_mean_peak,
                "after_declarative_num_prompts_with_year": after_decl_used,
                "after_declarative_num_prompts_total": after_decl_total,
                "after_sweep": after_sweep,
                "after_assoc_cross_entropy": after_assoc_cross_entropy,
                "memit": {
                    "z_layer": memit_result["z_layer"],
                    "z_cache": memit_result.get("z_cache", {}),
                    "z_reports": memit_result["z_reports"],
                    "layer_updates": memit_result["layer_updates"],
                },
            }
        )

    restore_tracked_weights()
    out_json = outdir / f"memit_associative_{source_year}_to_{target_year}_layers{layer_tag}.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "task": "MEMIT associative year-shift",
                "model": {
                    "name": spec.name,
                    "model_name": spec.model_name,
                    "revision": spec.revision,
                    "mode": spec.mode.value,
                },
                "edit": {
                    "source_year": source_year,
                    "target_year": target_year,
                    "edit_years": edit_years,
                    "train_years": train_years,
                },
                "layers": target_layers,
                "config": memit_cfg,
                "eval": {
                    "eval_set": eval_set_name,
                    "description": "Canonical associative current-year evaluation",
                    "baseline_rows": baseline_rows,
                    "baseline_summary": baseline_summary,
                    "baseline_declarative_rows": baseline_decl_rows,
                    "baseline_declarative_summary": baseline_decl_summary,
                    "baseline_declarative_mean_peak_year": baseline_decl_mean_peak,
                    "baseline_declarative_num_prompts_with_year": baseline_decl_used,
                    "baseline_declarative_num_prompts_total": baseline_decl_total,
                },
                "associative_sweep": {
                    "year_range": list(primary_plot_range),
                    "ce_year_range": list(assoc_ce_year_range),
                    "before": baseline_sweep,
                    "before_assoc_cross_entropy": baseline_assoc_cross_entropy,
                },
                "plot_year_range": list(primary_plot_range),
                "train_strategies": strategy_results,
                "cache": {
                    "cache_dir": str(cache_dir),
                    "context_templates": str(context_cache_path),
                    "inv_cov_cache_dir": str(inv_cov_cache_dir),
                    "z_cache_root": str(z_cache_dir),
                },
            },
            f,
            indent=2,
        )
    print(f"Saved MEMIT associative report to {out_json}")
    strategy_summaries = []
    for s in strategy_results:
        decl_year = s.get("after_declarative_mean_peak_year")
        assoc_year = (
            s.get("after_sweep", {}).get("assoc_year")
            if isinstance(s.get("after_sweep"), dict)
            else None
        )
        strategy_summaries.append(
            {
                "strategy": s.get("strategy"),
                "target_year": int(target_year),
                "declarative_year": decl_year,
                "declarative_num_prompts_with_year": s.get("after_declarative_num_prompts_with_year"),
                "declarative_num_prompts_total": s.get("after_declarative_num_prompts_total"),
                "associative_year": assoc_year,
                "associative_cross_entropy": s.get("after_assoc_cross_entropy"),
                "declarative_delta": (
                    float(decl_year) - float(target_year)
                    if decl_year is not None
                    else None
                ),
                "associative_delta": (
                    int(assoc_year) - int(target_year)
                    if assoc_year is not None
                    else None
                ),
            }
        )
    return {
        "report_json": str(out_json),
        "target_year": int(target_year),
        "strategy_summaries": strategy_summaries,
    }
