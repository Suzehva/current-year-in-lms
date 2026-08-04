from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

from .utils import create_sublayer_knockout_hooks, remove_sublayer_knockout_hooks, load_results_for_prompt, sanitize_filename, plot_metric_heatmap, apply_magnitude_if_needed, results_to_matrices
COVERAGE_THRESHOLD = 0.7
EPS = 1e-12

MAGNITUDE_METRICS = {
    "top_vs_rest_p_diff",
    "top_vs_rest_p_diff_zero_if_top_outside",
    "top_vs_rest_logit_diff",
    "top_vs_rest_logit_diff_weighted",
}

METRICS = [
    "top_vs_rest_p_diff",
    "top_vs_rest_p_diff_zero_if_top_outside",
    "top_vs_rest_logit_diff",
    "top_vs_rest_logit_diff_weighted",
    "coverage_ratio",
    "coverage_change",
]

DEFAULT_CACHE_DIR = "experiments/knockout_cache"   # must match runs.py CACHE_DIR (the writer)
MAX_DECODE_TOKENS = 50

# -----------------------
# Debugging / diagnostics
# -----------------------
DEBUG_LAYER_START = 0
DEBUG_POS = 0
PRINT_WARNINGS = False




def _parse_token_positions_with_separators(token_positions, seq_len):
    """
    token_positions: list[int | str] or None

    - int entries select that token position (negative supported).
    - str entries insert a separator column with that label (filled with NaNs).

    Returns:
        ops: list[tuple[str, object]]
          - ("pos", int) for selected positions (non-negative, in-range)
          - ("sep", str) for separator markers
    """
    if token_positions is None:
        return None
    if len(token_positions) == 0:
        raise ValueError("token_positions must be a non-empty list of ints and/or strings.")

    ops = []
    seen_pos = set()
    num_pos = 0

    for entry in token_positions:
        if isinstance(entry, str):
            ops.append(("sep", entry))
            continue

        if not isinstance(entry, int):
            raise TypeError(
                f"token_positions entries must be int or str; got {type(entry)} for {entry!r}"
            )

        j = entry + seq_len if entry < 0 else entry
        if j < 0 or j >= seq_len:
            raise ValueError(
                f"token_positions contains out-of-range index {entry} for seq_len={seq_len} "
                f"(normalized={j})."
            )
        if j in seen_pos:
            raise ValueError(
                f"token_positions contains duplicate position after normalization: {entry} -> {j}."
            )
        seen_pos.add(j)
        num_pos += 1
        ops.append(("pos", j))

    if num_pos == 0:
        raise ValueError("token_positions must include at least one int position (not only strings).")

    return ops

def get_prompts_before_3digit(prompts, model, tokenizer):
    """
    Process prompts and return them decoded right before the 3-digit token.
    
    Args:
        prompts: List of prompt strings to process
        model: Pre-loaded model
        tokenizer: Pre-loaded tokenizer
        
    Returns:
        List of strings where each string is the prompt decoded right before the 3-digit token.
        For prompts where no 3-digit token is found, returns the original prompt.
    """
    device = next(model.parameters()).device
    model.eval()
    
    result_prompts = []
    
    for i, prompt_text in enumerate(prompts):
        
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        context = inputs["input_ids"]
        decoded_ids = context.clone()
        
        three_digit_token = None
        prompt_without_3digit_ids = None
        
        for _ in range(MAX_DECODE_TOKENS):
            with torch.no_grad():
                logits = model(decoded_ids).logits[0, -1]
                probs = torch.softmax(logits, dim=-1)
            
            next_id = torch.argmax(probs).view(1, 1)
            tok_str = tokenizer.decode(next_id[0]).strip()
            
            if tok_str.isdigit() and len(tok_str) == 3:
                three_digit_token = tok_str
                prompt_without_3digit_ids = decoded_ids.clone()
                break
            
            decoded_ids = torch.cat([decoded_ids, next_id], dim=1)
        
        if prompt_without_3digit_ids is not None:
            prompt_without_3digit = tokenizer.decode(prompt_without_3digit_ids[0], skip_special_tokens=True)
            result = prompt_without_3digit
        else:
            raise ValueError(f"No 3-digit token found in prompt: {prompt_text}")
        
        result_prompts.append(result)
    
    return result_prompts



@torch.no_grad()
def understand_metric_preloaded_declarative(
    model,
    tokenizer,
    device,
    prompt,
    all_tokens,          # list[str] token strings (should include top_token_before; we'll enforce)
    sublayer_config,
    verbose=False,
):
    model.eval()

    # --- tokenize prompt ---
    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    input_ids = inputs.input_ids
    seq_len = input_ids.shape[1]

    # --- BEFORE ---
    out_before = model(**inputs, use_cache=False)
    logits_before = out_before.logits[0, -1, :]  # [vocab]
    probs_before = torch.softmax(logits_before, dim=-1)

    top_idx_before = int(torch.argmax(probs_before).item())
    top_prob_before = float(probs_before[top_idx_before].item())
    top_token_before = tokenizer.convert_ids_to_tokens([top_idx_before])[0]

    # --- build all_ids from token strings ---
    if all_tokens is None:
        raise ValueError("all_tokens must be a list of token strings.")

    # Convert token strings to token IDs
    all_tokens_list = [str(t) for t in all_tokens]
    all_token_ids = []
    for token_str in all_tokens_list:
        token_id = tokenizer.convert_tokens_to_ids(token_str)
        all_token_ids.append(token_id)

    assert top_idx_before in all_token_ids, (
        f"top_token_before (id={top_idx_before}, str={tokenizer.convert_ids_to_tokens([top_idx_before])[0]}) "
        f"is not in all_tokens. Either expand all_tokens or change the definition of 'top' "
        f"(e.g., take argmax restricted to all_tokens)."
    )

    all_ids = torch.unique(torch.tensor(all_token_ids, device=device, dtype=torch.long))

    # sanity: competitors must be non-empty
    rest_ids = all_ids[all_ids != top_idx_before]
    if rest_ids.numel() == 0:
        raise ValueError(
            "all_tokens must contain at least 2 distinct token strings (top token + at least 1 competitor)."
        )

    all_token_strs = {tokenizer.convert_ids_to_tokens([int(i)])[0] for i in all_ids.tolist()}

    # --- AFTER (with knockout hooks) ---
    hooks = create_sublayer_knockout_hooks(model, sublayer_config)
    out_after = model(**inputs, use_cache=False)
    remove_sublayer_knockout_hooks(hooks)

    logits_after = out_after.logits[0, -1, :]   # [vocab]
    probs_after = torch.softmax(logits_after, dim=-1)

    top_idx_after = int(torch.argmax(probs_after).item())
    top_prob_after = float(probs_after[top_idx_after].item())
    top_token_after = tokenizer.convert_ids_to_tokens([top_idx_after])[0]

    # =========================
    # OPTION 1: prob-diff style
    # =========================
    p_top_before = float(probs_before[top_idx_before].item())
    p_rest_before = float(probs_before.index_select(0, rest_ids).sum().item())

    p_top_after = float(probs_after[top_idx_before].item())
    p_rest_after = float(probs_after.index_select(0, rest_ids).sum().item())

    # compare top-before token vs the rest of the set
    metric_score_prob = (p_top_after - p_rest_after) - (p_top_before - p_rest_before)

    # ==================================
    # OPTION 2: logits-only log-odds ΔD
    # ==================================
    top_id_t = torch.tensor([top_idx_before], device=device, dtype=torch.long)

    D_before = logits_before.index_select(0, top_id_t)[0] - torch.logsumexp(
        logits_before.index_select(0, rest_ids), dim=0
    )
    D_after = logits_after.index_select(0, top_id_t)[0] - torch.logsumexp(
        logits_after.index_select(0, rest_ids), dim=0
    )
    delta_D = float((D_after - D_before).item())

    # ======================
    # coverage m and Δlog m
    # ======================
    logZ_before = torch.logsumexp(logits_before, dim=0)
    logZ_after  = torch.logsumexp(logits_after,  dim=0)

    S_all_before = torch.logsumexp(logits_before.index_select(0, all_ids), dim=0)
    S_all_after  = torch.logsumexp(logits_after.index_select(0,  all_ids), dim=0)

    logm_before = S_all_before - logZ_before
    logm_after  = S_all_after  - logZ_after

    delta_logm = float((logm_after - logm_before).item())
    m_before = float(torch.exp(logm_before).item())
    m_after  = float(torch.exp(logm_after).item())
    retention_ratio = float(torch.exp(torch.tensor(delta_logm)))

    # warnings
    warn_low_coverage = m_after < COVERAGE_THRESHOLD
    warn_top_token_not_in_all_set = top_token_after not in all_token_strs

    # Same as top_vs_rest_p_diff, but if the *post-intervention* top token is outside
    # the analysis set all_tokens, treat the effect as "no effect" (score = 0).
    metric_score_prob_zero_if_top_outside = (
        0.0 if warn_top_token_not_in_all_set else float(metric_score_prob)
    )

    if verbose:
        print("\n===== DECLARATIVE METRIC DEBUG =====")
        print("Prompt:", repr(prompt))
        toks = tokenizer.convert_ids_to_tokens(inputs.input_ids[0].tolist())
        print(f"Prompt tokens (len={len(toks)}):", toks)
        print("sublayer_config:", sublayer_config)

        print("\n--- TOP TOKENS ---")
        print(f"top_before: id={top_idx_before}, tok={top_token_before!r}, "
              f"decoded={tokenizer.decode([top_idx_before])!r}, prob={top_prob_before:.6f}")
        print(f"top_after : id={top_idx_after},  tok={top_token_after!r}, "
              f"decoded={tokenizer.decode([top_idx_after])!r}, prob={top_prob_after:.6f}")

        print("\n--- ANALYSIS SET (all_tokens) ---")
        print(f"all_ids size: {int(all_ids.numel())}")
        print(f"top_before in all_ids? {int(top_idx_before) in set(all_ids.tolist())}")
        print(f"top_after  in all_ids? {not warn_top_token_not_in_all_set}")

        print("\n--- PROB MASSES (top_before vs rest(all_ids)) ---")
        print(f"p_top_before (before): {p_top_before:.6f}")
        print(f"p_rest_before(before): {p_rest_before:.6f}")
        print(f"p_top_after  (after):  {p_top_after:.6f}")
        print(f"p_rest_after (after):  {p_rest_after:.6f}")

        print("\n--- SCORES ---")
        print(f"top_vs_rest_p_diff: {metric_score_prob:.6f}")
        print(
            "top_vs_rest_p_diff_zero_if_top_outside: "
            f"{metric_score_prob_zero_if_top_outside:.6f} "
            f"(zeroed={warn_top_token_not_in_all_set})"
        )
        if warn_top_token_not_in_all_set:
            print("NOTE: score was forced to 0 because top_token_after is outside all_tokens.")
            print("      Consider inspecting coverage_change / coverage_ratio to see if mass left the set.")
        print(f"top_vs_rest_logit_diff (ΔD): {delta_D:.6f} nats")
        print(f"coverage: m_before={m_before:.6f}, m_after={m_after:.6f}, "
              f"ratio={retention_ratio:.6f}, Δlogm={delta_logm:.6f}")


    weight_geom = (m_before * m_after) ** 0.5
    score_weighted = float(delta_D * weight_geom)

    return {
        "top_token_id_before": top_idx_before,
        "top_token_before": top_token_before,
        "top_token_id_after": top_idx_after,
        "top_token_after": top_token_after,
        "top_prob_before": top_prob_before,
        "top_prob_after": top_prob_after,

        "top_vs_rest_p_diff": metric_score_prob,
        "top_vs_rest_p_diff_zero_if_top_outside": metric_score_prob_zero_if_top_outside,
        "top_vs_rest_logit_diff": delta_D,
        "top_vs_rest_logit_diff_weighted": score_weighted,

        "coverage_ratio": retention_ratio,
        "coverage_change": delta_logm,
        "m_before": m_before,
        "m_after": m_after,

        "p_top_before": p_top_before,
        "p_rest_before": p_rest_before,
        "p_top_after": p_top_after,
        "p_rest_after": p_rest_after,
        "seq_len": seq_len,
        "all_tokens_size": int(all_ids.numel()),
    }

def metric_sweep_declarative(
    model,
    tokenizer,
    prompt,
    all_tokens,
    knockout="both",              # "mhsa", "mlp", or "both"
    num_consecutive_layers=1,
    save_json=None,
    verbose=False,
):
    assert num_consecutive_layers >= 1

    model.eval()
    device = next(model.parameters()).device

    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    input_token_ids = inputs.input_ids[0].tolist()
    input_tokens = tokenizer.convert_ids_to_tokens(input_token_ids)
    seq_len = len(input_tokens)

    n_layers = len(model.model.layers)
    if num_consecutive_layers > n_layers:
        raise ValueError(f"num_consecutive_layers={num_consecutive_layers} > n_layers={n_layers}")

    window_starts = list(range(0, n_layers - num_consecutive_layers + 1))

    results = []
    for layer_start in window_starts:
        layer_end = layer_start + num_consecutive_layers - 1

        for pos in range(seq_len):
            sublayer_config = {
                layer_idx: {"positions": [pos], "knockout": knockout}
                for layer_idx in range(layer_start, layer_end + 1)
            }

            metrics = understand_metric_preloaded_declarative(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt=prompt,
                all_tokens=all_tokens,
                sublayer_config=sublayer_config,
                verbose=verbose,
            )

            results.append({
                "layer_start": layer_start,
                "layer_end": layer_end,
                "layer_window": f"{layer_start}-{layer_end}",
                "pos": pos,
                "token": input_tokens[pos],
                **metrics,
            })

    if save_json:
        with open(save_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved metrics to: {save_json}")

    return results

def plot_all_heatmaps(
    results,
    knockout,
    num_consecutive_layers,
    prompt,
    save_dir=None,
):
    mats, tokens, layer_labels = results_to_matrices(results, METRICS)

    mats = apply_magnitude_if_needed(mats, MAGNITUDE_METRICS)  # magnitude-only for certain metrics (as you already do)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    suffix_parts = []
    if num_consecutive_layers is not None:
        suffix_parts.append(f"k{num_consecutive_layers}")
    if knockout is not None:
        suffix_parts.append(f"ko-{knockout}")
    suffix = ("_".join(suffix_parts))

    prompt_suffix = f"_prompt{sanitize_filename(prompt)}"

    def t(base_title):
        return f"{base_title} [{', '.join(suffix_parts)}]" if suffix_parts else base_title

    # 1) |top_vs_rest_p_diff|
    plot_metric_heatmap(
        mats["top_vs_rest_p_diff"], tokens, layer_labels,
        title=t("|top_vs_rest_p_diff| (magnitude of Δ(p_top - p_rest))"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_top_vs_rest_p_diff.png") if save_dir else None
    )

    # 1b) |top_vs_rest_p_diff_zero_if_top_outside|
    plot_metric_heatmap(
        mats["top_vs_rest_p_diff_zero_if_top_outside"], tokens, layer_labels,
        title=t("|top_vs_rest_p_diff_zero_if_top_outside| (0 if top_after ∉ all_tokens)"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_top_vs_rest_p_diff_zero_if_top_outside.png") if save_dir else None
    )

    # 2) |top_vs_rest_logit_diff|
    plot_metric_heatmap(
        mats["top_vs_rest_logit_diff"], tokens, layer_labels,
        title=t("|top_vs_rest_logit_diff| (magnitude of ΔD log-odds, nats)"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_top_vs_rest_logit_diff.png") if save_dir else None
    )

    # 3) |top_vs_rest_logit_diff_weighted|
    plot_metric_heatmap(
        mats["top_vs_rest_logit_diff_weighted"], tokens, layer_labels,
        title=t("|top_vs_rest_logit_diff_weighted| (magnitude)"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_top_vs_rest_logit_diff_weighted.png") if save_dir else None
    )

    # 4) coverage_ratio
    plot_metric_heatmap(
        mats["coverage_ratio"], tokens, layer_labels,
        title=t("coverage_ratio (m_after / m_before) over all_tokens"),
        cmap="RdBu_r", center=1.0,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_coverage_ratio.png") if save_dir else None
    )

    # 5) coverage_change
    plot_metric_heatmap(
        mats["coverage_change"], tokens, layer_labels,
        title=t("coverage_change (Δ log m = log(m_after/m_before)) over all_tokens"),
        cmap="RdBu_r", center=0.0,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_coverage_change.png") if save_dir else None
    )




def avg_and_plot_tense_triptych_declarative(
    prompts,
    group_name,
    save_dir,
    num_consecutive_layers,
    token_positions,
    cache_dir=None,
    include_both=True,
    metric_key="top_vs_rest_p_diff",
    take_abs=True,
    mean_cmap="Blues",
    var_cmap="Reds",
    ddof=0,
    mean_vmin=None,
    mean_vmax=None,
    var_vmin=0.0,
    var_vmax=None,
    enforce_color_bounds=False,
    ko_title_map=None,
    debug=False,
    debug_layer_start=DEBUG_LAYER_START,
    debug_pos=DEBUG_POS,
):
    """
    Declarative analogue of avg_and_plot_tense_triptych.

    Loads cached per-prompt sweep results for each knockout mode, computes:
      - mean heatmap of `metric_key` across prompts
      - variance heatmap of `metric_key` across prompts

    Then plots a triptych: one panel per knockout mode.

    Args:
        prompts: list[str]
        group_name: e.g. "past", "present", "all"
        save_dir: where to save plots
        num_consecutive_layers: K used in sweeps
        token_positions: list[int] token positions to keep for averaging/plotting.
            Negative indices are supported (-1 = last token). These positions are interpreted
            per-prompt (based on that prompt's seq_len), then the selected token STRINGS
            must match across all prompts (fail-fast if not).
        cache_dir: where JSONs were cached
        include_both: include "both" panel or only ["mhsa","mlp"]
        metric_key: metric to aggregate (default: "top_vs_rest_p_diff")
        take_abs: if True, aggregate abs(metric)
        ddof: variance ddof (0 = population var)
        mean_vmin/mean_vmax: optional fixed colorbar bounds for the mean triptych
        var_vmin/var_vmax: optional fixed colorbar bounds for the variance triptych
        enforce_color_bounds: if True, raise if aggregated values exceed provided colorbar bounds
        ko_title_map: optional mapping from knockout key -> subplot title
    """
    os.makedirs(save_dir, exist_ok=True)
    cache_dir = DEFAULT_CACHE_DIR

    knockout_modes = ["both", "mhsa", "mlp"] if include_both else ["mhsa", "mlp"]

    # -------- load matrices per prompt per knockout --------
    def load_metric_matrix_for_prompt(prompt, ko):
        results = load_results_for_prompt(
            save_dir, prompt, ko, num_consecutive_layers, cache_dir=cache_dir
        )

        # results_to_matrices expects a list of metric keys
        mats, tokens, layer_labels = results_to_matrices(results, [metric_key])

        if metric_key not in mats:
            raise KeyError(
                f"Metric '{metric_key}' not found in mats. Available: {list(mats.keys())}"
            )

        mat = np.array(mats[metric_key], dtype=np.float64)

        # optional abs BEFORE aggregation (matches your prior semantics: mean/var of |metric|)
        if take_abs:
            mat = np.abs(mat)

        seq_len = mat.shape[1]
        ops = _parse_token_positions_with_separators(token_positions, seq_len)
        sep_markers = []
        if ops is not None:
            cols = []
            x_tokens = []
            for kind, val in ops:
                if kind == "pos":
                    cols.append(mat[:, val:val+1])
                    x_tokens.append(tokens[val])
                elif kind == "sep":
                    sep_markers.append((len(x_tokens), val))
                    cols.append(np.full((mat.shape[0], 1), np.nan, dtype=mat.dtype))
                    x_tokens.append(val)
                else:
                    raise ValueError(f"Unknown token_positions op kind: {kind!r}")

            mat = np.concatenate(cols, axis=1)
            tokens = x_tokens

        if debug:
            # Trace a single "cell" from raw JSON -> matrix -> selected/stacked entry.
            # This helps validate whether we're averaging the same values you're inspecting in the JSON.
            raw_cell = None
            for r in results:
                if r.get("layer_start") == debug_layer_start and r.get("pos") == debug_pos:
                    raw_cell = float(r.get(metric_key))
                    raw_token = r.get("token")
                    raw_layer_window = r.get("layer_window")
                    break
            if raw_cell is None:
                raise ValueError(
                    f"[DEBUG] Could not find JSON row for (layer_start={debug_layer_start}, pos={debug_pos}) "
                    f"in prompt={prompt!r}, ko={ko!r}."
                )

            # Map debug_layer_start -> row index in the matrix
            row_idx = None
            for i, lab in enumerate(layer_labels):
                # layer_labels look like "L0-4" or "L0"; debug_layer_start is the start layer.
                lab_str = str(lab)
                if lab_str.startswith(f"L{debug_layer_start}") or lab_str.startswith(f"{debug_layer_start}"):
                    row_idx = i
                    break
            if row_idx is None:
                raise ValueError(
                    f"[DEBUG] Could not map debug_layer_start={debug_layer_start} to a row in layer_labels "
                    f"for prompt={prompt!r}, ko={ko!r}. layer_labels[0:5]={layer_labels[:5]!r}"
                )

            # Column idx: after token_positions selection, the token string at debug_pos should appear in `tokens`
            # unless debug_pos wasn't selected.
            debug_token_str = raw_token
            if debug_token_str in tokens:
                col_idx = tokens.index(debug_token_str)
                mat_cell = float(mat[row_idx, col_idx])
                print(
                    "[DEBUG] "
                    f"group={group_name} ko={ko} metric={metric_key} take_abs={take_abs} "
                    f"prompt={prompt!r} "
                    f"raw(layer_window={raw_layer_window}, layer_start={debug_layer_start}, pos={debug_pos}, token={raw_token!r})={raw_cell:.6f} "
                    f"-> selected_mat[row={row_idx}({layer_labels[row_idx]}), col={col_idx}({tokens[col_idx]!r})]={mat_cell:.6f}"
                )
            else:
                print(
                    "[DEBUG] "
                    f"group={group_name} ko={ko} metric={metric_key} take_abs={take_abs} "
                    f"prompt={prompt!r} "
                    f"raw(layer_window={raw_layer_window}, layer_start={debug_layer_start}, pos={debug_pos}, token={raw_token!r})={raw_cell:.6f} "
                    f"-> token {debug_token_str!r} not in selected tokens={tokens!r} (debug_pos likely not selected by token_positions)"
                )

        return mat, tokens, layer_labels, sep_markers

    # collect: ko -> list of matrices
    mats_by_ko = {}
    tokens_ref = None
    layer_labels_ref = None
    sep_markers_ref = None

    for ko in knockout_modes:
        mats = []
        for p in prompts:
            mat, tokens, layer_labels, sep_markers = load_metric_matrix_for_prompt(p, ko)
            mats.append(mat)

            if tokens_ref is None:
                tokens_ref = tokens
                layer_labels_ref = layer_labels
                sep_markers_ref = sep_markers
            else:
                # require consistent shapes across prompts for clean averaging
                if mat.shape != mats[0].shape:
                    raise ValueError(
                        f"Inconsistent matrix shape within ko='{ko}'. "
                        f"Got {mat.shape} for prompt={p!r}, expected {mats[0].shape}."
                    )
                # require consistent token strings for the selected positions
                if tokens != tokens_ref:
                    raise ValueError(
                        "Selected tokens do not match across prompts for averaging. "
                        f"group_name={group_name!r}, ko={ko!r}. "
                        f"Expected tokens={tokens_ref!r}, got tokens={tokens!r} for prompt={p!r}. "
                        "Adjust token_positions to only include shared tokens."
                    )
                if sep_markers != sep_markers_ref:
                    raise ValueError(
                        "Separator marker structure does not match across prompts for averaging. "
                        f"group_name={group_name!r}, ko={ko!r}. "
                        f"Expected sep_markers={sep_markers_ref!r}, got sep_markers={sep_markers!r} for prompt={p!r}."
                    )
        mats_by_ko[ko] = mats

    # choose x-axis tokens to display (always derived from selected tokens)
    x_tokens = tokens_ref

    # -------- aggregate --------
    mean_by_ko = {}
    var_by_ko = {}

    for ko in knockout_modes:
        stack = np.stack(mats_by_ko[ko], axis=0)  # [n_prompts, n_windows, seq_len]
        # NaNs can be introduced by separator columns in token_positions; use NaN-safe aggregations.
        mean_by_ko[ko] = np.nanmean(stack, axis=0)
        var_by_ko[ko] = np.nanvar(stack, axis=0, ddof=ddof)

    if debug:
        print(
            "[DEBUG] "
            f"Completed stack/aggregate for group={group_name!r}, metric={metric_key!r}, take_abs={take_abs}, "
            f"n_prompts={len(prompts)}, token_positions={token_positions!r}"
        )
        for ko in knockout_modes:
            m = mean_by_ko[ko]
            v = var_by_ko[ko]
            print(
                "[DEBUG] "
                f"ko={ko!r} mean[min={float(np.nanmin(m)):.6f}, max={float(np.nanmax(m)):.6f}] "
                f"var[min={float(np.nanmin(v)):.6f}, max={float(np.nanmax(v)):.6f}]"
            )

    # shared color scaling for comparability
    def _shared_vmax(d):
        return max(float(np.nanmax(m)) for m in d.values())

    auto_mean_vmax = _shared_vmax(mean_by_ko) if take_abs else None
    auto_var_vmax = _shared_vmax(var_by_ko)

    plot_mean_vmin = 0.0 if take_abs and mean_vmin is None else mean_vmin
    plot_mean_vmax = auto_mean_vmax if take_abs and mean_vmax is None else mean_vmax
    plot_var_vmin = var_vmin
    plot_var_vmax = auto_var_vmax if var_vmax is None else var_vmax
    if var_vmax is None and auto_var_vmax <= 0:
        plot_var_vmax = None

    if debug:
        print(
            "[DEBUG] "
            f"shared color scaling: mean_vmax={plot_mean_vmax} (take_abs={take_abs}), var_vmax={plot_var_vmax}"
        )

    if ko_title_map is None:
        ko_title_map = {
            "mhsa": "Attention knockout",
            "mlp": "MLP knockout",
            "both": "Attention + MLP knockout",
        }

    def _max_by_ko(mats_dict):
        return {ko: float(np.nanmax(mat)) for ko, mat in mats_dict.items()}

    mean_max_by_ko = _max_by_ko(mean_by_ko)
    var_max_by_ko = _max_by_ko(var_by_ko)

    print(f"[CHECK] mean max by ko: {mean_max_by_ko}")
    print(f"[CHECK] variance max by ko: {var_max_by_ko}")

    def _enforce_upper_bound(max_by_ko, upper, label):
        if not enforce_color_bounds or upper is None:
            return
        tol = 1e-12
        viol = {ko: v for ko, v in max_by_ko.items() if v > upper + tol}
        if viol:
            raise ValueError(
                f"{label} exceeds fixed upper bound {upper}. "
                f"Violations: {viol}"
            )

    _enforce_upper_bound(mean_max_by_ko, plot_mean_vmax, "mean")
    _enforce_upper_bound(var_max_by_ko, plot_var_vmax, "variance")

    def _clean_token_label(tok):
        # Strip GPT-style "word boundary" marker from display labels.
        cleaned = str(tok).replace("Ġ", "")
        if cleaned == "" or cleaned.isspace():
            return "(space)"
        return cleaned

    plot_x_tokens = [_clean_token_label(t) for t in x_tokens]

    # -------- plotting helper --------
    # Larger typography for readability.
    FONT_TITLE = 24
    FONT_XTICK = 18
    FONT_YTICK = 18
    FONT_CBAR_LABEL = 22
    FONT_CBAR_TICK = 16

    # Show every other y-label for readability.
    plot_layer_labels = []
    for i, lab in enumerate(layer_labels_ref[::-1]):
        plot_layer_labels.append(str(lab) if i % 2 == 0 else "")

    def plot_panels(mats_dict, panel_modes, cmap, center, fname, title_prefix, vmin=None, vmax=None):
        ncols = len(panel_modes)
        fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5.0), squeeze=False)
        axes = axes[0]

        for ax, ko in zip(axes, panel_modes):
            # Flip vertically so layer 0 / earliest window is at the bottom
            mat_plot = mats_dict[ko][::-1, :]
            sns.heatmap(
                mat_plot,
                ax=ax,
                cmap=cmap,
                center=center,
                vmin=vmin,
                vmax=vmax,
                xticklabels=plot_x_tokens,
                yticklabels=plot_layer_labels,
                cbar=True,
            )
            if ax.collections:
                cbar = ax.collections[0].colorbar
                if cbar is not None:
                    cbar.set_label("Year Shift Magnitude", fontsize=FONT_CBAR_LABEL)
                    cbar.ax.tick_params(labelsize=FONT_CBAR_TICK)
            ax.set_title(ko_title_map.get(ko, ko), fontsize=FONT_TITLE)
            # ax.set_xlabel("token position")
            ax.set_ylabel("")

            # optional: reduce label clutter
            ax.tick_params(axis="x", labelrotation=45, labelsize=FONT_XTICK)
            ax.tick_params(axis="y", labelsize=FONT_YTICK)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", va="top")

        plt.tight_layout()
        out_path = os.path.join(save_dir, fname)
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved: {out_path}")

    # filenames consistent with your old naming
    prefix_mean = f"avg_{group_name}_n{len(prompts)}"
    prefix_var  = f"var_{group_name}_n{len(prompts)}"
    abs_tag = "abs_" if take_abs else ""

    suffix = "_sep_xtick" if sep_markers_ref else ""

    # Mean triptych
    plot_panels(
        mean_by_ko,
        knockout_modes,
        cmap=mean_cmap,
        center=None if take_abs else 0.0,
        vmin=plot_mean_vmin,
        vmax=plot_mean_vmax if take_abs else None,
        fname=f"{prefix_mean}_{abs_tag}{metric_key}_triptych{suffix}.png",
        title_prefix=f"mean({abs_tag}{metric_key})",
    )

    # Variance triptych (always >= 0)
    plot_panels(
        var_by_ko,
        knockout_modes,
        cmap=var_cmap,
        center=None,
        vmin=plot_var_vmin,
        vmax=plot_var_vmax,
        fname=f"{prefix_var}_{abs_tag}{metric_key}_triptych{suffix}.png",
        title_prefix=f"var({abs_tag}{metric_key})",
    )

    # Also save separate single-panel plots for attention and MLP.
    separate_kos = [ko for ko in knockout_modes if ko in ["mhsa", "mlp"]]
    if not separate_kos:
        separate_kos = knockout_modes

    for ko in separate_kos:
        plot_panels(
            mean_by_ko,
            [ko],
            cmap=mean_cmap,
            center=None if take_abs else 0.0,
            vmin=plot_mean_vmin,
            vmax=plot_mean_vmax if take_abs else None,
            fname=f"{prefix_mean}_{abs_tag}{metric_key}_ko-{ko}{suffix}.png",
            title_prefix=f"mean({abs_tag}{metric_key})",
        )
        plot_panels(
            var_by_ko,
            [ko],
            cmap=var_cmap,
            center=None,
            vmin=plot_var_vmin,
            vmax=plot_var_vmax,
            fname=f"{prefix_var}_{abs_tag}{metric_key}_ko-{ko}{suffix}.png",
            title_prefix=f"var({abs_tag}{metric_key})",
        )

    return {
        "mean_by_ko": mean_by_ko,
        "var_by_ko": var_by_ko,
        "knockout_modes": knockout_modes,
        "metric_key": metric_key,
        "take_abs": take_abs,
    }




def metrics_for_one_prompt_declarative(
    model,
    tokenizer,
    prompt,
    knockout,
    num_consecutive_layers,
    save_dir,
    all_tokens,
    cache_dir=None,
    make_plot=False,
    use_cache=True,
    verbose=False,
):
    # Build token-string set for "top token in set" warnings on cached results
    all_tokens_list = [str(t) for t in all_tokens]
    all_token_strs = set(all_tokens_list)

    def print_cached_coverage_warnings(results, all_token_strs):
        for r in results:
            m_after = r.get("m_after", None)
            top_token_after = r.get("top_token_after", None)

            if m_after is None or top_token_after is None:
                raise ValueError(f"Missing m_after or top_token_after for result: {r}")

            warn_low_coverage = m_after < COVERAGE_THRESHOLD
            warn_top_token_not_in_all_set = top_token_after not in all_token_strs

            if warn_low_coverage or warn_top_token_not_in_all_set:
                m_before = r.get("m_before", None)
                layer_start = r.get("layer_start", None)
                layer_end = r.get("layer_end", None)
                pos = r.get("pos", None)

                if layer_start is None or layer_end is None or pos is None:
                    raise ValueError(f"Missing layer_start/layer_end/pos for cached warning: {r}")

                sublayer_config = {
                    layer_idx: {"positions": [pos], "knockout": knockout}
                    for layer_idx in range(layer_start, layer_end + 1)
                }

                # Extract declarative prob fields from cached row
                p_top_before = r.get("p_top_before", None)
                p_rest_before = r.get("p_rest_before", None)
                p_top_after = r.get("p_top_after", None)
                p_rest_after = r.get("p_rest_after", None)

                top_prob_before = r.get("top_prob_before", None)
                top_prob_after = r.get("top_prob_after", None)
                top_token_before = r.get("top_token_before", None)
                # top_token_after already extracted above


    os.makedirs(save_dir, exist_ok=True)

    cache_root = cache_dir if cache_dir is not None else save_dir
    os.makedirs(cache_root, exist_ok=True)

    json_path = os.path.join(
        cache_root,
        f"ko={knockout}-k={num_consecutive_layers}-prompt{sanitize_filename(prompt)}.json"
    )

    if use_cache and os.path.exists(json_path):
        results = load_results_for_prompt(
            save_dir, prompt, knockout, num_consecutive_layers, cache_dir=cache_root
        )
        print_cached_coverage_warnings(results, all_token_strs)
    else:
        print(f"Running declarative metric sweep for: {prompt} with knockout {knockout}")
        results = metric_sweep_declarative(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            all_tokens=list(all_tokens),
            knockout=knockout,
            num_consecutive_layers=num_consecutive_layers,
            verbose=verbose,
        )

        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    if make_plot:
        # Use your updated declarative-aware plot_all_heatmaps (new keys).
        plot_all_heatmaps(
            results,
            knockout=knockout,
            num_consecutive_layers=num_consecutive_layers,
            prompt=prompt,
            save_dir=save_dir,
        )

    return results
