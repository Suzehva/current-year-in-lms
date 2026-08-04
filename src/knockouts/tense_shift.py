from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

from .utils import create_sublayer_knockout_hooks, remove_sublayer_knockout_hooks, load_results_for_prompt, sanitize_filename, plot_metric_heatmap, results_to_matrices, apply_magnitude_if_needed

COVERAGE_THRESHOLD = 0.7


def print_coverage_warning(m_before, m_after, sublayer_config, 
                          total_past_prob_before, total_pres_prob_before,
                          total_past_prob_after, total_pres_prob_after,
                          top_prob_before, top_prob_after,
                          top_token_before, top_token_after,
                           warn_low_coverage, warn_top_token_not_in_tense_set):
    """
    Print detailed coverage warning including:
    - Coverage before and after intervention
    - Individual probabilities of past & present tense tokens
    - Top token probability and token string before and after
    """
    if warn_low_coverage:
        return # don't want in this case
        print(f"WARNING: Coverage after intervention is {m_after:.3f} < {COVERAGE_THRESHOLD}.")
    if warn_top_token_not_in_tense_set:
        token_str = f" '{top_token_after}'" if top_token_after is not None else ""
        print(f"WARNING: Top token after intervention{token_str} is not in (past_tokens ∪ present_tokens).")
    if not warn_low_coverage and not warn_top_token_not_in_tense_set:
        print("WARNING: print_coverage_warning called without a warning reason.")
    print(f"  Coverage before intervention: {m_before:.3f}")
    print(f"  Coverage after intervention:  {m_after:.3f}")
    print(f"  Sublayer config: {sublayer_config}")
    
    if total_past_prob_before is not None and total_pres_prob_before is not None:
        print(f"  Past tense tokens prob (before):    {total_past_prob_before:.4f}")
        print(f"  Present tense tokens prob (before): {total_pres_prob_before:.4f}")
    
    if total_past_prob_after is not None and total_pres_prob_after is not None:
        print(f"  Past tense tokens prob (after):     {total_past_prob_after:.4f}")
        print(f"  Present tense tokens prob (after):  {total_pres_prob_after:.4f}")
    
    if top_prob_before is not None:
        token_str = f" '{top_token_before}'" if top_token_before is not None else ""
        print(f"  Top token probability (before): {top_prob_before:.4f}{token_str}")
    
    if top_prob_after is not None:
        token_str = f" '{top_token_after}'" if top_token_after is not None else ""
        print(f"  Top token probability (after):  {top_prob_after:.4f}{token_str}")

METRICS = [
    "tense_p_diff",
    "tense_logit_diff",
    "tense_logit_diff_weighted",
    "tense_coverage_ratio",
    "tense_coverage_change",
]

MAGNITUDE_METRICS = {
    "tense_p_diff",
    "tense_logit_diff",
    "tense_logit_diff_weighted",
}






def mean_and_var_mats_over_prompts(results_list, take_abs_before_stats=True, ddof=0):
    """
    results_list: list where each element is `results` (list of dicts) for one prompt.

    Returns:
      mean_mats: dict metric -> (n_windows, seq_len)
      var_mats:  dict metric -> (n_windows, seq_len)   # variance across prompts
      layer_labels: list[str]
      seq_len: int

    Notes:
      - If take_abs_before_stats=True, variance is computed on abs(metric) for magnitude metrics.
      - ddof=0 gives population variance; ddof=1 gives sample variance (but ddof=1 will yield NaNs if n_prompts=1).
    """
    mats_per_prompt = []
    layer_labels_ref = None
    seq_len_ref = None

    for results in results_list:
        mats, tokens, layer_labels = results_to_matrices(results, METRICS)

        if take_abs_before_stats:
            mats = apply_magnitude_if_needed(mats, MAGNITUDE_METRICS)

        if layer_labels_ref is None:
            layer_labels_ref = layer_labels
        elif layer_labels != layer_labels_ref:
            raise ValueError("layer window window labels differ across prompts; cannot aggregate safely.")

        if seq_len_ref is None:
            seq_len_ref = len(tokens)
        elif len(tokens) != seq_len_ref:
            raise ValueError("Tokenized prompt lengths differ; cannot aggregate without padding/alignment.")

        mats_per_prompt.append(mats)

    mean_mats, var_mats = {}, {}
    for m in METRICS:
        stack = np.stack([mp[m] for mp in mats_per_prompt], axis=0)  # (n_prompts, n_windows, seq_len)
        mean_mats[m] = np.nanmean(stack, axis=0)
        var_mats[m]  = np.nanvar(stack, axis=0, ddof=ddof)

    return mean_mats, var_mats, layer_labels_ref, seq_len_ref


def average_mats_over_prompts(results_list, take_abs_before_avg=True):
    """
    results_list: list where each element is `results` (list of dicts) for one prompt.
    Returns:
      avg_mats: dict metric -> (n_windows, seq_len)
      layer_labels: list[str] length n_windows
      seq_len: int
    """
    mats_per_prompt = []
    layer_labels_ref = None
    seq_len_ref = None

    for results in results_list:
        mats, tokens, layer_labels = results_to_matrices(results, METRICS)

        if take_abs_before_avg:
            mats = apply_magnitude_if_needed(mats, METRICS)

        if layer_labels_ref is None:
            layer_labels_ref = layer_labels
        else:
            if layer_labels != layer_labels_ref:
                raise ValueError("layer window window labels differ across prompts; cannot average safely.")

        if seq_len_ref is None:
            seq_len_ref = len(tokens)
        else:
            if len(tokens) != seq_len_ref:
                raise ValueError("Tokenized prompt lengths differ; cannot average without padding/alignment.")

        mats_per_prompt.append(mats)

    avg_mats = {}
    for m in METRICS:
        stack = np.stack([mp[m] for mp in mats_per_prompt], axis=0)  # (n_prompts, n_windows, seq_len)
        avg_mats[m] = np.nanmean(stack, axis=0)

    return avg_mats, layer_labels_ref, seq_len_ref




def plot_all_heatmaps(
    results,
    knockout,
    num_consecutive_layers,
    prompt,
    save_dir=None,
):
    mats, tokens, layer_labels = results_to_matrices(results)

    mats = apply_magnitude_if_needed(mats, METRICS) # this makes it so we only care about magnitude!

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    # Build suffix like: k=5_knockout=both
    suffix_parts = []
    if num_consecutive_layers is not None:
        suffix_parts.append(f"k{num_consecutive_layers}")
    if knockout is not None:
        suffix_parts.append(f"ko-{knockout}")
    suffix = ("_".join(suffix_parts))
    
    # Add prompt to filename
    prompt_suffix = f"_prompt{sanitize_filename(prompt)}" 

    def t(base_title):
        return f"{base_title} [{', '.join(suffix_parts)}]" if suffix_parts else base_title

    # 1) |tense_p_diff|
    plot_metric_heatmap(
        mats["tense_p_diff"], tokens, layer_labels,
        title=t("|tense_p_diff| (magnitude of Δ(past-pres) prob diff)"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_tense_p_diff.png") if save_dir else None
    )

    # 2) |tense_logit_diff|
    plot_metric_heatmap(
        mats["tense_logit_diff"], tokens, layer_labels,
        title=t("|tense_logit_diff| (magnitude of ΔD set log-odds, nats)"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_tense_logit_diff.png") if save_dir else None
    )

    # 3) |tense_logit_diff_weighted|
    plot_metric_heatmap(
        mats["tense_logit_diff_weighted"], tokens, layer_labels,
        title=t("|tense_logit_diff_weighted| (magnitude)"),
        cmap="rocket", center=None,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_abs_tense_logit_diff_weighted.png") if save_dir else None
    )

    # 4) tense_coverage_ratio
    plot_metric_heatmap(
        mats["tense_coverage_ratio"], tokens, layer_labels,
        title=t("tense_coverage_ratio (m_after / m_before)"),
        cmap="RdBu_r", center=1.0,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_tense_coverage_ratio.png") if save_dir else None
    )

    # 5) tense_coverage_change
    plot_metric_heatmap(
        mats["tense_coverage_change"], tokens, layer_labels,
        title=t("tense_coverage_change (Δ log m = log(m_after/m_before))"),
        cmap="RdBu_r", center=0.0,
        save_path=os.path.join(save_dir, f"{suffix}{prompt_suffix}_tense_coverage_change.png") if save_dir else None
    )







@torch.no_grad()
def understand_metric_preloaded(
    model,
    tokenizer,
    device,
    prompt,
    past_tokens,
    present_tokens,
    sublayer_config,
    verbose=False,
):
    model.eval()

    # single-token assertions
    past_token_ids_list = []
    for token in past_tokens:
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        assert len(token_ids) == 1, f"Token '{token}' tokenizes to {len(token_ids)} tokens, expected 1"
        past_token_ids_list.append(token_ids[0])

    present_token_ids_list = []
    for token in present_tokens:
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        assert len(token_ids) == 1, f"Token '{token}' tokenizes to {len(token_ids)} tokens, expected 1"
        present_token_ids_list.append(token_ids[0])
    total_token_ids = set(past_token_ids_list + present_token_ids_list)
    tense_token_strs = {tokenizer.convert_ids_to_tokens(i) for i in total_token_ids}

    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    input_ids = inputs.input_ids
    seq_len = input_ids.shape[1]

    # BEFORE
    out_before = model(**inputs, use_cache=False)
    logits_before = out_before.logits[0, -1, :]  # [vocab]

    # AFTER
    hooks = create_sublayer_knockout_hooks(model, sublayer_config)
    out_after = model(**inputs, use_cache=False)
    remove_sublayer_knockout_hooks(hooks)
    logits_after = out_after.logits[0, -1, :]  # [vocab]

    # ---- OPTION 1: prob-diff (your original) ----
    probs_before = torch.softmax(logits_before, dim=-1)
    probs_after  = torch.softmax(logits_after, dim=-1)

    total_past_prob_before = sum(probs_before[i].item() for i in past_token_ids_list)
    total_pres_prob_before = sum(probs_before[i].item() for i in present_token_ids_list)
    total_past_prob_after  = sum(probs_after[i].item()  for i in past_token_ids_list)
    total_pres_prob_after  = sum(probs_after[i].item()  for i in present_token_ids_list)

    metric_score_prob = (total_past_prob_after - total_pres_prob_after) - (
        total_past_prob_before - total_pres_prob_before
    )

    # ---- OPTION 2: logits-only set log-odds ΔD ----
    past_ids = torch.tensor(past_token_ids_list, device=device, dtype=torch.long)
    pres_ids = torch.tensor(present_token_ids_list, device=device, dtype=torch.long)

    S_past_before = torch.logsumexp(logits_before.index_select(0, past_ids), dim=0)
    S_pres_before = torch.logsumexp(logits_before.index_select(0, pres_ids), dim=0)
    D_before = S_past_before - S_pres_before

    S_past_after = torch.logsumexp(logits_after.index_select(0, past_ids), dim=0)
    S_pres_after = torch.logsumexp(logits_after.index_select(0, pres_ids), dim=0)
    D_after = S_past_after - S_pres_after

    delta_D = (D_after - D_before).item()

    # ---- coverage m and Δlog m ----
    union_ids = torch.unique(torch.cat([past_ids, pres_ids], dim=0))
    logZ_before = torch.logsumexp(logits_before, dim=0)
    logZ_after  = torch.logsumexp(logits_after,  dim=0)

    S_union_before = torch.logsumexp(logits_before.index_select(0, union_ids), dim=0)
    S_union_after  = torch.logsumexp(logits_after.index_select(0, union_ids), dim=0)

    logm_before = S_union_before - logZ_before
    logm_after  = S_union_after  - logZ_after

    delta_logm = (logm_after - logm_before).item()
    m_before = torch.exp(logm_before).item()
    m_after  = torch.exp(logm_after).item()
    retention_ratio = float(torch.exp(torch.tensor(delta_logm)))

    # Compute top token probabilities and tokens
    top_idx_before = probs_before.argmax().item()
    top_idx_after = probs_after.argmax().item()
    top_prob_before = probs_before[top_idx_before].item()
    top_prob_after = probs_after[top_idx_after].item()
    top_token_before = tokenizer.convert_ids_to_tokens([top_idx_before])[0]
    top_token_after = tokenizer.convert_ids_to_tokens([top_idx_after])[0]

    warn_low_coverage = m_after < COVERAGE_THRESHOLD
    warn_top_token_not_in_tense_set = top_token_after not in tense_token_strs
    if warn_low_coverage or warn_top_token_not_in_tense_set:
        print_coverage_warning(
            m_before=m_before,
            m_after=m_after,
            sublayer_config=sublayer_config,
            total_past_prob_before=total_past_prob_before,
            total_pres_prob_before=total_pres_prob_before,
            total_past_prob_after=total_past_prob_after,
            total_pres_prob_after=total_pres_prob_after,
            top_prob_before=top_prob_before,
            top_prob_after=top_prob_after,
            top_token_before=top_token_before,
            top_token_after=top_token_after,
            warn_low_coverage=warn_low_coverage,
            warn_top_token_not_in_tense_set=warn_top_token_not_in_tense_set,
        )

    weight_geom = (m_before * m_after) ** 0.5
    score_weighted = delta_D * weight_geom

    if verbose:
        toks = tokenizer.convert_ids_to_tokens(inputs.input_ids[0].tolist())
        print("Prompt:", prompt)
        print("Tokens:", toks)
        print("sublayer_config:", sublayer_config)
        print("ΔD:", delta_D, "m_after:", m_after)

    return {
        "tense_p_diff": metric_score_prob,
        "tense_logit_diff": delta_D,
        "tense_logit_diff_weighted": score_weighted,
        "tense_coverage_ratio": retention_ratio,
        "tense_coverage_change": delta_logm,
        "m_before": m_before,
        "m_after": m_after,
        "seq_len": seq_len,
        "total_past_prob_before": total_past_prob_before,
        "total_pres_prob_before": total_pres_prob_before,
        "total_past_prob_after": total_past_prob_after,
        "total_pres_prob_after": total_pres_prob_after,
        "top_prob_before": top_prob_before,
        "top_prob_after": top_prob_after,
        "top_token_before": top_token_before,
        "top_token_after": top_token_after,
    }

def metric_sweep(
    model,
    tokenizer,
    prompt,
    past_tokens,
    present_tokens,
    knockout="both",              # "mhsa", "mlp", or "both"
    num_consecutive_layers=1,
    save_json=None,
    verbose=False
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

    # windows are [start, start+K-1]
    window_starts = list(range(0, n_layers - num_consecutive_layers + 1))

    results = []
    for layer_start in window_starts:
        layer_end = layer_start + num_consecutive_layers - 1

        for pos in range(seq_len):
            sublayer_config = {
                layer_idx: {"positions": [pos], "knockout": knockout}
                for layer_idx in range(layer_start, layer_end + 1)
            }

            metrics = understand_metric_preloaded(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt=prompt,
                past_tokens=past_tokens,
                present_tokens=present_tokens,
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


def metrics_for_one_prompt(
    model,
    tokenizer,
    past_tokens,
    present_tokens,
    prompt,
    knockout,
    num_consecutive_layers,
    save_dir,
    cache_dir=None,
    make_plot=False,
    use_cache=True,
    verbose=False,
):
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    tense_token_ids = []
    for token in past_tokens:
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        assert len(token_ids) == 1, f"Token '{token}' tokenizes to {len(token_ids)} tokens, expected 1"
        tense_token_ids.append(token_ids[0])
    for token in present_tokens:
        token_ids = tokenizer.encode(token, add_special_tokens=False)
        assert len(token_ids) == 1, f"Token '{token}' tokenizes to {len(token_ids)} tokens, expected 1"
        tense_token_ids.append(token_ids[0])
    tense_token_strs = {tokenizer.convert_ids_to_tokens(i) for i in set(tense_token_ids)}

    def print_cached_coverage_warnings(results, tense_token_strs):
        """
        When serving cached sweep results, we still want to surface the same low-coverage
        warnings that would have been printed during `understand_metric_preloaded()`.
        """
        for r in results:
            m_after = r.get("m_after", None)
            top_token_after = r.get("top_token_after", None)
            if m_after is None or top_token_after is None:
                raise ValueError(f"Missing m_after or top_token_after for result: {r}")
            warn_low_coverage = m_after < COVERAGE_THRESHOLD
            warn_top_token_not_in_tense_set = top_token_after not in tense_token_strs
            if warn_low_coverage or warn_top_token_not_in_tense_set:
                m_before = r.get("m_before", None)
                layer_start = r.get("layer_start", None)
                layer_end = r.get("layer_end", None)
                pos = r.get("pos", None)

                sublayer_config = {
                    layer_idx: {"positions": [pos], "knockout": knockout}
                    for layer_idx in range(layer_start, layer_end + 1)
                }
                
                # Extract probability data from cached results
                total_past_prob_before = r.get("total_past_prob_before", None)
                total_pres_prob_before = r.get("total_pres_prob_before", None)
                total_past_prob_after = r.get("total_past_prob_after", None)
                total_pres_prob_after = r.get("total_pres_prob_after", None)
                top_prob_before = r.get("top_prob_before", None)
                top_prob_after = r.get("top_prob_after", None)
                top_token_before = r.get("top_token_before", None)
                top_token_after = r.get("top_token_after", None)
                
                print_coverage_warning(
                    m_before=m_before,
                    m_after=m_after,
                    sublayer_config=sublayer_config,
                    total_past_prob_before=total_past_prob_before,
                    total_pres_prob_before=total_pres_prob_before,
                    total_past_prob_after=total_past_prob_after,
                    total_pres_prob_after=total_pres_prob_after,
                    top_prob_before=top_prob_before,
                    top_prob_after=top_prob_after,
                    top_token_before=top_token_before,
                    top_token_after=top_token_after,
                    warn_low_coverage=warn_low_coverage,
                    warn_top_token_not_in_tense_set=warn_top_token_not_in_tense_set,
                )

    cache_root = cache_dir if cache_dir is not None else save_dir
    json_path = os.path.join(
        cache_root,
        f"ko={knockout}-k={num_consecutive_layers}-prompt{sanitize_filename(prompt)}.json"
    )

    if use_cache and os.path.exists(json_path):
        print(f"Loading cached results from: {json_path}")
        results = load_results_for_prompt(save_dir, prompt, knockout, num_consecutive_layers, cache_dir=cache_root)
        print_cached_coverage_warnings(results, tense_token_strs)
    else:
        print(f"Running metric sweep for: {prompt} with knockout {knockout}")
        results = metric_sweep(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            past_tokens=list(past_tokens),
            present_tokens=list(present_tokens),
            knockout=knockout,
            num_consecutive_layers=num_consecutive_layers,
            verbose=verbose,
        )

        os.makedirs(cache_root, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    if make_plot:
        plot_all_heatmaps(
            results,
            knockout=knockout,
            num_consecutive_layers=num_consecutive_layers,
            prompt=prompt,
            save_dir=save_dir,
        )

    return results

def plot_tense_p_diff_triptych_variance(
    results_list_by_knockout,   # dict: ko -> list[results_for_prompt]
    num_consecutive_layers,
    save_dir,
    prefix,
    tokens_override,
    take_abs=True,
    cmap="viridis",
    ddof=0,
    font_size=26,
):
    """
    Creates ONE figure with 2 or 3 heatmaps: [both, mhsa, mlp] or [mhsa, mlp]
    showing variance (over prompts) of tense_p_diff (optionally abs()).
    """
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "figure.titlesize": font_size,
    })

    knockouts = list(results_list_by_knockout.keys())
    if "both" in knockouts:
        knockouts = ["both", "mhsa", "mlp"]
    else:
        knockouts = ["mhsa", "mlp"]
    
    for ko in knockouts:
        if ko not in results_list_by_knockout:
            raise ValueError(f"Missing knockout '{ko}' in results_list_by_knockout")

    var_by_ko = {}
    layer_labels_ref = None
    seq_len_ref = None

    for ko in knockouts:
        mean_mats, var_mats, layer_labels, seq_len = mean_and_var_mats_over_prompts(
            results_list_by_knockout[ko],
            take_abs_before_stats=take_abs,
            ddof=ddof,
        )
        mat_var = var_mats["tense_p_diff"]  # (n_windows, seq_len)

        if layer_labels_ref is None:
            layer_labels_ref = layer_labels
        elif layer_labels != layer_labels_ref:
            raise ValueError("layer window labels differ across knockouts; cannot compare/plot safely.")

        if seq_len_ref is None:
            seq_len_ref = seq_len
        elif seq_len != seq_len_ref:
            raise ValueError("seq_len differs across knockouts; cannot compare/plot safely.")

        var_by_ko[ko] = mat_var

    os.makedirs(save_dir, exist_ok=True)

    tokens = tokens_override
    if len(tokens) != seq_len_ref:
        raise ValueError(
            f"tokens_override has length {len(tokens)} but seq_len is {seq_len_ref}. "
            f"Adjust tokens_override or enforce same tokenization length."
        )

    # Variance is nonnegative; use shared scale across panels
    vmin = 0.0
    vmax = 0.18
    center = None

    n_panels = len(knockouts)
    first_ko = knockouts[0]
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(max(12, 0.9 * len(tokens) * n_panels), max(6, 0.3 * var_by_ko[first_ko].shape[0])),
        constrained_layout=True,
        sharey=True,
    )
    
    # Handle case where there's only 1 or 2 panels
    if n_panels == 1:
        axes = [axes]

    titles = {"both": "Attn+MLP Knockout", "mhsa": "Attn Knockout", "mlp": "MLP Knockout"}

    for i, ko in enumerate(knockouts):
        ax = axes[i]
        mat = var_by_ko[ko]
        mat_flipped = np.flip(mat, axis=0)

        show_cbar = (i == n_panels - 1)
        sns.heatmap(
            mat_flipped,
            ax=ax,
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            cbar=show_cbar,
            cbar_kws={"label": "Var over prompts (tense_p_diff)"} if show_cbar else None,
            linewidths=0.0,
            yticklabels=False,
        )

        ax.set_title(f"{titles[ko]} (variance)")
        # ax.set_xlabel("Token position")

        ax.set_xticks(np.arange(len(tokens)) + 0.5)
        ax.set_xticklabels(tokens, rotation=45, ha="right")

        if i == 0:
            ax.set_ylabel("layer window")
            ax.set_yticks(np.arange(len(layer_labels_ref)) + 0.5)
            ax.set_yticklabels(layer_labels_ref[::-1], rotation=0)
        else:
            ax.set_ylabel("")
            # sharey=True: don't mutate shared tick labels; just hide them on this axis
            ax.tick_params(axis="y", left=False, labelleft=False)

    # Manually set shared y-axis ticks/labels AFTER all heatmaps are created
    yticks = np.arange(len(layer_labels_ref)) + 0.5
    for ax in axes:
        ax.set_yticks(yticks)

    # because mat is flipped vertically, labels must be reversed
    axes[0].set_yticklabels(layer_labels_ref[::-1], rotation=0, fontsize=15)  # <-- smaller here
    axes[0].set_ylabel("layer window")

    # hide y labels on the other panels (optional)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
        
    suffix = f"_k{num_consecutive_layers}_triptych"
    abs_tag = "_abs" if take_abs else ""
    ddof_tag = f"_ddof{ddof}"
    out_path = os.path.join(save_dir, f"{prefix}{suffix}{abs_tag}{ddof_tag}_tense_p_diff_var.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved triptych variance to: {out_path}")

def plot_tense_p_diff_triptych_averaged(
    results_list_by_knockout,   # dict: ko -> list[results_for_prompt]
    num_consecutive_layers,
    save_dir,
    prefix,
    tokens_override,
    take_abs=True,              # magnitude by default
    cmap="magma",
    font_size=26,
):
    """
    Creates ONE figure with 2 or 3 heatmaps: [both, mhsa, mlp] or [mhsa, mlp]
    showing averaged (over prompts) tense_p_diff (optionally abs()).

    results_list_by_knockout:
      {
        "both": [results_prompt1, results_prompt2, ...],  # optional
        "mhsa": [...],
        "mlp":  [...],
      }
    """
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "figure.titlesize": font_size,
    })

    knockouts = list(results_list_by_knockout.keys())
    if "both" in knockouts:
        knockouts = ["both", "mhsa", "mlp"]
    else:
        knockouts = ["mhsa", "mlp"]
    
    for ko in knockouts:
        if ko not in results_list_by_knockout:
            raise ValueError(f"Missing knockout '{ko}' in results_list_by_knockout")

    # Average for each knockout
    avg_by_ko = {}
    layer_labels_ref = None
    seq_len_ref = None

    for ko in knockouts:
        avg_mats, layer_labels, seq_len = average_mats_over_prompts(
            results_list_by_knockout[ko],
            take_abs_before_avg=take_abs,   # this will abs() tense_p_diff since it's in MAGNITUDE_METRICS
        )
        mat = avg_mats["tense_p_diff"]  # (n_windows, seq_len)

        # Safety: ensure consistent axes across knockouts
        if layer_labels_ref is None:
            layer_labels_ref = layer_labels
        elif layer_labels != layer_labels_ref:
            raise ValueError(f"layer window labels differ across knockouts; cannot compare/plot safely.")

        if seq_len_ref is None:
            seq_len_ref = seq_len
        elif seq_len != seq_len_ref:
            raise ValueError(f"seq_len differs across knockouts; cannot compare/plot safely.")

        avg_by_ko[ko] = mat

    os.makedirs(save_dir, exist_ok=True)

    # X-axis tokens (generic)
    tokens = tokens_override
    if len(tokens) != seq_len_ref:
        raise ValueError(
            f"tokens_override has length {len(tokens)} but seq_len is {seq_len_ref}. "
            f"Adjust tokens_override or enforce same tokenization length."
        )

    # Shared color scaling across panels
    if take_abs:
        vmin = 0.0
        vmax = 0.95
        center = None
    else:
        max_abs = max(float(np.nanmax(np.abs(avg_by_ko[ko]))) for ko in knockouts)
        vmin, vmax = -max_abs, max_abs
        center = 0.0
        cmap = "RdBu_r" if cmap is None else cmap

    # Make a single figure with 2 or 3 subplots + one shared colorbar
    n_panels = len(knockouts)
    first_ko = knockouts[0]
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(max(12, 0.9 * len(tokens) * n_panels), max(6, 0.3 * avg_by_ko[first_ko].shape[0])),
        constrained_layout=True,
        sharey=True,
    )
    
    # Handle case where there's only 1 or 2 panels
    if n_panels == 1:
        axes = [axes]

    titles = {"both": "Attn+MLP Knockout", "mhsa": "Attn Knockout", "mlp": "MLP Knockout"}

    # We'll draw the colorbar on the last axis only (shared scale)
    cbar_ax = None
    for i, ko in enumerate(knockouts):
        ax = axes[i]
        mat = avg_by_ko[ko]

        # Flip vertically so layer 0 at bottom (match your other plots)
        mat_flipped = np.flip(mat, axis=0)

        show_cbar = (i == n_panels - 1)
        hm = sns.heatmap(
            mat_flipped,
            ax=ax,
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            cbar=show_cbar,
            cbar_kws={"label": "tense shift magnitude"} if show_cbar else None,
            linewidths=0.0,
            yticklabels=False,
        )

        ax.set_title(titles[ko])
        # ax.set_xlabel("Token position")

        # x ticks
        ax.set_xticks(np.arange(len(tokens)) + 0.5)
        ax.set_xticklabels(tokens, rotation=45, ha="right")

        # y ticks (labels only on leftmost)
        if i == 0:
            ax.set_ylabel("layer window")
            ax.set_yticks(np.arange(len(layer_labels_ref)) + 0.5)
            ax.set_yticklabels(layer_labels_ref[::-1], rotation=0)
        else:
            ax.set_ylabel("")
            # sharey=True: don't mutate shared tick labels; just hide them on this axis
            ax.tick_params(axis="y", left=False, labelleft=False)

    # Manually set shared y-axis ticks/labels AFTER all heatmaps are created
    yticks = np.arange(len(layer_labels_ref)) + 0.5
    for ax in axes:
        ax.set_yticks(yticks)

    # because mat is flipped vertically, labels must be reversed
    axes[0].set_yticklabels(layer_labels_ref[::-1], rotation=0, fontsize=15)
    axes[0].set_ylabel("layer window")

    # hide y labels on the other panels (optional)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)


    suffix = f"_k{num_consecutive_layers}_triptych"
    abs_tag = "_abs" if take_abs else ""
    out_path = os.path.join(save_dir, f"{prefix}{suffix}{abs_tag}_tense_p_diff.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved triptych to: {out_path}")

def avg_and_plot_tense_triptych(prompts, group_name, save_dir, num_consecutive_layers, tokens_override, cache_dir=None, include_both=True):
    """
    Args:
        include_both: If True, includes "both" (MLP+ATTN) knockout in plots. 
                     If False, only includes "mhsa" and "mlp" knockouts.
    """
    knockout_modes = ["both", "mhsa", "mlp"] if include_both else ["mhsa", "mlp"]
    
    results_list_by_knockout = {}
    for ko in knockout_modes:
        results_list_by_knockout[ko] = [
            load_results_for_prompt(save_dir, p, ko, num_consecutive_layers,
                                    cache_dir=cache_dir if cache_dir is not None else save_dir)
            for p in prompts
        ]

    # Mean triptych (existing)
    plot_tense_p_diff_triptych_averaged(
        results_list_by_knockout=results_list_by_knockout,
        num_consecutive_layers=num_consecutive_layers,
        save_dir=save_dir,
        prefix=f"avg_{group_name}_n{len(prompts)}",
        tokens_override=tokens_override,
        take_abs=True,
        cmap="Blues",
    )

    # Variance triptych (new)
    plot_tense_p_diff_triptych_variance(
        results_list_by_knockout=results_list_by_knockout,
        num_consecutive_layers=num_consecutive_layers,
        save_dir=save_dir,
        prefix=f"var_{group_name}_n{len(prompts)}",
        tokens_override=tokens_override,
        take_abs=True,     # variance of |tense_p_diff| if you keep this True
        cmap="Reds",
        ddof=0,            # keep 0 unless you really want sample variance
    )