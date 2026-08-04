from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

def results_to_matrices(results, metrics):
    """
    results: list of dicts with keys: layer_start, layer_end, pos, token, and metric keys.
    Returns:
      mats: dict metric -> np.array shape (n_windows, seq_len)
      tokens: list[str] length seq_len (x-axis labels)
      layer_labels: list[str] length n_windows (y-axis labels like "L1-3" or "L1")
    
    Raises:
      ValueError: if any (layer_window, position) combination is missing or if any metric is missing
    """
    
    layer_starts = sorted({r["layer_start"] for r in results})
    poses  = sorted({r["pos"]   for r in results})
    n_windows = len(layer_starts)
    seq_len  = max(poses) + 1

    # Verify we have all combinations
    expected_count = n_windows * seq_len
    if len(results) != expected_count:
        raise ValueError(
            f"Expected {expected_count} results ({n_windows} windows x {seq_len} positions), "
            f"but got {len(results)}. Some (layer_window, position) combinations are missing."
        )

    mats = {m: np.zeros((n_windows, seq_len), dtype=float) for m in metrics}
    tokens = [""] * seq_len
    seen = set()  # Track (window_idx, pos) to detect duplicates
    
    # Map layer_start to window index
    layer_start_to_idx = {ls: idx for idx, ls in enumerate(layer_starts)}
    
    # Build layer labels (e.g., "L1-3" or "L1")
    layer_labels = []
    layer_ranges = {}  # layer_start -> (layer_start, layer_end)
    for r in results:
        ls = r["layer_start"]
        if ls not in layer_ranges:
            layer_ranges[ls] = (r["layer_start"], r["layer_end"])
    
    for ls in layer_starts:
        start, end = layer_ranges[ls]
        if start == end:
            layer_labels.append(f"{start}")
        else:
            layer_labels.append(f"{start}-{end}")

    for r in results:
        window_idx = layer_start_to_idx[r["layer_start"]]
        pos = r["pos"]
        
        # Check for duplicates
        key = (window_idx, pos)
        if key in seen:
            raise ValueError(
                f"Duplicate entry found for layer_start={r['layer_start']} (window {window_idx}), "
                f"pos={pos}"
            )
        seen.add(key)
        
        tokens[pos] = r.get("token", tokens[pos])
        
        # Verify all metrics are present
        for m in metrics:
            if m not in r:
                raise ValueError(
                    f"Metric '{m}' missing for layer_start={r['layer_start']}, pos={pos}"
                )
            mats[m][window_idx, pos] = float(r[m])

    return mats, tokens, layer_labels

def apply_magnitude_if_needed(mats, magnitude_metrics):
    """
    Returns a new dict of mats where selected metrics are abs()'d.
    """
    out = {}
    for k, v in mats.items():
        out[k] = np.abs(v) if k in magnitude_metrics else v
    return out

def create_sublayer_knockout_hooks(model, sublayer_config):
    def make_knockout_hook(positions):
        def hook(module, input, output):
            if isinstance(output, tuple):
                output_tensor = output[0].clone()
                other_outputs = output[1:]
            else:
                output_tensor = output.clone()
                other_outputs = None

            for pos in positions:
                output_tensor[:, pos, :] = 0

            if other_outputs is not None:
                return (output_tensor,) + other_outputs
            else:
                return output_tensor
        return hook

    hooks = []
    for layer_idx, config in sublayer_config.items():
        positions = config["positions"]
        knockout_type = config["knockout"]

        if knockout_type in ["mhsa", "both"]:
            attn_module = model.model.layers[layer_idx].self_attn
            hooks.append(attn_module.register_forward_hook(make_knockout_hook(positions)))

        if knockout_type in ["mlp", "both"]:
            mlp_module = model.model.layers[layer_idx].mlp
            hooks.append(mlp_module.register_forward_hook(make_knockout_hook(positions)))

    return hooks

def remove_sublayer_knockout_hooks(hooks):
    for h in hooks:
        h.remove()


def load_results_for_prompt(save_dir, prompt, knockout, num_consecutive_layers, cache_dir='experiments/knockout_cache'):
    json_path = os.path.join(
        cache_dir,
        f"ko={knockout}-k={num_consecutive_layers}-prompt{sanitize_filename(prompt)}.json"
    )
    with open(json_path, "r") as f:
        return json.load(f)



def sanitize_filename(text):
    """Convert text to a safe filename string.

    Deliberately not shared with helpers.sanitize_filename or corpus.sanitize_filename:
    this one strips disallowed characters, while those two substitute "_" for them, and
    corpus's also replaces hyphens. The three therefore produce different names, and the
    cache keys under experiments/knockout_cache/ are built from this one -- unifying them
    would rename every cached result and every output file.
    """
    text = text.replace(' ', '_')
    text = re.sub(r'[^\w\-_]', '', text)
    return text

def plot_metric_heatmap(mat, tokens, layer_labels, title, cmap="coolwarm", center=None, vmin=None, vmax=None, save_path=None):
    """
    mat: (n_windows, seq_len)
    tokens: list of token strings for x-axis
    layer_labels: list of layer labels for y-axis (e.g., ["L0", "L1", "L2-4"])
    save_path: if provided, save the figure to this path instead of showing
    """
    # Flip matrix vertically so layer 0 is at the bottom
    mat_flipped = np.flip(mat, axis=0)
    
    plt.figure(figsize=(max(10, 0.8 * len(tokens)), max(6, 0.25 * mat.shape[0])))
    ax = sns.heatmap(
        mat_flipped,
        cmap=cmap,
        center=center,
        vmin=vmin,
        vmax=vmax,
        cbar=True,
        linewidths=0.0,
        # yticklabels=False,
    )
    ax.set_title(title)
    # ax.set_xlabel("Token position")
    ax.set_ylabel("Layer")

    # ticks
    ax.set_xticks(np.arange(len(tokens)) + 0.5)
    ax.set_xticklabels(tokens, rotation=45, ha="right")

    # Reverse y-tick labels so layer 0 is at bottom
    ax.set_yticks(np.arange(len(layer_labels)) + 0.5)
    ax.set_yticklabels(layer_labels[::-1], rotation=0)  # Reverse the labels

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()



