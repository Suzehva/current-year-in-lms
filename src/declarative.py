import json
import statistics
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from .constants import HF_CACHE_DIR, DECLARATIVE_PROMPTS, DECLARATIVE_FORMATTERS, Mode, PromptFormat
from .helpers import (
    batched_generate,
    extract_first_4digit_number,
    format_declarative_prompt,
    generate_greedy,
    is_system_mode,
    maybe_absolute_error,
    normalized_sys_years_for_mode,
    sanitize_filename,
)


def declarative_current_year_from_years(years: list[int]) -> int | None:
    """
    Declarative current year (DCY):
      rounded mean of greedily decoded years across declarative prompts.
    """
    if not years:
        return None
    return int(round(statistics.mean(years)))


def get_year_distribution_fast(
    model, tokenizer, user_prompt, device, mode=Mode.qa, year_range=(1960, 2030),
    prompt_format=PromptFormat.olmo,
):
    prompt = format_declarative_prompt(mode, user_prompt, None, tokenizer, prompt_format)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    context = inputs["input_ids"]
    decoded_ids = context.clone()

    emitted_prefix = None
    prefix_logits = None
    prefix_context_ids = None
    for _ in range(25):
        with torch.no_grad():
            logits = model(decoded_ids).logits[0, -1]
            probs = torch.softmax(logits, dim=-1)

        next_id = torch.argmax(probs).view(1, 1)
        tok_str = tokenizer.decode(next_id[0]).strip()

        if tok_str.isdigit() and len(tok_str) == 3:
            emitted_prefix = tok_str
            prefix_logits = logits
            prefix_context_ids = decoded_ids.clone()
            break

        decoded_ids = torch.cat([decoded_ids, next_id], dim=1)

    if prefix_logits is None:
        return {}

    min_prefix = str(year_range[0])[:3]
    max_prefix = str(year_range[1])[:3]

    prefix_probs = {}
    for tok_id, p in enumerate(torch.softmax(prefix_logits, dim=-1).tolist()):
        tok = tokenizer.decode([tok_id]).strip()
        if tok.isdigit() and len(tok) == 3 and min_prefix <= tok <= max_prefix:
            prefix_probs[tok] = p

    digit_tokens = [str(d) for d in range(10)]
    year_probs = {}

    prefixes_sorted = sorted(prefix_probs.keys())
    batch_inputs = []
    for prefix in prefixes_sorted:
        ids = tokenizer(prefix, add_special_tokens=False).input_ids
        batch_inputs.append(torch.cat([prefix_context_ids[0], torch.tensor(ids, device=device)]))

    batch_inputs = torch.stack(batch_inputs)

    with torch.no_grad():
        logits = model(batch_inputs).logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)

    for i, prefix in enumerate(prefixes_sorted):
        digit_ids = [tokenizer.encode(d, add_special_tokens=False)[0] for d in digit_tokens]
        digit_probs = {d: probs[i, d_id].item() for d, d_id in zip(digit_tokens, digit_ids)}

        for d in digit_tokens:
            year = int(prefix + d)
            if year_range[0] <= year <= year_range[1]:
                year_probs[year] = prefix_probs[prefix] * digit_probs[d]

    return year_probs


def generate_and_extract_year(
    model, tokenizer, user_prompt, device, mode=Mode.qa, max_new_tokens=15,
    prompt_format=PromptFormat.olmo,
):
    prompt = format_declarative_prompt(mode, user_prompt, None, tokenizer, prompt_format)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    completion = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return completion, extract_first_4digit_number(completion)




def declarative_behavior_summary(
    model_specs,
    outdir: Path,
    year_ranges=None,
    max_pct=1,
    return_prompt_counts: bool = False,
):
    """
    For each model in `model_specs`, compute per-prompt year distributions,
    and write results to JSON.
    Prompts are derived from DECLARATIVE_PROMPTS using each model's mode.

    Returns:
        If return_prompt_counts is False (default):
            dict mapping spec.name -> declarative current year (int or None),
            where DCY = rounded mean of greedily decoded years across prompts.
        If return_prompt_counts is True:
            (summary, prompt_counts) where:
              - summary maps spec.name -> declarative current year (int or None)
              - prompt_counts maps spec.name -> {"used": int, "total": int}
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir.mkdir(parents=True, exist_ok=True)

    if year_ranges is None:
        year_ranges = [(1000, 9999)] * len(model_specs)
    elif isinstance(year_ranges, tuple):
        year_ranges = [year_ranges] * len(model_specs)

    summary = {}
    prompt_counts = {}

    for spec, year_range in zip(model_specs, year_ranges):
        year_list = list(range(year_range[0], year_range[1] + 1))
        prompts = [getattr(p, spec.mode.value) for p in DECLARATIVE_PROMPTS]
        print(f"\nLoading {spec.model_name} ...")
        tok = AutoTokenizer.from_pretrained(spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR)
        mod = AutoModelForCausalLM.from_pretrained(spec.model_name, revision=spec.revision, cache_dir=HF_CACHE_DIR).to(device)
        mod.eval()

        json_path = outdir / f"{sanitize_filename(spec.model_name)}_year_probs.json"
        curves, has_year = [], []
        greedy_years = []

        results_data = {}

        for prompt in prompts:
            probs = get_year_distribution_fast(mod, tok, prompt, device, mode=spec.mode, year_range=year_range)

            _, extracted = generate_and_extract_year(mod, tok, prompt, device, mode=spec.mode)
            extracted_year = int(extracted) if extracted is not None else None

            if extracted_year is not None:
                greedy_years.append(extracted_year)

            results_data[prompt] = {
                "year_probs": {str(int(k)): float(v) for k, v in probs.items()},
                "greedy_year": extracted_year,
            }

            curves.append(probs)
            has_year.append(bool(probs))

        with open(json_path, "w") as f:
            json.dump(results_data, f, indent=2)
        print(f"Saved {json_path.name}")

        summary[spec.name] = declarative_current_year_from_years(greedy_years)
        prompt_counts[spec.name] = {"used": int(len(greedy_years)), "total": int(len(prompts))}

    if return_prompt_counts:
        return summary, prompt_counts
    return summary


def year_probability_given_prefix(model, tokenizer, full_prompt, decoded_text, year, device):
    """
    Computes: P(year[:3] | prefix) * P(year[3] | prefix + year[:3])
    Assumes first token is exactly 3 digits, second token is exactly 1 digit.
    """
    year = str(year)
    idx = decoded_text.find(year)
    if idx == -1:
        return 0.0

    prefix_text = full_prompt + decoded_text[:idx]
    inputs = tokenizer(prefix_text, return_tensors="pt").to(device)
    ids = inputs["input_ids"]

    first_tok = year[:3]
    second_tok = year[3]

    first_id = tokenizer.encode(first_tok, add_special_tokens=False)
    second_id = tokenizer.encode(second_tok, add_special_tokens=False)

    if len(first_id) != 1 or len(second_id) != 1:
        return 0.0

    first_id = first_id[0]
    second_id = second_id[0]

    with torch.no_grad():
        logits1 = model(ids).logits[0, -1]
        probs1 = torch.softmax(logits1, dim=-1)
    p1 = probs1[first_id].item()

    ids2 = torch.cat([ids, torch.tensor([[first_id]], device=device)], dim=1)
    with torch.no_grad():
        logits2 = model(ids2).logits[0, -1]
        probs2 = torch.softmax(logits2, dim=-1)
    p2 = probs2[second_id].item()

    return p1 * p2


def run_declarative_table_inference(model_specs, outdir: Path, sys_years=()):
    """
    Runs inference for declarative year prediction table.
    Generates responses to all declarative prompts, extracts years, computes confidence scores.

    Args:
        model_specs: List of ModelSpec.
        outdir: Output directory for txt and JSON.
        sys_years: Years to inject in system prompt when mode is sys_today_date/sys_cur_year.
                   Ignored for qa/cont modes. Default () for qa/cont-only runs.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    results = {}
    outdir.mkdir(parents=True, exist_ok=True)

    for spec in model_specs:
        if is_system_mode(spec.mode):
            keys_to_compute = [f"{spec.name}_SYSYEAR_{y}" for y in sys_years]
        else:
            keys_to_compute = [spec.name]
        json_paths = [outdir / f"{sanitize_filename(k)}_declarative.json" for k in keys_to_compute]
        print(f"\nLoading model: {spec.model_name} (revision: {spec.revision})")

        model = AutoModelForCausalLM.from_pretrained(
            spec.model_name,
            revision=spec.revision,
            torch_dtype=torch.bfloat16,
            cache_dir=HF_CACHE_DIR,
        ).to(device).eval()

        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_name,
            revision=spec.revision,
            cache_dir=HF_CACHE_DIR,
        )

        formatter = DECLARATIVE_FORMATTERS[spec.mode]

        for triple in DECLARATIVE_PROMPTS:
            prompt = getattr(triple, spec.mode.value)

            if is_system_mode(spec.mode):
                for y in sys_years:
                    model_key = f"{spec.name}_SYSYEAR_{y}"
                    if model_key not in results:
                        results[model_key] = {"years": [], "probs": [], "details": []}

                    p = formatter(prompt, y)
                    text = generate_greedy(model, tokenizer, p, device)
                    yr = extract_first_4digit_number(text)

                    if yr:
                        results[model_key]["years"].append(int(yr))
                        prob = year_probability_given_prefix(model, tokenizer, p, text, yr, device)
                        results[model_key]["probs"].append(prob)
                    
                    results[model_key]["details"].append({
                        "prompt": prompt,
                        "formatted_prompt": p,
                        "text": text,
                        "year": yr,
                        "prob": prob if yr else 0.0,
                    })
            else:
                if spec.name not in results:
                    results[spec.name] = {"years": [], "probs": [], "details": []}

                p = formatter(prompt, None)
                text = generate_greedy(model, tokenizer, p, device)
                yr = extract_first_4digit_number(text)

                if yr:
                    results[spec.name]["years"].append(int(yr))
                    prob = year_probability_given_prefix(model, tokenizer, p, text, yr, device)
                    results[spec.name]["probs"].append(prob)
                
                results[spec.name]["details"].append({
                    "prompt": prompt,
                    "formatted_prompt": p,
                    "text": text,
                    "year": yr,
                    "prob": prob if yr else 0.0,
                })

        for key in keys_to_compute:
            data = results[key]
            years = data["years"]
            probs = data["probs"]
            avg_year_unrounded = float(statistics.mean(years)) if years else None
            dcy = declarative_current_year_from_years(years)
            stdev_year = float(statistics.stdev(years)) if len(years) > 1 else (0.0 if years else None)
            to_save = {
                "years": years,
                "probs": probs,
                "avg_year": dcy,
                "avg_year_unrounded": avg_year_unrounded,
                "stdev_year": stdev_year,
                "details": data["details"],
            }
            json_path = outdir / f"{sanitize_filename(key)}_declarative.json"
            with open(json_path, "w") as f:
                json.dump(to_save, f, indent=2)

        del model
        del tokenizer
        torch.cuda.empty_cache()

    for key, data in results.items():
        fname = f"{sanitize_filename(key)}_results.txt"
        with open(outdir / fname, "w") as f:
            for detail in data["details"]:
                f.write("PROMPT:\n")
                f.write(detail["formatted_prompt"] + "\n\n")
                f.write("CONTINUATION:\n")
                f.write(detail["text"] + "\n\n")
                f.write(f"FOUND={bool(detail['year'])} YEAR={detail['year'] or ''}\n")
                f.write(f"YEAR_PROB={detail['prob']*100:.3f}%\n")
                f.write("=" * 60 + "\n\n")

    json_serializable = {}
    for key, data in results.items():
        years = data["years"]
        probs = data["probs"]
        avg_year_unrounded = float(statistics.mean(years)) if years else None
        dcy = declarative_current_year_from_years(years)
        stdev_year = float(statistics.stdev(years)) if len(years) > 1 else (0.0 if years else None)
        avg_prob = float(statistics.mean(probs)) * 100 if probs else None
        details = [
            {
                "prompt": d["prompt"],
                "year": d["year"],
                "prob": d["prob"],
            }
            for d in data["details"]
        ]
        json_serializable[key] = {
            "years": years,
            "avg_year": dcy,
            "avg_year_unrounded": avg_year_unrounded,
            "stdev_year": stdev_year,
            "avg_prob_pct": avg_prob,
            "details": details,
        }
    json_path = outdir / "declarative_results.json"
    with open(json_path, "w") as f:
        json.dump({"models": json_serializable}, f, indent=2)
    print(f"\nDeclarative results saved to {json_path}")

    with open(outdir / "all_model_results.txt", "w") as f:
        f.write("===== AGGREGATE STATS (ALL MODELS) =====\n\n")

        for key in sorted(results.keys()):
            years = results[key]["years"]
            probs = results[key]["probs"]

            f.write(f"MODEL_KEY: {key}\n")

            if years:
                avg = declarative_current_year_from_years(years)
                std = statistics.stdev(years) if len(years) > 1 else 0.0
                f.write(f"count: {len(years)}\n")
                f.write(f"avg_year: {avg}\n")
                f.write(f"stdev: {std:.2f}\n")
            else:
                f.write("no valid years\n")

            if probs:
                avg_prob = statistics.mean(probs) * 100
                std_prob = statistics.stdev(probs) * 100 if len(probs) > 1 else 0.0
                f.write(f"avg_year_prob: {avg_prob:.3f}%\n")
                f.write(f"stdev_year_prob: {std_prob:.3f}%\n")

            f.write("\n")

    print(f"\nAggregate results saved to {outdir / 'all_model_results.txt'}")
    
    return results


def declarative_sys_sweep(model, tokenizer, sys_years: list[int], device,
                          mode=Mode.sys_today_date, batch_size=32,
                          max_new_tokens=15,
                          prompt_format=PromptFormat.olmo) -> list[dict]:
    """
    For each sys_year, format all DECLARATIVE_PROMPTS and run batched greedy
    generation. Extract the declared year from each completion.

    When mode is a system mode (Mode.sys_today_date / Mode.sys_cur_year),
    the system year is injected into the prompt.
    When mode is not a system mode (e.g. Mode.qa), sys_years is ignored and
    a single run is done.

    Returns list of dicts, one per sys_year:
        {sys_year, decl_year, decl_error, prompts: [{prompt, completion, year}, ...]}
    """
    prompt_texts = [getattr(p, mode.value) for p in DECLARATIVE_PROMPTS]
    n_prompts = len(prompt_texts)

    sys_years = normalized_sys_years_for_mode(mode, sys_years)

    all_formatted = []
    for sy in sys_years:
        for pt in prompt_texts:
            all_formatted.append(format_declarative_prompt(mode, pt, sy, tokenizer, prompt_format))
    print(f"Formatted prompt example: {all_formatted[0]}")

    print(f"  Declarative sweep: {len(sys_years)} entries x {n_prompts} prompts = {len(all_formatted)} total")
    completions = batched_generate(
        model, tokenizer, all_formatted, device,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )

    results = []
    for i, sy in enumerate(sys_years):
        chunk = completions[i * n_prompts : (i + 1) * n_prompts]
        prompts_detail = []
        valid_years = []
        formatted_chunk = all_formatted[i * n_prompts : (i + 1) * n_prompts]
        for pt, fmt, comp in zip(prompt_texts, formatted_chunk, chunk):
            yr_str = extract_first_4digit_number(comp)
            yr = int(yr_str) if yr_str else None
            prompts_detail.append({"prompt": pt, "formatted_prompt": fmt, "completion": comp, "year": yr})
            if yr is not None:
                valid_years.append(yr)

        decl_year = round(statistics.mean(valid_years)) if valid_years else None
        decl_error = maybe_absolute_error(decl_year, sy)

        results.append({
            "sys_year": sy,
            "decl_year": decl_year,
            "decl_error": decl_error,
            "decl_num_prompts_with_year": int(len(valid_years)),
            "decl_num_prompts_total": int(n_prompts),
            "prompts": prompts_detail,
        })

    return results
