#!/usr/bin/env python3
"""
Comprehensive Multi-Model Ollama LLM Performance Benchmark Tool
Benchmarking: llama3.2:1b, qwen2.5:1.5b, gemma2:2b, llama3.2:3b, qwen3.5:latest
Outputs results to the 'output/' directory.
"""

import argparse
import os
import json
import time
import urllib.request
import urllib.error
import statistics
import sys
from typing import Dict, List, Any, Optional

OLLAMA_HOST = "http://localhost:11434"
OUTPUT_DIR = "/home/julien/dev/local-llm/output"

PROMPTS = {
    "short": "Explain quantum computing in two sentences.",
    "medium": "Write a 3-paragraph summary of the history of artificial intelligence from Turing to modern transformers.",
    "long": "Draft a comprehensive technical proposal for migrating a monolithic REST application to a microservices architecture using Docker, Kubernetes, and gRPC. Include sections on motivation, architecture diagram description, data migration strategy, service discovery, and fallback resilience."
}

def get_installed_models() -> List[Dict[str, Any]]:
    url = f"{OLLAMA_HOST}/api/tags"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            return data.get("models", [])
    except Exception as e:
        print(f"[-] Failed to fetch models from Ollama API: {e}", flush=True)
        sys.exit(1)

def run_stream_benchmark(prompt: str, model: str, think: Optional[bool] = None) -> Dict[str, Any]:
    url = f"{OLLAMA_HOST}/api/generate"
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.7
        }
    }
    if think is not None:
        payload["think"] = think
    data_bytes = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data_bytes, headers={'Content-Type': 'application/json'})

    start_time = time.perf_counter()
    first_token_time = None
    first_response_time = None

    full_response = ""
    full_thinking = ""
    last_eval_metrics = {}

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if not line:
                    continue
                chunk_time = time.perf_counter()
                chunk_data = json.loads(line.decode('utf-8'))

                thinking = chunk_data.get("thinking", "")
                content = chunk_data.get("response", "")

                if (thinking or content) and first_token_time is None:
                    first_token_time = chunk_time
                if content and first_response_time is None:
                    first_response_time = chunk_time

                if thinking:
                    full_thinking += thinking
                if content:
                    full_response += content

                if chunk_data.get("done", False):
                    last_eval_metrics = chunk_data
                    break
    except Exception as e:
        print(f"    [-] Error executing generation for {model}: {e}", flush=True)

    end_time = time.perf_counter()
    ttft_sec = (first_token_time - start_time) if first_token_time else (end_time - start_time)
    first_resp_sec = (first_response_time - start_time) if first_response_time else (end_time - start_time)
    total_sec = end_time - start_time

    prompt_eval_count = last_eval_metrics.get("prompt_eval_count", 0)
    prompt_eval_duration_ns = last_eval_metrics.get("prompt_eval_duration", 0)
    eval_count = last_eval_metrics.get("eval_count", 0)
    eval_duration_ns = last_eval_metrics.get("eval_duration", 0)

    prompt_eval_tps = (prompt_eval_count / (prompt_eval_duration_ns / 1e9)) if prompt_eval_duration_ns > 0 else 0.0
    eval_tps = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else 0.0

    return {
        "ttft_ms": ttft_sec * 1000.0,
        "first_response_ms": first_resp_sec * 1000.0,
        "total_sec": total_sec,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration_ms": prompt_eval_duration_ns / 1e6,
        "prompt_eval_tps": prompt_eval_tps,
        "eval_count": eval_count,
        "eval_duration_ms": eval_duration_ns / 1e6,
        "eval_tps": eval_tps,
        "thinking_len_char": len(full_thinking),
        "response_len_char": len(full_response)
    }

def main():
    parser = argparse.ArgumentParser(description="Ollama Multi-Model LLM Performance Benchmark Suite")
    parser.add_argument("--models", nargs="+", help="Specific model names to benchmark (defaults to all installed models)")
    parser.add_argument("--merge", action="store_true", help="Merge results into existing output/benchmark_summary.json")
    parser.add_argument("--think", choices=["default", "true", "false"], default="default", help="Override Ollama think parameter")
    parser.add_argument("--label-suffix", default="", help="Optional suffix appended to model label in summary/output filename")
    parser.add_argument("--runs", type=int, default=3, help="Number of runs per prompt (default: 3)")
    args = parser.parse_args()

    think_opt: Optional[bool] = None
    if args.think == "true":
        think_opt = True
    elif args.think == "false":
        think_opt = False

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    models_info = get_installed_models()
    if args.models:
        requested = set(args.models)
        models_info = [m for m in models_info if m["name"] in requested]
        missing = requested - {m["name"] for m in models_info}
        if missing:
            print(f"[-] Requested models not found in Ollama: {', '.join(sorted(missing))}", flush=True)
            sys.exit(1)

    model_names = [m["name"] for m in models_info]
    print("==================================================================", flush=True)
    print("       OLLAMA MULTI-MODEL BENCHMARK SUITE                         ", flush=True)
    print("==================================================================", flush=True)
    print(f"[+] Benchmarking {len(model_names)} model(s): {', '.join(model_names)} (think={args.think})\n", flush=True)

    summary_json_path = os.path.join(OUTPUT_DIR, "benchmark_summary.json")
    if args.merge and os.path.exists(summary_json_path):
        with open(summary_json_path, "r") as f:
            summary_data = json.load(f)
        summary_data["benchmark_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    else:
        summary_data = {
            "benchmark_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hardware": {
                "cpu": "AMD Ryzen 5 5600G with Radeon Graphics",
                "ram": "14 GiB DDR4",
                "os": "Linux"
            },
            "models": {}
        }

    runs_per_prompt = args.runs

    for model_meta in models_info:
        model = model_meta["name"]
        label = f"{model}{args.label_suffix}"
        details = model_meta.get("details", {})
        param_size = details.get("parameter_size", "N/A")
        quant = details.get("quantization_level", "N/A")

        print(f"\n==================================================", flush=True)
        print(f"🚀 BENCHMARKING MODEL: {label} ({param_size}, {quant})", flush=True)
        print(f"==================================================", flush=True)

        print(f"[+] Performing warm-up run for {label}...", flush=True)
        warmup = run_stream_benchmark("Hello", model, think=think_opt)
        print(f"    Warmup complete! TTFT: {warmup['ttft_ms']:.1f}ms, Eval speed: {warmup['eval_tps']:.2f} t/s", flush=True)

        model_results = {
            "model_name": label,
            "ollama_model": model,
            "think": args.think,
            "details": details,
            "size_bytes": model_meta.get("size", 0),
            "prompts": {}
        }

        for prompt_type, prompt_text in PROMPTS.items():
            print(f"\n  [>] Workload: {prompt_type.upper()} prompt ({runs_per_prompt} runs)...", flush=True)
            prompt_runs = []
            for i in range(1, runs_per_prompt + 1):
                res = run_stream_benchmark(prompt_text, model, think=think_opt)
                prompt_runs.append(res)
                print(
                    f"      Run {i}: TTFT={res['ttft_ms']:.1f}ms | FirstResp={res['first_response_ms']:.1f}ms | "
                    f"Output Tokens={res['eval_count']} | Eval Speed={res['eval_tps']:.2f} t/s | "
                    f"Prompt Speed={res['prompt_eval_tps']:.2f} t/s | Total={res['total_sec']:.2f}s",
                    flush=True
                )
                time.sleep(0.5)

            ttfts = [r['ttft_ms'] for r in prompt_runs]
            first_resps = [r['first_response_ms'] for r in prompt_runs]
            eval_tpss = [r['eval_tps'] for r in prompt_runs]
            prompt_tpss = [r['prompt_eval_tps'] for r in prompt_runs]
            totals = [r['total_sec'] for r in prompt_runs]
            eval_counts = [r['eval_count'] for r in prompt_runs]
            think_chars = [r['thinking_len_char'] for r in prompt_runs]

            model_results["prompts"][prompt_type] = {
                "ttft_ms_avg": round(statistics.mean(ttfts), 2),
                "ttft_ms_min": round(min(ttfts), 2),
                "ttft_ms_max": round(max(ttfts), 2),
                "first_response_ms_avg": round(statistics.mean(first_resps), 2),
                "eval_tps_avg": round(statistics.mean(eval_tpss), 2),
                "eval_tps_min": round(min(eval_tpss), 2),
                "eval_tps_max": round(max(eval_tpss), 2),
                "prompt_tps_avg": round(statistics.mean(prompt_tpss), 2),
                "total_sec_avg": round(statistics.mean(totals), 2),
                "eval_count_avg": round(statistics.mean(eval_counts), 1),
                "thinking_chars_avg": round(statistics.mean(think_chars), 1),
                "runs": prompt_runs
            }

        # Save individual model JSON
        safe_model_filename = label.replace(":", "_").replace(".", "_").replace(" ", "_").replace("(", "").replace(")", "").replace("=", "_") + ".json"
        model_json_path = os.path.join(OUTPUT_DIR, safe_model_filename)
        with open(model_json_path, "w") as f:
            json.dump(model_results, f, indent=2)
        print(f"[+] Saved model metrics to: {model_json_path}", flush=True)

        summary_data["models"][label] = {
            "parameter_size": param_size,
            "quantization": quant,
            "size_gb": round(model_meta.get("size", 0) / 1e9, 2),
            "prompts": {
                k: {
                    "ttft_ms_avg": v["ttft_ms_avg"],
                    "first_response_ms_avg": v["first_response_ms_avg"],
                    "eval_tps_avg": v["eval_tps_avg"],
                    "prompt_tps_avg": v["prompt_tps_avg"],
                    "total_sec_avg": v["total_sec_avg"],
                    "eval_count_avg": v["eval_count_avg"],
                    "thinking_chars_avg": v["thinking_chars_avg"]
                } for k, v in model_results["prompts"].items()
            }
        }

    # Save summary JSON
    with open(summary_json_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\n[+] Master Summary JSON saved to: {summary_json_path}", flush=True)

    # Generate Markdown Report
    generate_markdown_report(summary_data)

def generate_markdown_report(data: Dict[str, Any]):
    report_path = os.path.join(OUTPUT_DIR, "benchmark_report.md")
    
    md = []
    md.append("# 🏆 Comprehensive Ollama LLM Benchmark Report\n")
    md.append(f"**Date:** {data['benchmark_time']}  ")
    md.append(f"**Environment:** {data['hardware']['cpu']} | {data['hardware']['ram']}  \n")
    
    md.append("## 📊 Summary Performance Matrix\n")
    md.append("| Model | Params | Quant | Size (GB) | Short Eval Speed (t/s) | Medium Eval Speed (t/s) | Long Eval Speed (t/s) | Avg TTFT (ms) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for model, info in data["models"].items():
        short_tps = info["prompts"]["short"]["eval_tps_avg"]
        med_tps = info["prompts"]["medium"]["eval_tps_avg"]
        long_tps = info["prompts"]["long"]["eval_tps_avg"]
        avg_ttft = round(statistics.mean([info["prompts"][p]["ttft_ms_avg"] for p in ["short", "medium", "long"]]), 1)
        
        md.append(f"| **{model}** | {info['parameter_size']} | {info['quantization']} | {info['size_gb']} GB | **{short_tps}** | **{med_tps}** | **{long_tps}** | **{avg_ttft} ms** |")

    md.append("\n---\n")
    md.append("## 🔍 Workload Breakdown\n")

    for p_type in ["short", "medium", "long"]:
        md.append(f"### ⚡ {p_type.capitalize()} Prompt Workload\n")
        md.append("| Model | TTFT (ms) | First Answer (ms) | Output Generation Speed (tokens/s) | Prompt Eval Speed (tokens/s) | Avg Gen Time (s) | Output Tokens |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for model, info in data["models"].items():
            p_data = info["prompts"][p_type]
            first_resp = p_data.get("first_response_ms_avg", p_data["ttft_ms_avg"])
            md.append(f"| **{model}** | {p_data['ttft_ms_avg']} ms | {first_resp} ms | **{p_data['eval_tps_avg']} t/s** | {p_data['prompt_tps_avg']} t/s | {p_data['total_sec_avg']} s | {p_data['eval_count_avg']} |")
        md.append("\n")

    md.append("---\n")
    md.append("## 🥇 Rankings & Analysis\n")
    
    # Sort models by medium prompt generation speed
    sorted_by_speed = sorted(data["models"].items(), key=lambda x: x[1]["prompts"]["medium"]["eval_tps_avg"], reverse=True)
    fastest_model = sorted_by_speed[0][0]
    fastest_tps = sorted_by_speed[0][1]["prompts"]["medium"]["eval_tps_avg"]
    
    sorted_by_ttft = sorted(data["models"].items(), key=lambda x: x[1]["prompts"]["short"]["ttft_ms_avg"])
    lowest_ttft_model = sorted_by_ttft[0][0]
    lowest_ttft_val = sorted_by_ttft[0][1]["prompts"]["short"]["ttft_ms_avg"]

    md.append(f"- 🚀 **Fastest Token Generation Rate (Medium Prompt)**: **{fastest_model}** at **{fastest_tps} tokens/sec**.")
    md.append(f"- ⏱️ **Lowest Initial Latency (Short Prompt TTFT)**: **{lowest_ttft_model}** at **{lowest_ttft_val} ms**.")
    md.append("- 🧠 **Thinking vs. Non-Thinking Latency**: Reasoning models (`gemma4:latest`, `qwen3.5:latest`) emit thinking tokens before the visible answer. `TTFT` measures time to first streamed token, while `First Answer` measures time to first visible response token (note: earlier `qwen3.5:latest` runs measured only visible response tokens as TTFT).")

    with open(report_path, "w") as f:
        f.write("\n".join(md) + "\n")
    
    print(f"[+] Markdown report saved to: {report_path}", flush=True)

if __name__ == "__main__":
    main()
