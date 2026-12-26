#!/usr/bin/env python3
"""
Ollama Qwen LLM Performance Benchmark Tool
Measures TTFT (Time To First Token), Tokens Per Second (eval t/s), Prompt Eval Speed,
Latency, and memory/throughput metrics.
"""

import json
import time
import urllib.request
import urllib.error
import statistics
import sys
from typing import Dict, List, Any

OLLAMA_HOST = "http://localhost:11434"
MODEL_NAME = "qwen3.5:latest"

PROMPTS = {
    "short": "Explain quantum computing in two sentences.",
    "medium": "Write a 3-paragraph summary of the history of artificial intelligence from Turing to modern transformers.",
    "long": "Draft a comprehensive technical proposal for migrating a monolithic REST application to a microservices architecture using Docker, Kubernetes, and gRPC. Include sections on motivation, architecture diagram description, data migration strategy, service discovery, and fallback resilience."
}

def check_ollama_status() -> Dict[str, Any]:
    url = f"{OLLAMA_HOST}/api/tags"
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            return data
    except urllib.error.URLError as e:
        print(f"[-] Error connecting to Ollama at {OLLAMA_HOST}: {e}")
        sys.exit(1)

def run_generate_stream(prompt: str, model: str = MODEL_NAME) -> Dict[str, Any]:
    url = f"{OLLAMA_HOST}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.7,
        }
    }
    data_bytes = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data_bytes, headers={'Content-Type': 'application/json'})

    start_time = time.perf_counter()
    first_token_time = None
    token_times = []

    full_response = ""
    last_eval_metrics = {}

    with urllib.request.urlopen(req) as resp:
        for line in resp:
            if not line:
                continue
            chunk_time = time.perf_counter()
            chunk_data = json.loads(line.decode('utf-8'))
            
            content = chunk_data.get("response", "")
            if content and first_token_time is None:
                first_token_time = chunk_time
            
            if content:
                token_times.append(chunk_time)
                full_response += content

            if chunk_data.get("done", False):
                last_eval_metrics = chunk_data
                break

    end_time = time.perf_counter()
    ttft_sec = (first_token_time - start_time) if first_token_time else 0.0
    total_sec = end_time - start_time

    prompt_eval_count = last_eval_metrics.get("prompt_eval_count", 0)
    prompt_eval_duration_ns = last_eval_metrics.get("prompt_eval_duration", 0)
    eval_count = last_eval_metrics.get("eval_count", 0)
    eval_duration_ns = last_eval_metrics.get("eval_duration", 0)

    prompt_eval_tps = (prompt_eval_count / (prompt_eval_duration_ns / 1e9)) if prompt_eval_duration_ns > 0 else 0.0
    eval_tps = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else 0.0

    return {
        "ttft_ms": ttft_sec * 1000.0,
        "total_sec": total_sec,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration_ms": prompt_eval_duration_ns / 1e6,
        "prompt_eval_tps": prompt_eval_tps,
        "eval_count": eval_count,
        "eval_duration_ms": eval_duration_ns / 1e6,
        "eval_tps": eval_tps,
        "response_len_char": len(full_response),
        "last_metrics": last_eval_metrics
    }

def main():
    print("==================================================")
    print("         OLLAMA QWEN LLM BENCHMARK SUITE          ")
    print("==================================================")

    tags = check_ollama_status()
    models = [m['name'] for m in tags.get('models', [])]
    print(f"[+] Ollama server active. Available models: {', '.join(models)}")
    
    selected_model = MODEL_NAME
    if selected_model not in models:
        print(f"[!] Warning: {selected_model} not found in model tags. Available: {models}")
        if models:
            selected_model = models[0]
            print(f"[+] Fallback to using {selected_model}")
        else:
            sys.exit(1)

    print(f"[+] Selected model: {selected_model}")
    print("[+] Performing initial warm-up run...")
    warmup_res = run_generate_stream("Hello", selected_model)
    print(f"    Warmup complete (load time/latency: {warmup_res['total_sec']:.2f}s, eval t/s: {warmup_res['eval_tps']:.2f})")

    results = {}
    runs_per_prompt = 3

    for prompt_type, prompt_text in PROMPTS.items():
        print(f"\n[>] Benchmarking '{prompt_type.upper()}' prompt ({runs_per_prompt} iterations)...")
        print(f"    Prompt sample: \"{prompt_text[:60]}...\"")
        
        prompt_runs = []
        for i in range(1, runs_per_prompt + 1):
            res = run_generate_stream(prompt_text, selected_model)
            prompt_runs.append(res)
            print(f"    Run {i}: TTFT={res['ttft_ms']:.1f}ms | Output Tokens={res['eval_count']} | Eval Speed={res['eval_tps']:.2f} t/s | Prompt Eval={res['prompt_eval_tps']:.2f} t/s")
            time.sleep(1)  # small pause between runs

        # Aggregate metrics
        ttfts = [r['ttft_ms'] for r in prompt_runs]
        eval_tpss = [r['eval_tps'] for r in prompt_runs]
        prompt_tpss = [r['prompt_eval_tps'] for r in prompt_runs]
        totals = [r['total_sec'] for r in prompt_runs]
        eval_counts = [r['eval_count'] for r in prompt_runs]

        results[prompt_type] = {
            "prompt_text": prompt_text,
            "ttft_ms_avg": statistics.mean(ttfts),
            "ttft_ms_min": min(ttfts),
            "ttft_ms_max": max(ttfts),
            "eval_tps_avg": statistics.mean(eval_tpss),
            "eval_tps_min": min(eval_tpss),
            "eval_tps_max": max(eval_tpss),
            "prompt_tps_avg": statistics.mean(prompt_tpss),
            "total_sec_avg": statistics.mean(totals),
            "eval_count_avg": statistics.mean(eval_counts),
            "raw_runs": prompt_runs
        }

    # Save benchmark metrics to JSON file
    output_json = "/home/julien/dev/local-llm/benchmark_results.json"
    with open(output_json, "w") as f:
        json.dump({
            "timestamp": time.time(),
            "model": selected_model,
            "results": results
        }, f, indent=2)
        f.flush()

    print("\n==================================================", flush=True)
    print("               BENCHMARK SUMMARY                  ", flush=True)
    print("==================================================", flush=True)
    print(f"Model: {selected_model}\n", flush=True)
    print(f"{'Prompt Type':<12} | {'TTFT (ms)':<10} | {'Eval Speed (t/s)':<16} | {'Prompt Eval (t/s)':<18} | {'Avg Gen Time (s)':<16}", flush=True)
    print("-" * 82, flush=True)
    for p_type, data in results.items():
        print(f"{p_type.capitalize():<12} | {data['ttft_ms_avg']:<10.1f} | {data['eval_tps_avg']:<16.2f} | {data['prompt_tps_avg']:<18.2f} | {data['total_sec_avg']:<16.2f}", flush=True)
    print("-" * 82, flush=True)
    print(f"[+] Full JSON results saved to: {output_json}", flush=True)

if __name__ == "__main__":
    main()
