#!/usr/bin/env python3
"""
Comprehensive Pure llama.cpp Multi-Model Benchmark Suite
Runs both:
  1. Standardized `llama-bench` (pp512 / tg128, 3 repetitions) on all local GGUF models
  2. Real-world streaming prompt benchmark via `llama-server` (/v1/chat/completions)
     using the exact same short/medium/long prompts, with cache_prompt=False.

Outputs JSON metrics and a Markdown report to /home/julien/dev/local-llm/output_llamacpp/.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

LLAMA_BIN_DIR = "/home/julien/claude_workspace/llm-experiments/llama.cpp/build/bin"
LLAMA_BENCH = os.path.join(LLAMA_BIN_DIR, "llama-bench")
LLAMA_SERVER = os.path.join(LLAMA_BIN_DIR, "llama-server")
OUTPUT_DIR = "/home/julien/dev/local-llm/output_llamacpp"
SERVER_PORT = 18088
THREADS = 6  # Optimal physical core count for AMD Ryzen 5 5600G (6C/12T)

GEMMA4_DRAFT_MTP = (
    "/var/snap/ollama/common/models/blobs/"
    "sha256-05612e54110f8f68bade01dfcc546cdc6914d11dde0b650a65f263f0f87bbbd2"
)

MODELS: List[Dict[str, Any]] = [
    {
        "name": "qwen2.5:1.5b",
        "path": "/var/snap/ollama/common/models/blobs/sha256-183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4",
        "params": "1.5B",
        "quant": "Q4_K_M",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "llama3.2:1b",
        "path": "/var/snap/ollama/common/models/blobs/sha256-74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45",
        "params": "1.2B",
        "quant": "Q8_0",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "gemma2:2b",
        "path": "/var/snap/ollama/common/models/blobs/sha256-7462734796d67c40ecec2ca98eddf970e171dbb6b370e43fd633ee75b69abe1b",
        "params": "2.6B",
        "quant": "Q4_0",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "llama3.2:3b",
        "path": "/var/snap/ollama/common/models/blobs/sha256-dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff",
        "params": "3.2B",
        "quant": "Q4_K_M",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "qwen3.5:4b",
        "path": "/home/julien/claude_workspace/llm-experiments/models/Qwen3.5-4B-Q4_K_M.gguf",
        "params": "4.2B",
        "quant": "Q4_K_M",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "gemma2:9b",
        "path": "/var/snap/ollama/common/models/blobs/sha256-ff1d1fc78170d787ee1201778e2dd65ea211654ca5fb7d69b5a2e7b123a50373",
        "params": "9.2B",
        "quant": "Q4_0",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "gemma4:e4b",
        "path": "/var/snap/ollama/common/models/blobs/sha256-370c2879f17648d337b0ab4e208fdce348e24d1060064e93d7645daafd56d39c",
        "params": "7.5B (E4B)",
        "quant": "Q4_K_M",
        "run_bench": True,
        "server_args": ["--reasoning", "off"],
    },
    {
        "name": "gemma4:e4b (draft-mtp)",
        "path": "/var/snap/ollama/common/models/blobs/sha256-370c2879f17648d337b0ab4e208fdce348e24d1060064e93d7645daafd56d39c",
        "params": "7.5B (E4B)",
        "quant": "Q4_K_M + MTP",
        "run_bench": False,  # Same base weights as gemma4:e4b; MTP applies to server generation
        "server_args": [
            "--reasoning", "off",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "3",
            "--spec-draft-backend-sampling",
            "--spec-draft-model", GEMMA4_DRAFT_MTP,
        ],
    },
    {
        "name": "gemma4:e4b (draft-mtp + thinking)",
        "path": "/var/snap/ollama/common/models/blobs/sha256-370c2879f17648d337b0ab4e208fdce348e24d1060064e93d7645daafd56d39c",
        "params": "7.5B (E4B)",
        "quant": "Q4_K_M + MTP",
        "run_bench": False,
        "server_args": [
            "--reasoning", "on",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "3",
            "--spec-draft-backend-sampling",
            "--spec-draft-model", GEMMA4_DRAFT_MTP,
        ],
    },
]

PROMPTS: Dict[str, Dict[str, Any]] = {
    "short": {
        "text": "Explain quantum computing in two sentences.",
        "max_tokens": 160,
        "max_tokens_thinking": 768,
    },
    "medium": {
        "text": "Write a 3-paragraph summary of the history of artificial intelligence from Turing to modern transformers.",
        "max_tokens": 384,
        "max_tokens_thinking": 1024,
    },
    "long": {
        "text": "Draft a comprehensive technical proposal for migrating a monolithic REST application to a microservices architecture using Docker, Kubernetes, and gRPC. Include sections on motivation, architecture diagram description, data migration strategy, service discovery, and fallback resilience.",
        "max_tokens": 768,
        "max_tokens_thinking": 1536,
    },
}


def run_llama_bench(model_path: str, threads: int, reps: int) -> Dict[str, Any]:
    cmd = [
        LLAMA_BENCH,
        "-m", model_path,
        "-t", str(threads),
        "-p", "512",
        "-n", "128",
        "-r", str(reps),
        "-o", "json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {proc.stderr[-400:]}")
    rows = json.loads(proc.stdout)
    pp = next(r for r in rows if r["n_prompt"] > 0 and r["n_gen"] == 0)
    tg = next(r for r in rows if r["n_gen"] > 0 and r["n_prompt"] == 0)
    return {
        "model_type": pp.get("model_type", ""),
        "model_size_gb": round(pp.get("model_size", 0) / 1e9, 2),
        "model_n_params": pp.get("model_n_params", 0),
        "build_commit": pp.get("build_commit", ""),
        "cpu_info": pp.get("cpu_info", ""),
        "pp512_tps": round(pp["avg_ts"], 2),
        "pp512_stddev": round(pp["stddev_ts"], 2),
        "tg128_tps": round(tg["avg_ts"], 2),
        "tg128_stddev": round(tg["stddev_ts"], 2),
    }


def start_llama_server(model_path: str, extra_args: List[str], threads: int, port: int) -> subprocess.Popen:
    cmd = [
        LLAMA_SERVER,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "4096",
        "-t", str(threads),
        "--flash-attn", "auto",
        "--no-webui",
    ] + extra_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"llama-server exited prematurely ({proc.returncode}): {out[-600:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    raise TimeoutError("Timed out waiting for llama-server /health")


def stop_llama_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_chat_stream(prompt: str, max_tokens: int, port: int) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.7,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    first_any_t: Optional[float] = None
    first_resp_t: Optional[float] = None
    thinking_chars = 0
    response_chars = 0
    timings: Dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            chunk = json.loads(data_str)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                reasoning = delta.get("reasoning_content") or ""
                content = delta.get("content") or ""
                if (reasoning or content) and first_any_t is None:
                    first_any_t = now
                if content and first_resp_t is None:
                    first_resp_t = now
                thinking_chars += len(reasoning)
                response_chars += len(content)
            if "timings" in chunk and chunk["timings"]:
                timings = chunk["timings"]

    t_end = time.perf_counter()
    total_sec = t_end - t0
    ttft_ms = ((first_any_t - t0) if first_any_t else total_sec) * 1000.0
    first_resp_ms = ((first_resp_t - t0) if first_resp_t else total_sec) * 1000.0

    return {
        "ttft_ms": round(ttft_ms, 2),
        "first_response_ms": round(first_resp_ms, 2),
        "total_sec": round(total_sec, 2),
        "prompt_eval_count": timings.get("prompt_n", 0),
        "prompt_eval_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "eval_count": timings.get("predicted_n", 0),
        "eval_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "thinking_len_char": thinking_chars,
        "response_len_char": response_chars,
    }


def generate_markdown_report(summary: Dict[str, Any]) -> str:
    report_path = os.path.join(OUTPUT_DIR, "llamacpp_benchmark_report.md")
    md: List[str] = []
    md.append("# ⚡ Benchmark Complet LLM sur llama.cpp (CPU)\n")
    md.append(f"**Date :** {summary['benchmark_time']}  ")
    md.append(f"**Moteur :** `llama.cpp` (commit `{summary['llamacpp_commit']}`, `-t {summary['threads']}`, `--flash-attn auto`)  ")
    md.append(f"**Matériel :** {summary['hardware']['cpu']} | {summary['hardware']['ram']}  \n")

    md.append("## 1. Micro-benchmark standardisé (`llama-bench` : `pp512` & `tg128`)\n")
    md.append("Mesure pure sans surcharge HTTP ni variation de longueur de prompt (3 répétitions par test, 6 cœurs physiques).\n")
    md.append("| Modèle | Paramètres | Quant | Taille (GB) | Prompt Eval `pp512` (t/s) | Génération `tg128` (t/s) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    bench_rows = [
        (name, info)
        for name, info in summary["models"].items()
        if info.get("llama_bench")
    ]
    for name, info in sorted(bench_rows, key=lambda x: x[1]["llama_bench"]["tg128_tps"], reverse=True):
        b = info["llama_bench"]
        md.append(
            f"| **{name}** | {info['params']} | {info['quant']} | {info['size_gb']} GB | "
            f"**{b['pp512_tps']}** ± {b['pp512_stddev']} | **{b['tg128_tps']}** ± {b['tg128_stddev']} |"
        )

    md.append("\n---\n")
    md.append("## 2. Benchmark de bout en bout (`llama-server` : prompts Short / Medium / Long)\n")
    md.append("Requêtes streaming SSE via `/v1/chat/completions` (`temperature=0.7`, `cache_prompt=False`).\n")
    md.append("| Modèle | Params | Quant | Short (t/s) | Medium (t/s) | Long (t/s) | TTFT moyen (ms) | 1re réponse moy. (ms) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, info in summary["models"].items():
        p = info["prompts"]
        avg_ttft = round(statistics.mean([p[k]["ttft_ms_avg"] for k in ("short", "medium", "long")]), 1)
        avg_first = round(statistics.mean([p[k]["first_response_ms_avg"] for k in ("short", "medium", "long")]), 1)
        md.append(
            f"| **{name}** | {info['params']} | {info['quant']} | "
            f"**{p['short']['eval_tps_avg']}** | **{p['medium']['eval_tps_avg']}** | **{p['long']['eval_tps_avg']}** | "
            f"{avg_ttft} ms | {avg_first} ms |"
        )

    md.append("\n---\n")
    md.append("## 3. Détail par charge de travail (`llama-server`)\n")
    for p_type in ("short", "medium", "long"):
        md.append(f"### Prompt {p_type.capitalize()}\n")
        md.append("| Modèle | TTFT (ms) | 1re réponse (ms) | Vitesse génération (t/s) | Vitesse prompt (t/s) | Temps total (s) | Tokens générés |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, info in summary["models"].items():
            d = info["prompts"][p_type]
            md.append(
                f"| **{name}** | {d['ttft_ms_avg']} ms | {d['first_response_ms_avg']} ms | "
                f"**{d['eval_tps_avg']} t/s** | {d['prompt_tps_avg']} t/s | {d['total_sec_avg']} s | {d['eval_count_avg']} |"
            )
        md.append("")

    md.append("---\n")
    md.append("## 4. Notes techniques\n")
    md.append("- **`gemma4:26b` (17,07 GB)** exclu : dépasse les 14 GiB de RAM physique de la machine.")
    md.append("- **`qwen3.5:latest` (blob Ollama legacy)** exclu : métadonnée GGUF `qwen35.rope.dimension_sections` de longueur 3 non standard pour `llama.cpp` upstream (qui attend 4) ; remplacé par **`qwen3.5:4b`** (`Qwen3.5-4B-Q4_K_M.gguf`) présent localement.")
    md.append("- **`gemma4:e4b (draft-mtp)`** : utilise le modèle brouillon MTP de 98 Mo embarqué avec Gemma 4 E4B (`--spec-type draft-mtp --spec-draft-n-max 3`), accélérant nettement le décodage CPU.")

    with open(report_path, "w") as f:
        f.write("\n".join(md) + "\n")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure llama.cpp Multi-Model Benchmark Suite")
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--bench-reps", type=int, default=3)
    parser.add_argument("--server-runs", type=int, default=2)
    parser.add_argument("--models", nargs="+", help="Subset of model names to run")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    selected = MODELS
    if args.models:
        wanted = set(args.models)
        selected = [m for m in MODELS if m["name"] in wanted]
        if not selected:
            print(f"[-] No matching models for {args.models}", flush=True)
            sys.exit(1)

    summary: Dict[str, Any] = {
        "benchmark_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "llama.cpp",
        "llamacpp_commit": "4413a19",
        "threads": args.threads,
        "hardware": {
            "cpu": "AMD Ryzen 5 5600G with Radeon Graphics",
            "ram": "14 GiB DDR4",
            "os": "Linux",
        },
        "models": {},
    }

    print("==================================================================", flush=True)
    print("         PURE LLAMA.CPP MULTI-MODEL BENCHMARK SUITE               ", flush=True)
    print("==================================================================", flush=True)

    for m in selected:
        name = m["name"]
        path = m["path"]
        if not os.path.exists(path):
            print(f"[-] Skipping {name}: file not found at {path}", flush=True)
            continue

        size_gb = round(os.path.getsize(path) / 1e9, 2)
        print(f"\n==================================================", flush=True)
        print(f"🚀 MODEL: {name} ({m['params']}, {m['quant']}, {size_gb} GB)", flush=True)
        print(f"==================================================", flush=True)

        bench_metrics = None
        if m.get("run_bench", True):
            print(f"[1/2] Running llama-bench (pp512 / tg128, {args.bench_reps} reps, -t {args.threads})...", flush=True)
            bench_metrics = run_llama_bench(path, args.threads, args.bench_reps)
            summary["llamacpp_commit"] = bench_metrics.get("build_commit") or summary["llamacpp_commit"]
            print(
                f"      pp512 = {bench_metrics['pp512_tps']} ± {bench_metrics['pp512_stddev']} t/s | "
                f"tg128 = {bench_metrics['tg128_tps']} ± {bench_metrics['tg128_stddev']} t/s",
                flush=True,
            )

        print(f"[2/2] Starting llama-server for prompt benchmarks...", flush=True)
        proc = start_llama_server(path, m.get("server_args", []), args.threads, SERVER_PORT)
        is_thinking = "--reasoning" in m.get("server_args", []) and "on" in m.get("server_args", [])
        prompt_summary: Dict[str, Any] = {}
        try:
            warmup = run_chat_stream("Hello", 32, SERVER_PORT)
            print(
                f"      Warmup OK: TTFT={warmup['ttft_ms']}ms | Eval={warmup['eval_tps']} t/s",
                flush=True,
            )
            for p_type, p_cfg in PROMPTS.items():
                max_tok = p_cfg["max_tokens_thinking"] if is_thinking else p_cfg["max_tokens"]
                runs = []
                print(f"  [>] Prompt '{p_type.upper()}' ({args.server_runs} runs, max_tokens={max_tok})...", flush=True)
                for i in range(1, args.server_runs + 1):
                    res = run_chat_stream(p_cfg["text"], max_tok, SERVER_PORT)
                    runs.append(res)
                    extra = ""
                    if res["draft_n"] > 0:
                        acc = 100.0 * res["draft_n_accepted"] / res["draft_n"]
                        extra = f" | DraftAcc={acc:.0f}%"
                    print(
                        f"      Run {i}: TTFT={res['ttft_ms']}ms | FirstResp={res['first_response_ms']}ms | "
                        f"Eval={res['eval_tps']} t/s | Prompt={res['prompt_eval_tps']} t/s | "
                        f"Tokens={res['eval_count']} | Total={res['total_sec']}s{extra}",
                        flush=True,
                    )
                    time.sleep(0.3)

                prompt_summary[p_type] = {
                    "ttft_ms_avg": round(statistics.mean([r["ttft_ms"] for r in runs]), 2),
                    "first_response_ms_avg": round(statistics.mean([r["first_response_ms"] for r in runs]), 2),
                    "eval_tps_avg": round(statistics.mean([r["eval_tps"] for r in runs]), 2),
                    "prompt_tps_avg": round(statistics.mean([r["prompt_eval_tps"] for r in runs]), 2),
                    "total_sec_avg": round(statistics.mean([r["total_sec"] for r in runs]), 2),
                    "eval_count_avg": round(statistics.mean([r["eval_count"] for r in runs]), 1),
                    "runs": runs,
                }
        finally:
            stop_llama_server(proc)
            time.sleep(0.5)

        safe_name = (
            name.replace(":", "_")
            .replace(".", "_")
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("+", "plus")
        )
        per_model_path = os.path.join(OUTPUT_DIR, f"{safe_name}.json")
        model_entry = {
            "model_name": name,
            "path": path,
            "params": m["params"],
            "quant": m["quant"],
            "size_gb": size_gb,
            "llama_bench": bench_metrics,
            "prompts": prompt_summary,
        }
        with open(per_model_path, "w") as f:
            json.dump(model_entry, f, indent=2)

        summary["models"][name] = {
            "params": m["params"],
            "quant": m["quant"],
            "size_gb": size_gb,
            "llama_bench": bench_metrics,
            "prompts": {
                k: {kk: vv for kk, vv in v.items() if kk != "runs"}
                for k, v in prompt_summary.items()
            },
        }
        # Flush incremental summary after each model
        with open(os.path.join(OUTPUT_DIR, "llamacpp_benchmark_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        generate_markdown_report(summary)

    report_path = generate_markdown_report(summary)
    print(f"\n[+] All llama.cpp benchmarks finished! Report saved to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
