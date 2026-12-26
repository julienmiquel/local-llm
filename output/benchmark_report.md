# 🏆 Comprehensive Ollama LLM Benchmark Report

**Date:** 2026-12-11 17:32:55  
**Environment:** AMD Ryzen 5 5600G with Radeon Graphics | 14 GiB DDR4  

## 📊 Summary Performance Matrix

| Model | Params | Quant | Size (GB) | Short Eval Speed (t/s) | Medium Eval Speed (t/s) | Long Eval Speed (t/s) | Avg TTFT (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 1.5B | Q4_K_M | 0.99 GB | **12.89** | **1.96** | **1.66** | **25721.6 ms** |
| **gemma2:2b** | 2.6B | Q4_0 | 1.63 GB | **2.86** | **6.18** | **8.33** | **31955.3 ms** |
| **llama3.2:3b** | 3.2B | Q4_K_M | 2.02 GB | **8.76** | **7.14** | **4.69** | **926.9 ms** |
| **llama3.2:1b** | 1.2B | Q8_0 | 1.32 GB | **9.17** | **11.52** | **10.56** | **1029.0 ms** |
| **qwen3.5:latest** | 9.7B | Q4_K_M | 6.59 GB | **5.63** | **5.6** | **5.36** | **566854.1 ms** |
| **gemma4:latest** | 7.5B | Q4_K_M | 6.58 GB | **17.61** | **14.29** | **14.94** | **420.5 ms** |
| **gemma4:latest (no-think)** | 7.5B | Q4_K_M | 6.58 GB | **14.21** | **13.58** | **14.24** | **268.5 ms** |

---

## 🔍 Workload Breakdown

### ⚡ Short Prompt Workload

| Model | TTFT (ms) | First Answer (ms) | Output Generation Speed (tokens/s) | Prompt Eval Speed (tokens/s) | Avg Gen Time (s) | Output Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 40291.83 ms | 40291.83 ms | **12.89 t/s** | 501.99 t/s | 43.22 s | 36.3 |
| **gemma2:2b** | 93164.78 ms | 93164.78 ms | **2.86 t/s** | 8.19 t/s | 106.61 s | 14.7 |
| **llama3.2:3b** | 560.36 ms | 560.36 ms | **8.76 t/s** | 193.43 t/s | 10.63 s | 87 |
| **llama3.2:1b** | 1600.95 ms | 1600.95 ms | **9.17 t/s** | 189.51 t/s | 10.7 s | 81.3 |
| **qwen3.5:latest** | 500469.42 ms | 500469.42 ms | **5.63 t/s** | 42.65 t/s | 510.76 s | 1320.3 |
| **gemma4:latest** | 366.77 ms | 20053.56 ms | **17.61 t/s** | 113.61 t/s | 24.41 s | 424.7 |
| **gemma4:latest (no-think)** | 233.17 ms | 233.17 ms | **14.21 t/s** | 77.37 t/s | 4.11 s | 55 |


### ⚡ Medium Prompt Workload

| Model | TTFT (ms) | First Answer (ms) | Output Generation Speed (tokens/s) | Prompt Eval Speed (tokens/s) | Avg Gen Time (s) | Output Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 35044.86 ms | 35044.86 ms | **1.96 t/s** | 91.44 t/s | 249.95 s | 421.3 |
| **gemma2:2b** | 1653.11 ms | 1653.11 ms | **6.18 t/s** | 63.31 t/s | 31.42 s | 275.7 |
| **llama3.2:3b** | 783.89 ms | 783.89 ms | **7.14 t/s** | 174.5 t/s | 65.41 s | 460.3 |
| **llama3.2:1b** | 651.92 ms | 651.92 ms | **11.52 t/s** | 373.31 t/s | 39.06 s | 442 |
| **qwen3.5:latest** | 756607.95 ms | 756607.95 ms | **5.6 t/s** | 60.66 t/s | 829.45 s | 1569.7 |
| **gemma4:latest** | 406.58 ms | 33413.71 ms | **14.29 t/s** | 164.15 t/s | 70.21 s | 1006.3 |
| **gemma4:latest (no-think)** | 249.38 ms | 249.38 ms | **13.58 t/s** | 130.06 t/s | 32.55 s | 438 |


### ⚡ Long Prompt Workload

| Model | TTFT (ms) | First Answer (ms) | Output Generation Speed (tokens/s) | Prompt Eval Speed (tokens/s) | Avg Gen Time (s) | Output Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 1828.24 ms | 1828.24 ms | **1.66 t/s** | 74.93 t/s | 344.76 s | 560 |
| **gemma2:2b** | 1048.09 ms | 1048.09 ms | **8.33 t/s** | 152.23 t/s | 126.92 s | 1047.7 |
| **llama3.2:3b** | 1436.42 ms | 1436.42 ms | **4.69 t/s** | 126.59 t/s | 1582.15 s | 885.7 |
| **llama3.2:1b** | 834.15 ms | 834.15 ms | **10.56 t/s** | 560.77 t/s | 92.42 s | 963.3 |
| **qwen3.5:latest** | 443485.06 ms | 443485.06 ms | **5.36 t/s** | 243.41 t/s | 915.25 s | 3632.7 |
| **gemma4:latest** | 488.26 ms | 23027.96 ms | **14.94 t/s** | 266.71 t/s | 165.62 s | 2465 |
| **gemma4:latest (no-think)** | 323.09 ms | 323.09 ms | **14.24 t/s** | 239.82 t/s | 170.0 s | 2416.7 |


---

## 🥇 Rankings & Analysis

- 🚀 **Fastest Token Generation Rate (Medium Prompt)**: **gemma4:latest** at **14.29 tokens/sec**.
- ⏱️ **Lowest Initial Latency (Short Prompt TTFT)**: **gemma4:latest (no-think)** at **233.17 ms**.
- 🧠 **Thinking vs. Non-Thinking Latency**: Reasoning models (`gemma4:latest`, `qwen3.5:latest`) emit thinking tokens before the visible answer. `TTFT` measures time to first streamed token, while `First Answer` measures time to first visible response token (note: earlier `qwen3.5:latest` runs measured only visible response tokens as TTFT).
