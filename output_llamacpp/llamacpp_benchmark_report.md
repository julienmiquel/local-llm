# ⚡ Benchmark Complet LLM sur llama.cpp (CPU)

**Date :** 2026-12-11 17:49:23  
**Moteur :** `llama.cpp` (commit `4413a19`, `-t 6`, `--flash-attn auto`)  
**Matériel :** AMD Ryzen 5 5600G with Radeon Graphics | 14 GiB DDR4  

## 1. Micro-benchmark standardisé (`llama-bench` : `pp512` & `tg128`)

Mesure pure sans surcharge HTTP ni variation de longueur de prompt (3 répétitions par test, 6 cœurs physiques).

| Modèle | Paramètres | Quant | Taille (GB) | Prompt Eval `pp512` (t/s) | Génération `tg128` (t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 1.5B | Q4_K_M | 0.99 GB | **237.79** ± 0.81 | **28.59** ± 0.77 |
| **llama3.2:1b** | 1.2B | Q8_0 | 1.32 GB | **246.09** ± 2.08 | **22.15** ± 0.57 |
| **gemma2:2b** | 2.6B | Q4_0 | 1.63 GB | **142.95** ± 0.56 | **17.21** ± 0.0 |
| **llama3.2:3b** | 3.2B | Q4_K_M | 2.02 GB | **114.56** ± 0.24 | **14.55** ± 0.02 |
| **qwen3.5:4b** | 4.2B | Q4_K_M | 2.74 GB | **81.03** ± 0.44 | **9.37** ± 0.19 |
| **gemma4:e4b** | 7.5B (E4B) | Q4_K_M | 5.49 GB | **76.52** ± 0.12 | **9.07** ± 0.01 |
| **gemma2:9b** | 9.2B | Q4_0 | 5.44 GB | **35.02** ± 0.21 | **5.32** ± 0.01 |

---

## 2. Benchmark de bout en bout (`llama-server` : prompts Short / Medium / Long)

Requêtes streaming SSE via `/v1/chat/completions` (`temperature=0.7`, `cache_prompt=False`).

| Modèle | Params | Quant | Short (t/s) | Medium (t/s) | Long (t/s) | TTFT moyen (ms) | 1re réponse moy. (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 1.5B | Q4_K_M | **29.18** | **28.34** | **27.62** | 257.1 ms | 257.1 ms |
| **llama3.2:1b** | 1.2B | Q8_0 | **22.41** | **21.97** | **21.59** | 264.9 ms | 264.9 ms |
| **gemma2:2b** | 2.6B | Q4_0 | **16.73** | **16.3** | **16.02** | 318.8 ms | 318.8 ms |
| **llama3.2:3b** | 3.2B | Q4_K_M | **14.4** | **13.97** | **13.59** | 582.9 ms | 582.9 ms |
| **qwen3.5:4b** | 4.2B | Q4_K_M | **9.39** | **9.36** | **9.22** | 710.6 ms | 710.6 ms |
| **gemma2:9b** | 9.2B | Q4_0 | **5.32** | **5.17** | **5.06** | 1258.0 ms | 1258.0 ms |
| **gemma4:e4b** | 7.5B (E4B) | Q4_K_M | **8.57** | **8.71** | **8.75** | 672.9 ms | 672.9 ms |
| **gemma4:e4b (draft-mtp)** | 7.5B (E4B) | Q4_K_M + MTP | **15.86** | **13.36** | **15.94** | 680.8 ms | 680.8 ms |
| **gemma4:e4b (draft-mtp + thinking)** | 7.5B (E4B) | Q4_K_M + MTP | **17.23** | **14.69** | **15.52** | 953.2 ms | 14554.7 ms |

---

## 3. Détail par charge de travail (`llama-server`)

### Prompt Short

| Modèle | TTFT (ms) | 1re réponse (ms) | Vitesse génération (t/s) | Vitesse prompt (t/s) | Temps total (s) | Tokens générés |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 179.81 ms | 179.81 ms | **29.18 t/s** | 208.47 t/s | 1.36 s | 35.5 |
| **llama3.2:1b** | 198.61 ms | 198.61 ms | **22.41 t/s** | 218.39 t/s | 3.68 s | 79 |
| **gemma2:2b** | 206.19 ms | 206.19 ms | **16.73 t/s** | 79.5 t/s | 3.7 s | 59.5 |
| **llama3.2:3b** | 424.18 ms | 424.18 ms | **14.4 t/s** | 102.78 t/s | 6.19 s | 84 |
| **qwen3.5:4b** | 464.8 ms | 464.8 ms | **9.39 t/s** | 49.94 t/s | 7.23 s | 64.5 |
| **gemma2:9b** | 784.45 ms | 784.45 ms | **5.32 t/s** | 20.66 t/s | 8.48 s | 42 |
| **gemma4:e4b** | 462.93 ms | 462.93 ms | **8.57 t/s** | 34.85 t/s | 6.33 s | 51 |
| **gemma4:e4b (draft-mtp)** | 467.27 ms | 467.27 ms | **15.86 t/s** | 34.42 t/s | 3.68 s | 52 |
| **gemma4:e4b (draft-mtp + thinking)** | 740.01 ms | 16795.15 ms | **17.23 t/s** | 38.72 t/s | 21.25 s | 356 |

### Prompt Medium

| Modèle | TTFT (ms) | 1re réponse (ms) | Vitesse génération (t/s) | Vitesse prompt (t/s) | Temps total (s) | Tokens générés |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 221.69 ms | 221.69 ms | **28.34 t/s** | 223.0 t/s | 13.74 s | 384 |
| **llama3.2:1b** | 230.53 ms | 230.53 ms | **21.97 t/s** | 242.31 t/s | 17.66 s | 384 |
| **gemma2:2b** | 283.31 ms | 283.31 ms | **16.3 t/s** | 105.69 t/s | 23.38 s | 377.5 |
| **llama3.2:3b** | 531.95 ms | 531.95 ms | **13.97 t/s** | 105.99 t/s | 27.77 s | 381.5 |
| **qwen3.5:4b** | 682.49 ms | 682.49 ms | **9.36 t/s** | 51.12 t/s | 41.59 s | 384 |
| **gemma2:9b** | 1126.62 ms | 1126.62 ms | **5.17 t/s** | 25.98 t/s | 67.97 s | 346 |
| **gemma4:e4b** | 619.68 ms | 619.68 ms | **8.71 t/s** | 46.03 t/s | 44.58 s | 384 |
| **gemma4:e4b (draft-mtp)** | 613.45 ms | 613.45 ms | **13.36 t/s** | 46.42 t/s | 29.31 s | 384 |
| **gemma4:e4b (draft-mtp + thinking)** | 890.6 ms | 11649.52 ms | **14.69 t/s** | 47.67 t/s | 45.84 s | 663 |

### Prompt Long

| Modèle | TTFT (ms) | 1re réponse (ms) | Vitesse génération (t/s) | Vitesse prompt (t/s) | Temps total (s) | Tokens générés |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:1.5b** | 369.91 ms | 369.91 ms | **27.62 t/s** | 210.41 t/s | 26.32 s | 718 |
| **llama3.2:1b** | 365.64 ms | 365.64 ms | **21.59 t/s** | 231.57 t/s | 35.89 s | 768 |
| **gemma2:2b** | 467.01 ms | 467.01 ms | **16.02 t/s** | 127.88 t/s | 48.34 s | 768 |
| **llama3.2:3b** | 792.56 ms | 792.56 ms | **13.59 t/s** | 108.88 t/s | 57.26 s | 768 |
| **qwen3.5:4b** | 984.61 ms | 984.61 ms | **9.22 t/s** | 64.37 t/s | 84.17 s | 768 |
| **gemma2:9b** | 1863.03 ms | 1863.03 ms | **5.06 t/s** | 31.48 t/s | 153.47 s | 768 |
| **gemma4:e4b** | 936.23 ms | 936.23 ms | **8.75 t/s** | 59.04 t/s | 88.57 s | 768 |
| **gemma4:e4b (draft-mtp)** | 961.62 ms | 961.62 ms | **15.94 t/s** | 57.41 t/s | 49.12 s | 768 |
| **gemma4:e4b (draft-mtp + thinking)** | 1229.07 ms | 15219.33 ms | **15.52 t/s** | 57.52 t/s | 100.0 s | 1536 |

---

## 4. Notes techniques

- **`gemma4:26b` (17,07 GB)** exclu : dépasse les 14 GiB de RAM physique de la machine.
- **`qwen3.5:latest` (blob Ollama legacy)** exclu : métadonnée GGUF `qwen35.rope.dimension_sections` de longueur 3 non standard pour `llama.cpp` upstream (qui attend 4) ; remplacé par **`qwen3.5:4b`** (`Qwen3.5-4B-Q4_K_M.gguf`) présent localement.
- **`gemma4:e4b (draft-mtp)`** : utilise le modèle brouillon MTP de 98 Mo embarqué avec Gemma 4 E4B (`--spec-type draft-mtp --spec-draft-n-max 3`), accélérant nettement le décodage CPU.
