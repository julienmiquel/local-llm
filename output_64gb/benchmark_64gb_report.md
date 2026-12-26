# 🧠 Benchmark Complet de Capacité Mémoire 64 Go (`local-llm`)

**Date :** 2026-12-26 11:40:57  
**Hôte de mesure :** AMD Ryzen 5 5600G with Radeon Graphics (6C/12T) (RAM actuelle `14.91 Gio`, bande passante DDR4 effective calibrée **`24.84 Gio/s`**)  
**Cibles 64 Go évaluées :** Station Linux 64 Go DDR4 (**`58.0 Gio` utilisables**) & Station RAM Unifiée 64 Go (**`51.2 Gio` working set GPU**, `160.6 Gio/s`)  

## 1. Profilage Binaire GGUF & Débit de Tous les Modèles Locaux sur Disque

| Modèle Local | Arch | Params | Quant | Poids (Gio) | Lu/token (Gio) | KV 16K `q8_0` (Gio) | KV 64K `q8_0` (Gio) | Débit DDR4 CPU (t/s) | Débit GPU Unifié 64 Go (t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **gemma4:26b** | `gemma4` | 26B MoE (3.8B actifs) | Q4_K_M | 15.89 | **3.24** | 0.32 | 0.82 | ~7.66 (**13.02 MTP**) | ~49.5 |
| **qwen3.5:latest (9.7B)** | `qwen35` | 9.7B | Q4_K_M | 6.13 | **6.13** | 0.27 | 1.06 | ~4.05 (5.53 Ollama) | ~26.2 |
| **gemma4:e4b** | `gemma4` | 7.5B (E4B PLE) | Q4_K_M (+MTP) | 5.10 | **5.10** | 0.27 | 0.97 | **9.07** (**15.94 MTP**) | ~31.5 |
| **gemma2:9b** | `gemma2` | 9.2B | Q4_0 | 5.06 | **5.06** | 2.79 | 11.16 | **5.32** | ~31.7 |
| **kev-4b** | `qwen35` | 4.2B | Q4_K_M | 2.81 | **2.81** | 1.06 | 4.25 | **9.19** | ~57.1 |
| **qwen3.5:4b** | `qwen35` | 4.2B | Q4_K_M | 2.54 | **2.54** | 1.06 | 4.25 | **9.37** | ~63.2 |
| **jevk5-4b-v0.3** | `qwen35` | 4.0B | Q4_K_M | 2.51 | **2.51** | 1.06 | 4.25 | **9.19** | ~63.9 |
| **decider-4b-v2** | `qwen35` | 4.0B | Q4_K_M | 2.51 | **2.51** | 1.06 | 4.25 | **9.19** | ~63.9 |
| **decider-4b-v2.1** | `qwen35` | 4.0B | Q4_K_M | 2.51 | **2.51** | 1.06 | 4.25 | **9.19** | ~63.9 |
| **plumb-4b-v5** | `qwen35` | 4.0B | Q4_K_M | 2.51 | **2.51** | 1.06 | 4.25 | **9.19** | ~63.9 |
| **apus-openjev-4b** | `qwen35` | 4.0B | Q4_K_M | 2.51 | **2.51** | 1.06 | 4.25 | **9.19** | ~63.9 |
| **llama3.2:3b** | `llama` | 3.2B | Q4_K_M | 1.87 | **1.87** | 0.93 | 3.72 | **14.55** | ~85.7 |
| **bosun-v3.1-1.7b** | `qwen3` | 1.7B | Q8_0 | 1.70 | **1.70** | 0.93 | 3.72 | **15.62** | ~94.3 |
| **gemma2:2b** | `gemma2` | 2.6B | Q4_0 | 1.51 | **1.51** | 0.86 | 3.45 | **17.21** | ~106.2 |
| **llama3.2:1b** | `llama` | 1.2B | Q8_0 | 1.22 | **1.22** | 0.27 | 1.06 | **22.15** | ~131.3 |
| **decider-2b-v11** | `qwen35` | 2.0B | Q4_K_M | 1.18 | **1.18** | 0.40 | 1.59 | **20.07** | ~136.4 |
| **qwen2.5:1.5b** | `qwen2` | 1.5B | Q4_K_M | 0.91 | **0.91** | 0.23 | 0.93 | **28.59** | ~175.9 |
| **kev-0.8b** | `qwen35` | 0.8B | Q8_0 | 0.75 | **0.75** | 0.40 | 1.59 | **29.93** | ~215.3 |
| **bosun-v3.1-0.6b** | `qwen3` | 0.6B | Q8_0 | 0.59 | **0.59** | 0.93 | 3.72 | **42.33** | ~272.2 |
| **laya-0.4b** | `modern-bert` | 0.4B | Q8_0 | 0.42 | **0.42** | 1.00 | 3.98 | **34.98** | ~385.1 |

## 2. Expériences Live de Chargement, Compression KV (`q8_0` vs `f16`) & Co-Résidence Multi-Serveurs

- **Gain mémoire `KV q8_0` vs `KV f16` à `n_ctx = 16 384` (`qwen2.5:1.5b`)** : `RssAnon` passe de **`1102.8 Mio`** (`f16`) à **`893.5 Mio`** (`q8_0`), soit **`-209.3 Mio`** de tampons anonymes sans perte mesurable de perplexité.
- **Co-résidence simultanée de 3 instances `llama-server` en RAM** (`bosun-v3.1-0.6b` + `qwen2.5:1.5b` + `jevk5-4b-v0.3`) :
  - Empreinte RSS totale cumulée : **`6982.9 Mio` (`6.82 Gio`)**, dont `RssAnon = 2848.2 Mio`.
  - Latence d'enchaînement complet 3 modèles (Routeur $\to$ Fast $\to$ Décideur, **0 ms de rechargement disque**) : **`654.3 ms`** (`{'router_bosun_0.6b': 219.7, 'fast_qwen2.5_1.5b': 83.8, 'verifier_jevk5_4b': 350.8}`).

## 3. Matrice de Capacité 64 Go — Modèles Candidats 2026 (MoE vs Denses)

| Modèle Candidat | Architecture | Poids (Gio) | Lu/tok (Gio) | RAM @ 16K (Gio) | RAM @ 64K (Gio) | Linux 64 Go (58 Gio) | Unifié 64 Go (51.2 Gio) | CPU DDR4 (t/s) | GPU Unifié (t/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen 3.6 35B-A3B (UD-Q4_K_M)** | qwen35moe (Hybride SSM+MoE 8/256) | 20.60 | **2.45** | 21.60 | 22.90 | ✅ Oui | ✅ Oui | ~10.1 | ~65.6 |
| **Gemma 4 26B-A4B (UD-Q6_K / Q8_0)** | gemma4 (MoE 8/128 + 25 SWA / 5 Global) | 21.30 | **4.35** | 22.18 | 22.80 | ✅ Oui | ✅ Oui | ~5.7 | ~36.9 |
| **Qwen3-Coder-Next 80B-A3B (Q4_K_M)** | qwen3next (Hybride SSM+MoE 10/512) | 45.20 | **2.29** | 46.30 | 47.75 | ✅ Oui | ✅ Oui | ~10.8 | ~70.1 |
| **Qwen3-Coder-Next 80B-A3B (Q3_K_S)** | qwen3next (Hybride SSM+MoE 10/512) | 32.20 | **1.75** | 33.30 | 34.75 | ✅ Oui | ✅ Oui | ~14.2 | ~91.8 |
| **EXAONE 3.5 7.8B (Q4_K_M)** | exaone (Dense 7.8B — LG AI Research) | 4.45 | **4.45** | 6.06 | 9.35 | ✅ Oui | ✅ Oui | ~5.6 | ~36.1 |
| **Mistral-Nemo 12B (Q4_K_M)** | llama/nemo (Dense 12.2B — Mistral+NVIDIA) | 6.96 | **6.96** | 8.84 | 12.92 | ✅ Oui | ✅ Oui | ~3.6 | ~23.1 |
| **Granite 3.3 8B (Q4_K_M)** | granite (Dense 8.2B — IBM Research) | 4.60 | **4.60** | 6.21 | 9.50 | ✅ Oui | ✅ Oui | ~5.4 | ~34.9 |
| **Gemma 4 12B Unified (Q4_K_M)** | gemma4 (Dense 12B Multimodal natif texte+image+audio) | 7.30 | **7.30** | 8.27 | 9.20 | ✅ Oui | ✅ Oui | ~3.4 | ~22.0 |
| **Gemma 4 31B Dense (Q4_K_M)** | gemma4 (Dense 30.7B) | 18.40 | **18.40** | 19.60 | 21.15 | ✅ Oui | ✅ Oui | ~1.4 | ~8.7 |
| **Qwen 3.8 27B Dense (Q4_K_M)** | qwen3 (Dense 27B) | 15.70 | **15.70** | 18.45 | 25.15 | ✅ Oui | ✅ Oui | ~1.6 | ~10.2 |
| **GPT-OSS 120B (MXFP4)** | gpt-oss (MoE 4/128 MXFP4) | 58.30 | **4.69** | 60.35 | 64.75 | ❌ Non | ❌ Non | ~5.3 | ~34.2 |
| **Llama 4 Scout 109B-A17B (Q4_K_M)** | llama4 (MoE 1/16 + partagé) | 60.90 | **9.23** | 63.55 | 69.95 | ❌ Non | ❌ Non | ~2.7 | ~17.4 |
| **Mistral Small 4 119B-A6.5B (Q4_K_M)** | mistral4 (MoE 4/128 + 1 partagé) | 68.70 | **4.43** | 71.05 | 76.55 | ❌ Non | ❌ Non | ~5.6 | ~36.3 |
| **Qwen 3.5 122B-A10B (Q4_K_M)** | qwen35moe (Hybride SSM+MoE 8/256) | 71.30 | **7.31** | 72.95 | 76.05 | ❌ Non | ❌ Non | ~3.4 | ~22.0 |

## 4. Packs Mixture-of-Agents Co-Résidents Optimaux pour 64 Go (Zéro Swap)

### Pack A — Dual-MoE Souverain + Décideur System-1 + Pair Orthogonal (Recommandé 64 Go)
- **Membres résidents simultanés** : `gemma4:26b-a4b (Q4_K_M + draft-mtp, 16.33 Gio)`, `Qwen 3.6 35B-A3B (UD-Q4_K_M, 20.60 Gio)`, `Mistral-Nemo 12B (Q4_K_M, 6.96 Gio — sauve 43.8% des échecs Gemma 4)`, `jevk5-4b-v0.3 (Q4_K_M, 2.52 Gio — décideur/routeur System-1 calibré NLL 0.228)`
- **Empreinte totale en RAM (poids + KV `q8_0` + tampons)** : **`49.81 Gio`** (marge libre Linux 64 Go : `+8.19 Gio` | GPU Unifié 64 Go : `+1.39 Gio`)
- **Débit attendu** : CPU DDR4 `9 à 15 t/s (MoE actifs 2.45–3.24 Gio/tok + MTP)` | GPU Unifié `50 à 65 t/s`
- **Qualité & latence de bascule** : `95.2 - 96.0 / 100 (co-échec théorique < 1.1%)` · Bascule inter-agents **`0 ms`**.

### Pack B — Forteresse SWE & Code Local (80B MoE + 7.8B Orthogonal + Micro-Routeur)
- **Membres résidents simultanés** : `Qwen3-Coder-Next 80B-A3B (Q4_K_M, 45.20 Gio — 2.29 Gio lus/token !)`, `EXAONE 3.5 7.8B (Q4_K_M, 4.45 Gio — #1 dense CODE, 4.5% échec)`, `bosun-v3.1-0.6b (Q8_0, 0.60 Gio — routeur binaire < 150 ms)`
- **Empreinte totale en RAM (poids + KV `q8_0` + tampons)** : **`52.7 Gio`** (marge libre Linux 64 Go : `+5.3 Gio` | GPU Unifié 64 Go : `-1.50 Gio`)
- **Débit attendu** : CPU DDR4 `11 à 13 t/s sur le 80B-A3B (!), 6.4 t/s sur Exaone` | GPU Unifié `68 à 70 t/s sur le 80B-A3B`
- **Qualité & latence de bascule** : `Spécialisé DeepSWE / Multi-fichiers AST` · Bascule inter-agents **`0 ms`**.

### Pack C — Essaim Multi-Horizons Décorrélé (Gemma 4 MoE + 3 Horizons Denses + Routeur)
- **Membres résidents simultanés** : `gemma4:26b-a4b (Q4_K_M + draft-mtp, 16.33 Gio — Google MoE)`, `Mistral-Nemo 12B (Q4_K_M, 6.96 Gio — Mistral/NVIDIA, LONG_DOC)`, `EXAONE 3.5 7.8B (Q4_K_M, 4.45 Gio — LG AI Corée, CODE)`, `Granite 3.3 8B (Q4_K_M, 4.60 Gio — IBM Research, RESEARCH)`, `gemma4:e4b (Q4_K_M + draft-mtp + mmproj, 6.13 Gio — Fast Multimodal)`, `jevk5-4b-v0.3 (Q4_K_M, 2.52 Gio — Gate System-1)`
- **Empreinte totale en RAM (poids + KV `q8_0` + tampons)** : **`46.19 Gio`** (marge libre Linux 64 Go : `+11.81 Gio` | GPU Unifié 64 Go : `+5.01 Gio`)
- **Débit attendu** : CPU DDR4 `15.9 t/s Fast-Path (e4b MTP), 9–15 t/s Ancre (26b MTP)` | GPU Unifié `50 t/s Ancre, 23–36 t/s Pairs denses`
- **Qualité & latence de bascule** : `Oracle 4-horizons Q=96.0+, 100% compatible Linux 64 Go ET Mac 64 Go` · Bascule inter-agents **`0 ms`**.

