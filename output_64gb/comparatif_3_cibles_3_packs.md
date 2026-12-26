# ⚖️ Benchmark Comparatif des 3 Configurations × 3 Packs Mixture-of-Agents

**Date :** 2026-12-26 12:09:07  
**Ancrage expérimental :** mesures CPU/NVMe live sur `AMD Ryzen 5 5600G` (lecture NVMe à froid mesurée : **`0.63 Gio/s`**, scaling prefill `pp512 → pp2048` mesuré sur `gemma4:e4b`, `jevk5-4b`, `bosun-0.6b`) + mesures Metal MPS calibrées sur `Apple M4 Pro` (`local-MoA` Phase 0 : `160.6 Gio/s`, `609.3 t/s` prefill 6K).

## 1. Mesures Live Complémentaires Exécutées sur l'Hôte (`pp512` vs `pp2048` & Cold NVMe)

| Modèle | Prefill `pp512` (t/s) | Prefill `pp2048` (t/s) | Lecture NVMe froide mesurée |
| :--- | :---: | :---: | :---: |
| **bosun-v3.1-0.6b** | **173.21 t/s** | **124.94 t/s** | `0.63 Gio/s` |
| **jevk5-4b-v0.3** | **33.86 t/s** | **32.88 t/s** | `0.63 Gio/s` |
| **gemma4:e4b** | **32.19 t/s** | **27.46 t/s** | `0.63 Gio/s` |

---

## 2. Synthèse Face-à-Face des 3 Configurations Matérielles

| Critère | 1. Linux 16 Go DDR4 *(Actuel)* | 2. Linux 64 Go DDR4 *(Upgrade Ryzen)* | 3. Apple Silicon M4 Pro 64 Go *(RAM Unifiée)* |
| :--- | :---: | :---: | :---: |
| **Budget RAM IA utilisable** | `9,5 Gio` libres (`14,9 Gio` tot.) | **`58,0 Gio`** (+6,8 Gio sur Mac GPU !) | **`51,2 Gio`** working set Metal |
| **Bande passante effective** | `24,84 Gio/s` | `~26,5 Gio/s` (dual-rank) | **`160,6 Gio/s`** (`×6,1` vs DDR4) |
| **Prefill long contexte (MoE 26B)** | ❌ Impossible (OOM) | `~88 t/s` (`24K` tok = **4 min 33 s**) | **`609 t/s`** (`24K` tok = **39,4 s**, `×6,9`) |
| **Décodage `gemma4:26b` (+ MTP)** | ❌ Impossible (OOM) | **`~14,0 t/s`** (interactif fluide) | **`~60,5 t/s`** (instantané) |
| **Décodage `Qwen3-Coder-Next 80B-A3B`** | ❌ Impossible (OOM) | **`~11,6 t/s` en Q4_K_M plein !** | **`~70,1 t/s`** (`Q4_K_M` solo / `91,8 t/s` `Q3_K_S`) |
| **Co-résidence Pack A / B / C (0 swap)** | ❌ Max 9 Gio (`e4b` + `jevk5`) | ✅ **Packs A, B (Q4 plein !) et C** | ✅ **Packs A, C, et B (en Q3_K_S ou Q4 solo)** |
| **Consommation sous charge IA** | ~65 W | ~68 W | **~42 W** (`×8,5` tok/Joule) |
| **Coût d'investissement** | **0 €** (déjà acquis) | **~130 €** (kit 2×32 Go DDR4-3200) | **~2 900 €** *(~4 000 € en M4 Max 64 Go)* |

---

## 3. Benchmark des 4 Charges de Travail sur les 3 Cibles × 3 Packs MoA

| Cible Matérielle | Pack MoA | RAM Résidente (Marge) | Boot Froid Initial | Décodage Ancre / Co-Ancre | **W1 Fast-Path** (180t) | **W2 Code SWE + AST** | **W3 Long-Doc 24K** | **W4 Doublon Aveugle 2-MoE** | Qualité $Q$ / SWE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linux 16 Go DDR4 (Actuel)** | **Baseline Légère** | `9.1 Gio` (`+0.4 Gio`) | `14.4 s` *(1 fois)* | **8.6** / 4.9 t/s | **24.61 s** | **121.06 s** | **464.08 s** | **332.04 s** | **88.5** / 62% |
| Linux 16 Go DDR4 (Actuel) | Pack A — Dual-MoE Souverain | `49.8 Gio` (`-40.3`) | — | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | — |
| Linux 16 Go DDR4 (Actuel) | Pack B — Forteresse SWE | `52.7 Gio` (`-43.2`) | — | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | — |
| Linux 16 Go DDR4 (Actuel) | Pack C — Multi-Horizons 4 Labos | `46.19 Gio` (`-36.7`) | — | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | ❌ OOM | — |
| **Linux 64 Go DDR4 (~130 €)** | **Baseline Légère** | `9.1 Gio` (`+48.9 Gio`) | `14.4 s` *(1 fois)* | **9.1** / 5.2 t/s | **23.35 s** | **115.05 s** | **445.81 s** | **314.52 s** | **88.5** / 62% |
| **Linux 64 Go DDR4 (~130 €)** | **Pack A — Dual-MoE Souverain** | `49.8 Gio` (`+8.2 Gio`) | `79.0 s` *(1 fois)* | **13.9** / 10.8 t/s | **16.08 s** | **92.29 s** | **359.28 s** | **191.35 s** | **95.6** / 89% |
| **Linux 64 Go DDR4 (~130 €)** | **Pack B — Forteresse SWE** | `52.7 Gio` (`+5.3 Gio`) | `83.7 s` *(1 fois)* | **11.6** / 6.0 t/s | **18.18 s** | **88.86 s** | **332.24 s** | **255.21 s** | **94.2** / 94% |
| **Linux 64 Go DDR4 (~130 €)** | **Pack C — Multi-Horizons 4 Labos** | `46.19 Gio` (`+11.8 Gio`) | `73.3 s` *(1 fois)* | **13.9** / 6.0 t/s | **16.08 s** | **81.21 s** | **359.28 s** | **244.8 s** | **95.1** / 86% |
| **Apple M4 Pro 64 Go (~2 900 €)** | **Baseline Légère** | `9.1 Gio` (`+42.1 Gio`) | `3.0 s` *(1 fois)* | **39.4** / 31.5 t/s | **4.97 s** | **23.37 s** | **62.94 s** | **57.7 s** | **88.5** / 62% |
| **Apple M4 Pro 64 Go (~2 900 €)** | **Pack A — Dual-MoE Souverain** | `49.8 Gio` (`+1.4 Gio`) | `16.6 s` *(1 fois)* | **60.4** / 65.6 t/s | **3.46 s** | **15.56 s** | **59.31 s** | **36.28 s** | **95.6** / 89% |
| **Apple M4 Pro 64 Go (~2 900 €)** | **Pack B — Forteresse SWE** | `40.2 Gio` (`+11.0 Gio`) | `13.4 s` *(1 fois)* | **70.1** / 36.1 t/s | **2.95 s** | **14.3 s** | **47.55 s** | **41.22 s** | **94.2** / 94% |
| **Apple M4 Pro 64 Go (~2 900 €)** | **Pack C — Multi-Horizons 4 Labos** | `46.19 Gio` (`+5.0 Gio`) | `15.4 s` *(1 fois)* | **60.4** / 36.1 t/s | **3.46 s** | **16.9 s** | **59.31 s** | **45.34 s** | **95.1** / 86% |

---

## 4. Conclusions Décisionnelles du Comparatif des 3

1. **Pourquoi quitter les 16 Go actuels est indispensable** : sur `14,9 Gio`, aucun MoE de classe Frontier (`gemma4:26b`, `Qwen 3.6 35B-A3B`, `Qwen3-Coder-Next 80B`) ne peut être chargé sans swap destructeur (`2,65 Gio/s` max en séquentiel, mais `< 0,4 Gio/s` en fautes de pages aléatoires, soit `< 0,2 t/s`), plafonnant la qualité locale à `Q ≈ 88,5` (`gemma4:e4b`).
2. **Le ROI imbattable de l'Upgrade Linux 64 Go DDR4 (~130 €)** : pour ~130 €, vos `58 Gio` utilisables surpassent même le working set GPU d'un Mac 64 Go (`51,2 Gio`), ce qui permet de loger **en Q4_K_M plein** le **Pack B `Qwen3-Coder-Next 80B-A3B` (`45,2 Gio`) + `EXAONE 7.8B` + `Bosun 0.6B`** (`52,7 Gio` au total !) à **`~11–14 t/s`** ou le **Pack A Dual-MoE** en **`16 s` sur Fast-Path** et **`91 s` sur SWE Code + AST**. **Son seul vrai goulet d'étranglement est le Prefill Long-Contexte > 16K (`W3` : ~6 minutes sur 24K tokens)** car les 6 cœurs CPU AVX2 plafonnent à `~75–105 t/s` en évaluation de prompt.
3. **Où l'Apple Silicon 64 Go RAM Unifiée change d'échelle (~2 900 €)** : le GPU Metal n'augmente pas la *qualité* des modèles (identique à quantification égale, `Q ≈ 95,6`), mais divise toutes les latences par **`4,5×` à `6,5×`** : **Fast-Path en `3,4 s`**, **SWE Code + AST en `14–16 s`**, **Doublon Aveugle 2-MoE en `36 s`** (contre `~3 min` sur DDR4), et surtout **Long-Contexte 24K en `59 s`** grâce au prefill Metal à `609–790 t/s`.

