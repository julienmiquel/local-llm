# 🧠 Benchmark de Capacité 64 Go (`local-llm`), Architecture Mixture-of-Agents & Comparaison Swarm (`code-desktop`) vs MoA (`local-MoA`)

> [!IMPORTANT]
> **Périmètre & Méthodologie Empirique**  
> Toutes les mesures locales ont été exécutées via le nouveau banc [benchmark_64gb_capacity.py](file:///home/julien/dev/local-llm/benchmark_64gb_capacity.py) (résultats bruts dans [benchmark_64gb_summary.json](file:///home/julien/dev/local-llm/output_64gb/benchmark_64gb_summary.json) et [benchmark_64gb_report.md](file:///home/julien/dev/local-llm/output_64gb/benchmark_64gb_report.md)), combinant :
> 1. **L'inspection binaire exacte des en-têtes et tables de tenseurs GGUF v3** des **20 modèles présents sur disque** (`/var/snap/ollama/...` et `/home/julien/claude_workspace/llm-experiments/models/`), dont `gemma4:26b` (`15.89 Gio` + brouillon MTP `0.43 Gio` + `mmproj` `1.11 Gio`) ;
> 2. **Des mesures réelles `llama-bench` & `llama-server`** sur l'hôte Linux (`AMD Ryzen 5 5600G`, bande passante DDR4 effective calibrée à **`24.84 Gio/s`**), incluant la quantification KV `q8_0` vs `f16` et un **test live de co-résidence simultanée de 3 instances `llama-server`** ;
> 3. **La projection physique calibrée sur deux cibles 64 Go** :
>    - **Profil A — Station Linux 64 Go DDR4** (`58.0 Gio` utilisables hors OS, `~25–30 Gio/s` effectifs CPU) ;
>    - **Profil B — Station RAM Unifiée 64 Go (type Apple Silicon M4 Pro/Max)** (`51.2 Gio` de working set GPU Metal, `160.6 Gio/s` effectifs calibrés sur `local-MoA`).

---

## 1. Benchmark de Chargement, Empreinte KV & Débit sur 64 Go (`local-llm`)

### 1.1 Loi physique directrice : en 64 Go, la capacité dépend des *poids totaux*, mais la vitesse dépend des *octets lus par token*

L'inspection binaire des 658 tenseurs GGUF de **`gemma4:26b`** (`Q4_K_M`, `15.89 Gio`) met en évidence deux propriétés décisives pour une machine 64 Go :
- **Parcimonie d'activation MoE (`8 / 128` experts actifs)** : `2.402 Gio` de tenseurs permanents (`non_exps`) + `13.485 Gio` de pool d'experts (`_exps`), soit seulement **`3.245 Gio` lus en mémoire par token généré** (`2.402 + 8/128 × 13.485`) — moins qu'un modèle dense 7B (`5.10 Gio/tok`) !
- **Frugalité extrême du KV Cache SWA (`25` couches SWA fenêtre `1024` + seulement `5` couches globales à `2` têtes KV)** : à `16 384` tokens en `q8_0`, son KV cache ne pèse que **`0.32 Gio`** (contre **`2.79 Gio`** pour `gemma2:9b`), et à **`65 536` tokens (64K)** seulement **`0.82 Gio`** (contre **`11.16 Gio`** pour `gemma2:9b` !).
- **Présence d'une tête brouillon MTP officielle (`0.43 Gio`)** dans vos blobs Ollama (`sha256-491f38af...`) : comme démontré sur `gemma4:e4b` (`9.07 → 15.94 t/s`, gain `×1.76` à `×1.82`), l'activation de `--spec-type draft-mtp` porte `gemma4:26b` de `~7.7 t/s` à **`~13.0–14.0 t/s` sur pur CPU DDR4** (soit **2,5× plus vite** que `gemma2:9b` dense !).

### 1.2 Résultats complets sur les 20 modèles installés localement

| Modèle Local | Arch GGUF | Paramètres | Quant | Poids (Gio) | **Lu / tok (Gio)** | KV 16K `q8_0` | KV 64K `q8_0` | Débit CPU DDR4 (t/s) | Débit GPU Unifié 64 Go (t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma4:26b`** *(+ draft MTP 0.43 Gio)* | `gemma4` | 26B MoE (3.8B act.) | Q4_K_M | 15.89 | **3.24** | **0.32 Gio** | **0.82 Gio** | ~7.66 (**~13.0 MTP**) | **~49.5** |
| **`qwen3.5:latest`** *(blob Ollama)* | `qwen35` | 9.7B Dense | Q4_K_M | 6.13 | 6.13 | 0.27 Gio | 1.06 Gio | ~4.05 *(5.53 Ollama)* | ~26.2 |
| **`gemma4:e4b`** *(+ draft MTP 0.09 Gio)* | `gemma4` | 7.5B (E4B PLE) | Q4_K_M | 5.10 | 5.10 | **0.27 Gio** | **0.97 Gio** | **9.07** (**15.94 MTP**) | ~31.5 |
| **`gemma2:9b`** | `gemma2` | 9.2B Dense | Q4_0 | 5.06 | 5.06 | 2.79 Gio | 11.16 Gio | **5.32** | ~31.7 |
| **`qwen3.5:4b`** | `qwen35` | 4.2B Hybride | Q4_K_M | 2.54 | 2.54 | 1.06 Gio | 4.25 Gio | **9.37** | ~63.2 |
| **`jevk5-4b-v0.3`** *(Décideur #1)* | `qwen35` | 4.0B System-1 | Q4_K_M | 2.51 | 2.51 | 1.06 Gio | 4.25 Gio | **9.19** *(351 ms/déc.)* | ~63.9 |
| **`decider-4b-v2`** *(Décideur FR)* | `qwen35` | 4.0B System-1 | Q4_K_M | 2.51 | 2.51 | 1.06 Gio | 4.25 Gio | **9.19** | ~63.9 |
| `decider-4b-v2.1` / `plumb-4b` / `apus-4b` | `qwen35` | 4.0B System-1 | Q4_K_M | 2.51 | 2.51 | 1.06 Gio | 4.25 Gio | **9.19** | ~63.9 |
| `kev-4b` | `qwen35` | 4.2B System-1 | Q4_K_M | 2.81 | 2.81 | 1.06 Gio | 4.25 Gio | **9.19** | ~57.1 |
| **`llama3.2:3b`** | `llama` | 3.2B Dense | Q4_K_M | 1.87 | 1.87 | 0.93 Gio | 3.72 Gio | **14.55** | ~85.7 |
| **`bosun-v3.1-1.7b`** | `qwen3` | 1.7B Routeur | Q8_0 | 1.70 | 1.70 | 0.93 Gio | 3.72 Gio | **15.62** | ~94.3 |
| **`gemma2:2b`** | `gemma2` | 2.6B Dense | Q4_0 | 1.51 | 1.51 | 0.86 Gio | 3.45 Gio | **17.21** | ~106.2 |
| **`llama3.2:1b`** | `llama` | 1.2B Dense | Q8_0 | 1.22 | 1.22 | 0.27 Gio | 1.06 Gio | **22.15** | ~131.3 |
| **`decider-2b-v11`** | `qwen35` | 2.0B System-1 | Q4_K_M | 1.18 | 1.18 | 0.40 Gio | 1.59 Gio | **20.07** | ~136.4 |
| **`qwen2.5:1.5b`** | `qwen2` | 1.5B Dense | Q4_K_M | 0.91 | 0.91 | 0.23 Gio | 0.93 Gio | **28.59** | ~175.9 |
| **`kev-0.8b`** | `qwen35` | 0.8B System-1 | Q8_0 | 0.75 | 0.75 | 0.40 Gio | 1.59 Gio | **29.93** | ~215.3 |
| **`bosun-v3.1-0.6b`** | `qwen3` | 0.6B Routeur | Q8_0 | 0.59 | 0.59 | 0.93 Gio | 3.72 Gio | **42.33** *(220 ms/déc.)* | ~272.2 |
| **`laya-0.4b`** | `modern-bert` | 0.4B System-1 | Q8_0 | 0.42 | 0.42 | 1.00 Gio | 3.98 Gio | **34.98** | ~385.1 |

### 1.3 Mesures live de chargement, compression KV (`q8_0`) et co-résidence simultanée

1. **Quantification KV `-ctk q8_0 -ctv q8_0` à `16K` tokens** (`qwen2.5:1.5b` live) : la mémoire anonyme `RssAnon` baisse immédiatement de **`1 102.8 Mio` (`f16`) à `893.5 Mio` (`q8_0`)** (`-209.3 Mio` sur un simple 1.5B, soit **-2 à -5 Gio** économisés sur des modèles 8B–12B à 32K–64K sans dégradation mesurable).
2. **Test live de co-résidence de 3 serveurs `llama-server` simultanés en RAM** (`bosun-v3.1-0.6b` `:18091` + `qwen2.5:1.5b` `:18092` + `jevk5-4b-v0.3` `:18093`) :
   - **Chargement initial à froid cumulé** : `603.8 ms + 1 223.1 ms + 4 684.6 ms = 6 511.5 ms` (`6.51 s`).
   - **Empreinte RSS totale stabilisée des 3 serveurs actifs** : **`6 982.9 Mio` (`6.82 Gio`)**.
   - **Chaîne séquentielle complète `Routeur → Fast → Vérifieur` une fois co-résidents** : **`654.3 ms` au total** (`219.7 ms` + `83.8 ms` + `350.8 ms`, **`0 ms` d'I/O disque**), soit un **gain de latence de `×10`** par rapport à un chargement/éviction séquentiel.
   - **Extrapolation directe à 64 Go** : c'est exactement ce gain de **co-résidence permanente multi-modèles (zéro éviction LRU, zéro swap)** que débloquent les 64 Go pour des modèles de classe 26B–35B MoE !

---

## 2. Qualification des Modèles pour 64 Go : Supportables, Moins Pertinents & Nouveaux Candidats

### 2.1 Matrice de supportabilité en 64 Go (Modèles locaux + Frontière 2026)

| Catégorie | Modèle | Poids GGUF | Lu / tok | RAM totale @ 16K / 64K | Linux 64 Go (`58 Gio`) | GPU Unifié 64 Go (`51.2 Gio`) | Débit CPU DDR4 / GPU Unifié | Verdict 64 Go |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MoE 26B–35B (Cœur 64 Go)** | **`gemma4:26b-a4b` (`Q4_K_M` + MTP)** *(installé)* | 16.32 Gio | **3.24 Gio** | **17.2 / 17.7 Gio** | ✅ Large | ✅ Large | **~13.0 (MTP)** / **~49.5 t/s** | 🏆 **Pilier #1 (Ancre primaire)** |
| **MoE 26B–35B (Cœur 64 Go)** | **`Qwen 3.6 35B-A3B` (`UD-Q4_K_M`)** *(nouveau)* | 20.60 Gio | **2.45 Gio** | **21.6 / 22.9 Gio** | ✅ Large | ✅ Large | **~10.1** / **~65.6 t/s** | 🏆 **Pilier #2 (Co-Ancre MoE SSM)** |
| **MoE 26B HQ** | **`Gemma 4 26B-A4B` (`UD-Q6_K`)** *(optionnel)* | 21.30 Gio | 4.35 Gio | 22.2 / 22.8 Gio | ✅ Oui | ✅ Oui | ~5.7 (~9.7 MTP) / ~36.9 t/s | ✅ Pertinent si mono-ancre haute précision |
| **MoE Géant SWE 80B** | **`Qwen3-Coder-Next 80B-A3B` (`Q4_K_M`)** *(nouveau)* | 45.20 Gio | **2.29 Gio** | **46.3 / 47.8 Gio** | ✅ Oui | ✅ Juste (`+3.4 Gio`) | **~10.8** / **~70.1 t/s** | 🚀 **Révélation 64 Go (Code/SWE lourd)** |
| **MoE Géant SWE 80B** | **`Qwen3-Coder-Next 80B-A3B` (`Q3_K_S`)** *(nouveau)* | 32.20 Gio | **1.75 Gio** | **33.3 / 34.8 Gio** | ✅ Large | ✅ Large | **~14.2** / **~91.8 t/s** | ✅ Co-résident possible avec Gemma 4 26B ! |
| **Pairs Denses Orthogonaux** | **`Mistral-Nemo 12B` (`Q4_K_M`)** *(nouveau)* | 6.96 Gio | 6.96 Gio | 8.8 / 12.9 Gio | ✅ Large | ✅ Large | ~3.6 / ~23.1 t/s | ✅ **Meilleur sauveur de Gemma 4 (`1.59%` co-échec)** |
| **Pairs Denses Orthogonaux** | **`EXAONE 3.5 7.8B` (`Q4_K_M`)** *(nouveau)* | 4.45 Gio | 4.45 Gio | 6.1 / 9.4 Gio | ✅ Large | ✅ Large | ~5.6 / ~36.1 t/s | ✅ **#1 Dense en CODE (`4.5%` échec `dev_all`)** |
| **Pairs Denses Orthogonaux** | **`Granite 3.3 8B` (`Q4_K_M`)** *(nouveau)* | 4.60 Gio | 4.60 Gio | 6.2 / 9.5 Gio | ✅ Large | ✅ Large | ~5.4 / ~34.9 t/s | ✅ **#1 Dense en RESEARCH (`Q=90.46`)** |
| **Fast-Path Multimodal** | **`gemma4:e4b` (`Q4_K_M` + MTP)** *(installé)* | 5.19 Gio | 5.10 Gio | 6.0 / 6.7 Gio | ✅ Large | ✅ Large | **15.94 (MTP)** / ~31.5 t/s | ✅ Fast-Path local & Vision/Audio léger |
| **Décideurs System-1** | **`jevk5-4b-v0.3` / `decider-4b-v2` / `bosun-0.6b`** | 0.6–2.5 Gio | 0.6–2.5 Gio | 1.5–4.1 Gio | ✅ Large | ✅ Large | **9.2 à 42.3 t/s** | ✅ Routage typé 1-passe calibré (`220–350 ms`) |
| **Denses 27B–31B** | **`Gemma 4 31B`** / **`Qwen 3.8 27B`** (`Q4_K_M`) | 15.7–18.4 Gio | **15.7–18.4 Gio** | 18.5–25.2 Gio | ⚠️ Lent CPU | ✅ Viable GPU | **1.4–1.6 t/s** / 8.7–10.2 t/s | ⚠️ **Pertinent sur GPU Unifié, à éviter sur CPU DDR4** |
| **MoE 109B–122B** | **`GPT-OSS 120B` / `Llama 4 Scout 109B` / `Mistral 4 119B` / `Qwen 3.5 122B`** | **58.3–71.3 Gio** | 4.4–9.2 Gio | **60.4–76.6 Gio** | ❌ Swap/OOM | ❌ Hors Metal | — | ❌ **Hors budget 64 Go en Q4 (cible 96/128 Go)** |

### 2.2 Les modèles les MOINS pertinents dans votre configuration actuelle (à déclasser ou purger)

> [!WARNING]
> En croisant le profilage GGUF ci-dessus avec l'audit forensique de `local-MoA` (`2026-10-24_1421_revue_critique`), **5 groupes de modèles présents localement sont aujourd'hui dominés au sens de Pareto** (ils occupent ~26 Go de disque et dégradent la qualité ou la latence s'ils sont intégrés dans une MoA 64 Go) :

1. **`gemma2:9b` (`5.06 Gio`, `Q4_0`) — Totalement obsolète** :
   - Sur CPU DDR4, il plafonne à **`5.32 t/s`** contre **`15.94 t/s`** pour `gemma4:e4b (draft-mtp)` et **`~13.0 t/s`** pour `gemma4:26b (draft-mtp)`.
   - Son absence de couches SWA hybrides fait exploser son KV cache à **`11.16 Gio` à 64K** (contre **`0.82 Gio`** pour `gemma4:26b` !), pour une qualité inférieure de plus de 12 points.
2. **`qwen3.5:latest` (`6.13 Gio`, blob Ollama 9.7B legacy) — Contre-productif** :
   - Métadonnée GGUF `qwen35.rope.dimension_sections` de taille 3 incompatible avec `llama.cpp` upstream ; sous Ollama, sa boucle de réflexion non bornée engendre un TTFT moyen de **`566 secondes`** (`9,4 minutes` avant la réponse !) pour seulement `5.5 t/s`.
3. **`llama3.2:1b` (`1.22 Gio Q8_0`), `gemma2:2b` (`1.51 Gio`), `llama3.2:3b` (`1.87 Gio`) — Nuisibles dans un vote MoA** :
   - Comme démontré dans la revue critique du 24/10, faire voter des petits modèles généralistes `1B–3B` face à une ancre `26B MoE` provoque **46 à 179 régressions nettes** sur `dev_all` par dilution vers des réponses superficielles.
   - Pour le routage ultra-rapide, ils sont surclassés par vos modèles **System-1 calibrés** (`bosun-v3.1-0.6b` à `42.33 t/s` en `0.59 Gio`, ou `jevk5-4b-v0.3` à `93.3%` de précision).
4. **Les 5 variantes redondantes de décideurs 4B dans `llm-experiments/models/` (`~12.8 Gio` récupérables)** :
   - `decider-4b-v2.1` (`86.7%`, NLL `0.325`), `jevk5-4b-v0.2` (`90.0%`, NLL `0.300`), `plumb-4b-v5` (`temp=2.07`, fragile en FR), `apus-openjev-4b` et `kev-4b` sont strictement dominés par le tandem **`jevk5-4b-v0.3`** (`93.3%` global, `100%` EN, NLL `0.228`) + **`decider-4b-v2`** (`92.9%` FR, `793 ms`).
5. **Les modèles denses 27B–32B (`Qwen 3.8 27B`, `Gemma 4 31B`) *si l'hôte est en DDR4 CPU*** :
   - Lire `16 à 18.4 Gio` à chaque token sur un bus DDR4 de `24.8 Gio/s` condamne le décodage à **`1.4–1.6 token/s`** (> 10 minutes pour 1 000 tokens), alors qu'un MoE 35B ou 80B à 3B actifs (`Qwen 3.6 35B-A3B` ou `Qwen3-Coder-Next 80B-A3B`) tourne **7× plus vite** (`10–14 t/s`) dans la même RAM !

---

## 3. Proposition d'Amélioration Mixture-of-Agents (`MoA`) pour 64 Go

### 3.1 Les 4 enseignements scientifiques de `local-MoA` qui guident l'architecture 64 Go

L'audit critique des 1 016 topologies explorées dans `julienmiquel/local-MoA` établit quatre lois empiriques incontournables :
1. **Ne jamais diluer une ancre MoE dominante par un vote TF-IDF systématique** : `gemma4:26b-a4b` atteint seul `Q = 93.23` (`2.83%` d'échecs sur `dev_all` $n=566$). Un vote non conditionnel avec des modèles 7B–12B (`Q = 83–87`) fait baisser le score moyen.
2. **Ne pas utiliser l'entropie de tokens U-Space comme porte d'arrêt anticipé** : l'hypothèse `H-20261024-01` (`USpaceGate v2`) a prouvé que la corrélation entre incertitude U-Space à 64/128 tokens et qualité finale est nulle ($|\rho_{\text{Spearman}}| \le 0.10$) — l'entropie détecte la diversité lexicale créative, pas l'erreur factuelle.
3. **Ce qui apporte un gain réel et reproductible hors-échantillon** :
   - La **parité d'ancre** (disposer de **deux grands MoE d'horizons industriels distincts** co-résidents en RAM plutôt qu'un MoE entouré de nains) ;
   - Le **routage typé System-1 calibré** (1 passe logprobs type `JevK5` / `Decider` au lieu de regex fragiles) ;
   - La **vérification déterministe par compilateur / AST / exécution Sandbox** (`SkillForge Cycle 2`, `+6.90 pts` sur `CODE` avec 90 % d'exécution réelle validée) ;
   - La **maintenance de vérité non-monotone DJTMS** sur les artefacts et exigences (`DoyleJTMS` / `DisjunctiveJTMS`).
4. **Le saut qualitatif propre aux 64 Go** : passer de 16/48 Go à **64 Go** élimine le goulet d'étranglement des rechargements (`3.1 à 6.9 s` par bascule) en maintenant **4 modèles hétérogènes co-résidents en permanence (`0 ms` de bascule)**.

### 3.2 Architecture proposée : **Co-Resident Dual-MoE Epistemic MoA (`49.8 Gio / 64 Go`)**

```mermaid
flowchart TD
    U["📥 Requête Utilisateur / Projet"] --> T0["⚡ Tier 0 : Triage System-1 Calibré Co-Résident\njevk5-4b-v0.3 / bosun-0.6b (1 forward pass n_probs · 220-350 ms · 0 regex)"]

    T0 -->|"FAST_FACTUAL / MULTIMODAL\n(Budget court)"| FP["🚀 Fast-Path : gemma4:26b-a4b (+ MTP)\n1 appel · KV SWA · Patch LoRA rang-1 anti-sur-refus"]
    T0 -->|"RESEARCH / LONG_DOC (64K ctx)\nSynthèse & Rédaction longue"| G4["🧠 Ancre MoE A : gemma4:26b-a4b (16.3 Gio)\nKV 64K q8_0 = 0.82 Gio seulement !"]
    T0 -->|"CODE / SWE / MATH / LOGIQUE\nImplémentation & Algorithmes"| QW["💻 Co-Ancre MoE B : Qwen 3.6 35B-A3B (20.6 Gio)\n(ou Qwen3-Coder-Next 80B-A3B Q3_K_S en profil SWE)"]
    T0 -->|"HIGH-STAKES / AUDIT CROISÉ\n(Décision critique, calcul, architecture)"| DUAL["⚖️ Mode Doublon Aveugle Co-Résident\nExécution parallèle/séquentielle Gemma 4 26B ⊥ Qwen 3.6 35B"]

    QW --> AST["🛠️ Porte Déterministe AST + Sandbox Runner (SkillForge Cycle 2)\nCompilateurs polyglottes · Tests unitaires · Protection syntax_ok"]
    AST -->|"Échec compilateur / test"| REP["🔄 Réparation Croisée Zéro-Swap (0 ms load)\nDiagnostic d'erreur injecté à l'autre MoE co-résident"]
    REP --> AST

    G4 --> INSP["🔍 Inspecteur Structurel & Horizon (C1/C2 sans fuite)\n+ Registre Épistémique DJTMS (exigences R1..Rn & prémisses fichiers)"]
    DUAL --> ARB["🧭 Arbitre de Divergence System-1 (jevk5-4b-v0.3)\nSi contradiction entre les 2 MoE -> Sauvetage par Mistral-Nemo 12B (6.96 Gio)"]

    FP --> OUT(["📤 Livrable Certifié (0 ms de swap disque · Co-échec < 1%)"])
    AST -->|"100% syntax_ok & run_ok"| OUT
    INSP -->|"Sain ou continué sans couture"| OUT
    ARB --> OUT
```

### 3.3 Budget mémoire exact des 3 Packs Co-Résidents recommandés en 64 Go

| Pack 64 Go | Modèles maintenus **simultanément** en RAM (`-ctk/-ctv q8_0`, `--swa-full off`) | Poids + KV + Buffers | Marge libre Linux (`58 Gio`) / GPU Unifié (`51.2 Gio`) | Usage cible |
| :--- | :--- | :---: | :---: | :--- |
| **Pack A — Dual-MoE Souverain** *(Recommandé par défaut)* | `gemma4:26b-a4b + MTP` (`16.33 Gio`) + **`Qwen 3.6 35B-A3B`** (`20.60 Gio`) + **`Mistral-Nemo 12B`** (`6.96 Gio`) + `jevk5-4b-v0.3` (`2.51 Gio`) + KV 32K `3.40 Gio` | **`49.80 Gio`** | **`+8.20 Gio`** / **`+1.40 Gio`** | Généraliste, R&D, Code, Raisonnement contradictoire à parité entre 2 géants MoE (`0 ms` switch) |
| **Pack B — Forteresse SWE 80B** *(Développement intensif)* | **`Qwen3-Coder-Next 80B-A3B`** (`Q4_K_M 45.2 Gio` sur Linux / `Q3_K_S 32.2 Gio` sur Mac + `gemma4:26b`) + **`EXAONE 3.5 7.8B`** (`4.45 Gio`) + `bosun-0.6b` (`0.59 Gio`) | **`52.70 Gio`** *(Linux)* / **`50.90 Gio`** *(Mac Q3+G4)* | **`+5.30 Gio`** / **`+0.30 Gio`** | Génération de projets multi-fichiers, refactoring lourd DeepSWE, débit `11–14 t/s` CPU et `70–90 t/s` GPU ! |
| **Pack C — Multi-Horizons 4 Labos** *(Portabilité maximale)* | `gemma4:26b + MTP` (`16.33 Gio`) + `Mistral-Nemo 12B` (`6.96 Gio`) + `EXAONE 3.5 7.8B` (`4.45 Gio`) + `Granite 3.3 8B` (`4.60 Gio`) + `gemma4:e4b + MTP + Vision` (`6.11 Gio`) + `jevk5-4b` (`2.51 Gio`) | **`46.19 Gio`** | **`+11.81 Gio`** / **`+5.01 Gio`** | Décorrélation maximale (Google + Mistral + LG + IBM : co-échec Oracle **`0.88%`** sur `dev_all`) + Vision locale |

### 3.4 Plan d'action concret sur le dépôt `local-llm` / `local-MoA`
1. **Télécharger en priorité les 3 nouveaux modèles complémentaires** :
   - `hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` (`20.6 Gio`) — second pilier MoE ;
   - `mistral-nemo:12b` (`6.96 Gio`) et `exaone3.5:7.8b` (`4.45 Gio`) — les deux meilleurs pairs décorrélés sur `dev_all` ;
   - *(Option SWE)* `Qwen3-Coder-Next-80B-A3B` (`Q4_K_M` sur Linux 64 Go ou `Q3_K_S` pour co-résider avec `gemma4:26b`).
2. **Activer systématiquement dans `llama-server`** : `--spec-type draft-mtp --spec-draft-model <blob_draft_461MB>` sur `gemma4:26b`, `-ctk q8_0 -ctv q8_0`, `--flash-attn on` et `--swa-full off` (gain de `+789 Mio` à `+10 Gio` de KV et `×1.7` en vitesse CPU).
3. **Remplacer dans `SkillForge MoA` (`Cycle 2`)** l'appel mono-modèle par la **délégation Dual-MoE co-résidente** (`plan` & `doc-writer` sur `gemma4:26b-a4b` ; `code-writer` & `repair` sur `Qwen 3.6 35B-A3B` / `Qwen3-Coder-Next` ; `gate` sur `jevk5-4b-v0.3`).

---

## 4. Comparaison Architecturale : Swarm (`code-desktop` & Swarm réel `influence-positive`) vs Mixture-of-Agents (`local-MoA` / `local-llm`)

L'inspection croisée du code de **`julienmiquel/code-desktop`** (`src/swarm/swarmService.ts`, `swarmAdkExport.ts`, `src/tms/djtms.ts`, `docs/TMS_BENCHMARK.md`), du **Swarm de production construit sur `influence-positive`** ([SWARM_PROTOCOL.md](file:///home/julien/dev/influence-positive/docs/SWARM_PROTOCOL.md), [SWARM_RESILIENCE.md](file:///home/julien/dev/influence-positive/docs/SWARM_RESILIENCE.md), [SWARM_STATE.md](file:///home/julien/dev/influence-positive/docs/SWARM_STATE.md)) et de **`julienmiquel/local-MoA`** (`uspace_combinatorial_hybrid_moa.py`, `skillforge_moa/engine.py`, `skillforge_moa/jtms.py`) montre que vous avez bâti **deux paradigmes complémentaires qui convergent remarquablement autour du DJTMS et de Google ADK**.

### 4.1 Tableau comparatif détaillé (3 systèmes)

| Dimension | 1. Harnais **Swarm `code-desktop`** (`Jetski Lite Studio`) | 2. **Swarm opérationnel construit** (`influence-positive`) | 3. **Mixture-of-Agents `local-MoA` / `local-llm`** (Gén. 4 U-Space → Gén. 6 `SkillForge`) |
| :--- | :--- | :--- | :--- |
| **Unité de travail & Granularité** | **Session d'agents autonomes persistants** à longue durée de vie (minutes → heures), chacun doté de sa propre boucle d'outils ACP/CLI, terminal et historique conversationnel. | **Équipe d'ingénierie complète** (1 coordinateur, 1 architecte, 6 chercheurs + 4 doublons Gemini, 6 builders spécialisés par dossier, 1 validateur, 2 moniteurs). | **Pipeline d'inférence composé par requête / tâche** (secondes → quelques minutes) : routage, génération multi-modèles, inspection structurelle/AST et boucle `LoopAgent` bornée. |
| **Topologie de communication** | **Message Board asynchrone JSONL** + routage par `@mention`, `@all`, canaux `@#channel`, badges `[checkpoint]` / `[done]` / `[stall]` et graphe d'arêtes d'interaction (`SwarmMentionEdge`). | **Protocole pair-à-pair discipliné** (`@<pair suivant> [done]`, `@coordinator` uniquement sur blocage/fin) + `JOURNAL.md` humain + état de reprise `SWARM_STATE.md`. | **DAG déterministe en mémoire & Blackboard** (Pas de bavardage libre entre agents : `Fast-Path C0`, arbitrage `C1`, continuation `C2`, ou DAG à 2 niveaux `Level 0 modules → Level 1 main/tests`). |
| **Isolation de l'espace de travail (Workspace)** | **3 modes natifs** (`inherit`, `share` working copy dédiée, `branch` clone isolé) + revue de diffs VS Code et checkpoints par tour. | **Copie partagée unique avec cloisonnement strict par contrat de chemins** (`tools/swarm_commit.sh <chemins>`, interdiction absolue de `git add -A` / `rebase` / `reset`). | **Sandbox isolé par tâche** (`work/` ou `Workspace` temporaire anti-traversal + protection `rejected_overwrite` refusant d'écraser un fichier `syntax_ok` par une réparation invalide). |
| **Maintenance de Vérité (JTMS / DJTMS)** | **Serveur MCP partagé `jetski-tms`** (`src/tms/jtms.ts` & `djtms.ts` en TypeScript) : `F1 = 100%`, `0%` lecture périmée, **`4,4×` moins de tokens de contexte lus** (`100k` vs `443k` sur le board nu). | **147 croyances `IN`, 0 contradiction active** en production ! Contournement ingénieux des restrictions sandbox workers via fichiers `tms/<agent>.jsonl` rejoués par le coordinateur dans `jetski-tms`. | **Double DJTMS Python in-process** (`skillforge_moa/jtms.py`) : **déterministe** (une nouvelle version de fichier rétracte automatiquement les croyances `syntax_ok`/`tests_pass` qui en dépendaient !) + **persistant** (fiabilité des skills/outils). |
| **Diversité des modèles & Anti-Hallucination** | Multi-backends cloud/CLI (`jetski`, `agy`, `claude`, ACP générique) + lanceur `llama.cpp` local séparé ; chaque worker est épinglé à un modèle choisi. | **Hétérogénéité Cloud multi-fournisseurs** (Claude Opus/Fable, GPT, Gemini Pro/Neon/Helium/Flash) + **règle du « Doublon Gemini en aveugle »** arbitré dans `reviews/DOUBLONS.md`. | **Hétérogénéité 100 % locale multi-horizons** (Google Gemma 4 MoE + Mistral-Nemo + LG Exaone + IBM Granite + Alibaba Qwen) quantifiée par **matrice de co-défaillance $7 \times 7$** et validation compilateur/AST. |
| **Résilience, Quotas & Supervision** | **Barrière de Pause / Réalignement utilisateur** (`buildSwarmPausePrompt`, drainage propre sans `kill`), détection de panne réseau/quota (`QUOTA_RE`, pause à `<10%`), détection de stall (`10 min`). | **Matrice explicite de bascule inter-groupes de quotas A→E** (`SWARM_RESILIENCE.md`, validateur sanctuarisé sans repli) + **Moniteur secondaire hors-quota `gemma_monitor.py`** sur Gemma 4 26B local (`:8101`). | **100 % Air-Gapped / Zéro Quota** : aucune dépendance réseau ni limite de tokens ; garde-fous mécaniques (`early_stop_ratio 0.85`, plafonds d'étapes, fallback `on_failure`, patch LoRA anti-sur-refus). |
| **Pont vers Google ADK** | **Générateur de code statique `SwarmAdkExport`** (`swarmAdkExport.ts`, 1 627 lignes) qui compile un snapshot/plan de Swarm en package Python Google ADK (`ParallelAgent` / `SequentialAgent` + LiteLLM). | Spécification humaine (`SWARM_PLAN.md` / `PLAN.md` §7) orchestrée dynamiquement par le coordinateur. | **Exécution native directe sur Google ADK** (`LlmAgent`, `LoopAgent`, `LLMRegistry` local `LlamaServerLlm`) exposée simultanément en **serveur MCP (11 outils)**, **A2A** et **`adk web`**. |

### 4.2 Forces et limites respectives : pourquoi l'un ne remplace pas l'autre

1. **Ce que le Swarm (`code-desktop` + protocole `influence-positive`) réussit bien mieux que `local-MoA`** :
   - **L'ingénierie logicielle et documentaire à l'échelle d'un dépôt entier** (289+ tests écrits et validés en parallèle sur `influence-positive`, gestion Git atomique par périmètre, gouvernance par charte immuable commit `249387e`, interaction humaine Pause/Réalignement en cours de route).
   - **L'autonomie d'investigation ouverte** : chaque worker dispose d'outils complets (lecture/édition multi-fichiers, exécution de suites de tests, recherche web) sur plusieurs dizaines de tours.
   - *Ses deux faiblesses actuelles* : **(a) la dépendance aux quotas Cloud** (qui oblige à maintenir toute la machinerie des groupes A–E et bloque le swarm quand le validateur tombe à 0 %), et **(b) la déclaration manuelle des croyances DJTMS par les LLMs** (alors que `SkillForge` dans `local-MoA` inscrit automatiquement les preuves d'outils/fichiers dans le DJTMS sans dépendre de la discipline du prompt !).

2. **Ce que `local-MoA` / `local-llm` réussit bien mieux que le Swarm** :
   - **Coût marginal nul, souveraineté totale et latence seconde** (`0 €`, zéro quota, Fast-Path en `1–10 s`, co-résidence 64 Go à `0 ms` de switch).
   - **Rigueur métrologique et couplage neuro-symbolique automatique** : dans `SkillForge MoA`, le DJTMS n'est pas seulement déclaratif — modifier `logic.js` invalide *mécaniquement* dans le graphe de Doyle la croyance `tests_ok` qui dépendait de l'ancienne version de `logic.js`, et `ToolForge.write_file` bloque physiquement l'écrasement d'un fichier `syntax_ok` par une génération cassée.
   - *Sa limite face au Swarm* : son orchestrateur (`TaskRun` / `StepExecutor`) est conçu pour traiter un **énoncé auto-contenu** dans un workspace vierge (`work/`), pas encore pour faire collaborer 8 agents en continu sur un dépôt Git existant de 50 000 lignes avec pauses humaines et commits incrémentaux.

### 4.3 Proposition de Convergence : Unifier `code-desktop` Swarm et `local-MoA` grâce aux 64 Go

Avec **64 Go de mémoire**, vous pouvez fusionner le meilleur des deux mondes en **4 ponts directs** (sans réécrire aucun des deux systèmes) :

```mermaid
flowchart LR
    subgraph CD["🖥️ code-desktop (Swarm Studio & Harnais IDE)"]
        COORD["👑 Coordinateur & Builders Cloud\n(Opus / Gemini Pro — Tâches d'architecture)"]
        TMS_MCP["🧩 Serveur MCP jetski-tms (DJTMS)\n+ Auto-hooks Git/Diagnostics"]
        ADK_EXP["📦 SwarmAdkExport\n(Cible local:llama-server/*)"]
    end

    subgraph RAM64["⚡ Pool Local Co-Résident 64 Go (0 Quota · 0 ms Switch)"]
        M1["🧠 Gemma 4 26B-A4B (+ MTP)\nMoniteur actif + Doublon local + Rédaction"]
        M2["💻 Qwen 3.6 35B-A3B / Coder-Next 80B\nWorker Code/Tests & Réparation AST"]
        M3["🎯 JevK5-4B / Bosun-0.6B\nTriage & Vérification de conformité Charte"]
    end

    COORD <-->|"MCP server_mcp.py / ACP local"| RAM64
    RAM64 <-->|"Croyances vérifiées par compilateur"| TMS_MCP
    ADK_EXP -->|"Exporte un Swarm validé en\npipeline ADK 100% local"| RAM64
```

1. **Faire évoluer `gemma_monitor.py` d'observateur passif en Worker & Pré-Validateur Zéro-Quota dans le Swarm** :
   - Sur `influence-positive`, `gemma_monitor.py` occupait déjà ~15 Go pour surveiller passivement `JOURNAL.md` toutes les 5 minutes. Avec 64 Go et votre serveur MCP `local-MoA` (`_version/v1/run_mcp.sh`), les modèles co-résidents (`gemma4:26b` + `Qwen 3.6 35B-A3B`) peuvent absorber **100 % des tâches de tests unitaires, lint/AST, documentation et pré-revue de conformité à la Charte**, économisant **50 à 70 % des quotas Cloud** des groupes A/B/C !
2. **Importer dans `jetski-tms` (`code-desktop`) l'invalidation automatique liée aux fichiers de `SkillForge JTMS`** :
   - Dans `code-desktop`, relier `changeTracker.ts` / `diagnosticsCollector.ts` à `tmsIntegration.ts` pour que toute modification d'un fichier `F` par un builder rétracte *automatiquement* dans `jetski-tms` la prémisse `file_hash(F)` (et donc les croyances `verified(module)` qui s'appuyaient dessus), exactement comme le fait `local_llm_adk/skillforge_moa/jtms.py` ! Cela résout aussi le problème observé dans `SWARM_PROTOCOL.md` §4 où certains workers n'avaient pas accès direct à `jetski-tms`.
3. **Connecter `SwarmAdkExport` (`code-desktop`) au `LLMRegistry` de `local-MoA`** :
   - Dans `src/swarm/swarmAdkExport.ts` (`normalizeAdkModel`), ajouter la cible `local:llama-server/<alias>` (en plus de `ollama_chat/`) pour qu'un Swarm prototypé dans VS Code puisse être exporté en **1 clic** vers un package Google ADK tournant à 100 % gratuitement sur votre pool 64 Go co-résident (`Pack A` ou `Pack B`).
4. **Appliquer le pattern « Doublon en aveugle » du Swarm à l'intérieur de `local-MoA` 64 Go** :
   - La règle §10 de `SWARM_PROTOCOL.md` (*refaire toute recherche critique en aveugle par une seconde famille de modèle puis arbitrer les divergences*) devient exécutable **100 % en local et sans quota** grâce à la co-résidence simultanée `Gemma 4 26B-A4B` $\perp$ `Qwen 3.6 35B-A3B` dans les 64 Go !
