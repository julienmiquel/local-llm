# 🧠 `local-llm` — Bancs de Benchmark Multi-Instances (Apple Silicon 48/64 Go & Linux DDR4)

Suite légère et autonome (`Python 3.9+` stdlib uniquement, zéro dépendance `pip`) pour profiler les modèles GGUF locaux (`llama.cpp` & `Ollama`), mesurer la bande passante mémoire effective, évaluer l'accélération spéculative `draft-mtp` (Gemma 4) et tester les **paliers de co-résidence multi-modèles (21 → 29 → 39 → 50 Gio)** sur :
- **Mac M1 Max 64 Go** (`--profile m1max-64gb`)
- **Mac 48 Go** (`--profile mac-48gb`)
- **Station Linux DDR4** (`--profile linux-ddr4`)

---

## 🚀 Exécution Rapide sur Mac M1 Max 64 Go & Mac 48 Go

```bash
git clone https://github.com/julienmiquel/local-llm.git
cd local-llm/instances_bench
```

### 1. Sur le **Mac M1 Max 64 Go**
```bash
# Vérifie llama.cpp (Homebrew), règle iogpu.wired_limit_mb=55296 (54 Gio) et tire le socle commun
# (Ajoutez --with-80b pour inclure Qwen3-Coder-Next 80B-A3B Q4_K_M)
./prepare_mac_instance.sh --profile m1max-64gb --tune-metal

# Lance les 4 phases (llama-bench, llama-server + MTP, et co-résidence jusqu'à 50 Gio)
caffeinate -dimsu python3 run_instance_benchmark.py --profile m1max-64gb
```

### 2. Sur le **Mac 48 Go**
```bash
# Règle iogpu.wired_limit_mb=40960 (40 Gio) et complète uniquement les modèles manquants
./prepare_mac_instance.sh --profile mac-48gb --tune-metal

# Détecte ~/.ollama/models ET ~/PRIVATE/local-llm/models/gguf sans re-télécharger
caffeinate -dimsu python3 run_instance_benchmark.py \
  --profile mac-48gb \
  --extra-models-dir "$HOME/PRIVATE/local-llm/models/gguf"
```

### 3. Agrégation Comparative des Instances
Copiez les fichiers `output_instances/latest_*.json` dans le même dossier puis exécutez :
```bash
python3 compare_instances.py \
  output_instances/latest_m1max-64gb.json \
  output_instances/latest_mac-48gb.json \
  --out output_instances/comparatif_m1max64_vs_mac48.md
```

---

## 📂 Contenu du Dépôt

- [`instances_bench/`](instances_bench/) : Kit multi-instances macOS Metal / Linux ([guide détaillé](instances_bench/README_MAC_INSTANCES.md)).
- [`benchmark_64gb_capacity.py`](benchmark_64gb_capacity.py) : Audit binaire GGUF v3 complet, test KV `q8_0` vs `f16` et modélisation de capacité 64 Go.
- [`benchmark_compare_3_targets.py`](benchmark_compare_3_targets.py) : Comparatif 3 cibles matérielles × 3 packs Mixture-of-Agents sur 4 workloads.
- [`benchmark_llamacpp.py`](benchmark_llamacpp.py) & [`benchmark_all_models.py`](benchmark_all_models.py) : Bancs de référence `llama.cpp` et `Ollama`.
- [`output_64gb/`](output_64gb/) : Rapports de synthèse 64 Go, matrices de supportabilité et comparaison architecturale Swarm (`code-desktop`) vs Mixture-of-Agents (`local-MoA`).
