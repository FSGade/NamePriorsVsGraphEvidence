# NamePriorsVsGraphEvidence

Benchmark construction, bounded-evidence graph-model reduction, evaluation adapters and statistical analysis code for:

> **Disentangling the contributions of intrinsic knowledge and supplied evidence in language models for biomedical discovery**  
> Frederik Steensgaard Gade, Robert R. Kitchen, Ole Lund & Marie Lisandra Zepeda Mendoza

- **Code repository:** `https://github.com/FSGade/NamePriorsVsGraphEvidence`
- **Software licence:** MIT (`LICENSE`; third-party notices in `THIRD_PARTY_NOTICES.md`)
- **Derived data archive:** Zenodo ([10.5281/zenodo.24925777](https://doi.org/10.5281/zenodo.24925777), CC BY 4.0)

---

## 1. System requirements

### Operating systems and Python version
- **Tested operating system:** Linux (Ubuntu 24.04.5 LTS, `x86_64`). All offline statistical, heuristic-baseline, audit and figure-generation scripts are pure Python and run on Linux, macOS and Windows.
- **Tested Python version:** Python `3.13.7`.

### Software dependencies (exact versions used for the manuscript, matching Supplementary Methods 8)
- **CPU analysis, demo & figure reproduction (`environment.yml`):**
  - `python==3.13.7`
  - `numpy==2.3.3`
  - `pandas==2.3.2`
  - `scipy==1.16.1`
  - `matplotlib==3.10.6`
  - `networkx==3.5`
  - `PyYAML==6.0.3`
  - `openpyxl==3.1.5`
- **Graph foundation model & KGE baselines (`environment-gpu.yml`, needed only to re-run ULTRA or PyKEEN inference/training):**
  - `torch==2.8.0` (tested with CUDA `12.8`)
  - `torch-geometric==2.6.1` (`torch-scatter==2.1.2`, `torch-sparse==0.6.18`)
  - `pykeen==1.11.1`
  - ULTRA (`models/ULTRA/`, adapted from `https://github.com/DeepGraphLearning/ULTRA` commit `427966a`, MIT licence)
- **LLM API client (`environment.yml`, needed only to issue new live LLM calls):**
  - `openai==2.41.0`
  - `langchain-openai==1.0.2` (`langchain-core==1.0.4`, `pydantic==2.12.4`)

### Non-standard hardware
- **Offline demo & full reproduction of every manuscript table and figure:** **None.** Runs on any standard desktop CPU ($\ge 8\,\text{GB}$ RAM) in under 5 minutes.
- **Optional model re-execution:** Re-running ULTRA fine-tuning or KGE training requires an NVIDIA GPU ($\ge 24\,\text{GB}$ VRAM; tested on NVIDIA L4 24 GiB GPUs and Intel Xeon Platinum 8488C CPUs). Re-building the graph pickle from the raw 3.2M-triple iKraph subgraph uses $\sim 32\text{--}64\,\text{GB}$ RAM.

---

## 2. Installation guide

```bash
git clone https://github.com/FSGade/NamePriorsVsGraphEvidence.git
cd NamePriorsVsGraphEvidence

# Option A: Conda / Mamba CPU environment (demo + full table/figure reproduction)
conda env create -f environment.yml
conda activate name-priors-kg

# Option B: Conda / Mamba GPU environment (adds PyTorch 2.8, PyG, PyKEEN for ULTRA/KGE runs)
conda env create -f environment-gpu.yml
conda activate name-priors-kg-gpu
```

**Typical install time on a normal desktop computer:**
- CPU environment (`environment.yml`): **1–2 minutes**.
- Full GPU environment (`environment-gpu.yml`): **5–10 minutes**.

---

## 3. Demo (offline, no language-model or GPU access required)

The `demo/` directory provides a self-contained 30-query subset (10 queries per relation across `RAND` and `HARD` regimes and both candidate seeds 42 and 43) with frozen context blocks, sanitized parsed Gemini 3.8 Flash rankings and zero-shot ULTRA-3g scores.

Run the demo and the automated smoke test:

```bash
python3 demo/run_demo.py --out-json outputs/demo_actual.json
python3 tests/test_smoke_demo.py
```

- **Expected output:** Console summary of tie-aware heuristic baselines (`chance`, `context_count`, `training_degree`), condition MRR@20 levels (`PH_NOCTX`, `PH_CTX`, `PHALL_CTX`, `NAME_NOCTX`, `NAME_CTX`, `ULTRA_3g`) and paired bootstrap 95% confidence intervals matching `demo/expected_output/demo_summary.json` exactly (`PASS: demo smoke test matched demo/expected_output/demo_summary.json exactly.`).
- **Expected run time on a normal desktop computer:** **< 2 seconds**.

---

## 4. Instructions for use (full pipeline)

1. **Download the derived data deposit** from Zenodo ([10.5281/zenodo.24925777](https://doi.org/10.5281/zenodo.24925777)), unpack it into `data/zenodo/`, and verify checksums:
   ```bash
   (cd data/zenodo && sha256sum -c MANIFEST.sha256)
   ```
2. **Reproduce all headline numbers, TOST $P$ values, ratio intervals and figures directly from the Zenodo archive (no GPU or API needed):**
   ```bash
   python3 scripts/reproduce_headline_numbers.py --zenodo-dir data/zenodo --out-json outputs/headline_numbers.json
   python3 figures/make_nature_figures.py --zenodo-dir data/zenodo --output-dir outputs/figures
   ```
3. **(Optional) Re-run bounded-evidence ULTRA-3g reranking on a GPU:**
   Download the public checkpoints (`ultra_3g.pth`, `ultra_4g.pth`, `ultra_50g.pth`) from `https://github.com/DeepGraphLearning/ULTRA` into `models/ULTRA/ckpts/`, then run `models/ULTRA/rerank_candidate_sets_restricted_availability.py` (exact command in `docs/REPRODUCE.md`).
4. **(Optional) Query an OpenAI-compatible language model endpoint:**
   `experiments/llm/llm_trackb_eval_with_scoring_mode_refact.py` reads the endpoint URL and API key strictly from environment variables (`LLM_ENDPOINT_URL` and `LLM_API_KEY`, with no default URL or key):
   ```bash
   export LLM_ENDPOINT_URL="<your-openai-compatible-endpoint>"
   export LLM_API_KEY="<your-api-key>"
   python3 -m experiments.llm.llm_trackb_eval_with_scoring_mode_refact \
     --kg-path data/zenodo/split/ikraph_pubmed_random_split.pkl \
     --out-dir outputs/live_llm_run \
     --candidate-jsonl-in data/zenodo/candidates_and_evidence/primary_kc5/candidates_seed42_rand.jsonl \
     --model <model-id> --scoring-mode listwise \
     --temperature 0 --reasoning-effort low --max-completion-tokens 65536 \
     --kh 30 --kc 5 --n-shuffles 3 --include-empty-context
   ```
   **Important note on live LLM calls:** Re-running the LLM evaluator requires the reader's own API credentials and **will not reproduce the paper's numbers exactly**, because closed provider snapshots (Gemini 3.8 Flash, queried in September 2026) cannot be pinned. All reported analyses reproduce deterministically from the sanitized parsed responses in `data/zenodo/flash_parsed_responses/`.

---

## 5. Reproduction of manuscript figures and tables

See **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)** for the complete item-by-item command table covering **Figs 1–4**, **Supplementary Fig. 1** and **Supplementary Tables 1–17**.

---

## How to cite

Please cite the manuscript and the Zenodo derived-data deposit (see `CITATION.cff`), together with the upstream iKraph dataset (Zhang et al., *Nat. Mach. Intell.* **7**, 602–614, 2025; `https://doi.org/10.5281/zenodo.14851275`).
