# Third-Party Notices

This repository is licensed under the MIT License (`LICENSE`). It includes one modified third-party software component whose upstream licence is also MIT-compatible:

## ULTRA (`models/ULTRA/`)

- **Upstream project:** ULTRA — *Towards Foundation Models for Knowledge Graph Reasoning* (Galkin et al., ICLR 2024)
- **Upstream repository:** https://github.com/DeepGraphLearning/ULTRA (commit `427966ad8ed60420eef034063d44f3153addff90`)
- **Copyright & licence:** Copyright (c) 2023 MilaGraph, licensed under the **MIT License** (full text preserved in `models/ULTRA/LICENSE`).
- **Modifications made for this study:**
  1. Added `models/ULTRA/rerank_candidate_sets_restricted_availability.py` and `models/ULTRA/kge.py` to evaluate ULTRA checkpoints and PyKEEN embedding baselines on frozen 20-way candidate sets under bounded one-hop union and candidate-specific context subgraphs (`--graph_mode context_restricted`), with optional exact query-edge removal, isolated-node retention (`--allow_empty_context`), and full-versus-local relation graphs.
  2. Added `models/ULTRA/script/run_custom.py` and `models/ULTRA/config/transductive/inference_custom.yaml` to support custom pickled `KnowledgeGraph` splits and restartable multi-GPU DDP fine-tuning (`torch.autocast` bfloat16).
  3. Adapted `models/ULTRA/ultra/{base_nbfnet,datasets,layers,models,util}.py` for PyTorch 2.8 / Python 3.13 compatibility and custom dataset loading.

## Upstream Dataset Attribution (not vendored in this code repository)

The derived benchmark data deposited on Zenodo (https://doi.org/10.5281/zenodo.24925777) are built from **iKraph**:
- Zhang, Y. et al. A comprehensive large-scale biomedical knowledge graph for AI-powered data-driven biomedical research. *Nat. Mach. Intell.* **7**, 602–614 (2025). https://doi.org/10.1038/s42256-025-01014-w
- Upstream dataset: https://doi.org/10.5281/zenodo.14851275, licensed under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
