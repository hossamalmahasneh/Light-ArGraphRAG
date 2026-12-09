# Light-ArGraphRAG: A Lightweight Deterministic–Semantic GraphRAG Architecture for Arabic Statutory Corpora

Official implementation and benchmark artifacts for the manuscript:
> **The Light-ArGraphRAG Framework: A Lightweight and Deterministic-Semantic Architecture for Graph-Based Retrieval-Augmented Generation in Arabic Legislative Texts**

## Overview
**Light-ArGraphRAG** addresses two core bottlenecks in deploying Graph-based Retrieval-Augmented Generation (GraphRAG) over Arabic legal and enterprise corpora:
1. **Zero-Token Offline Indexing:** Eliminates generative LLM API costs and cloud privacy exposure by constructing a 100% connected heterogeneous legal knowledge graph (**4,427 nodes**, **10,912 edges**, **0 isolated nodes**) across **3,737 Jordanian statutory articles** in **3.97 seconds** on a standard CPU.
2. **Deterministic–Semantic Graph Construction:** Combines rule-based intra-law (`REFERS_TO_ARTICLE`) and inter-law (`CITES_EXTERNAL_LAW`) citation parsing with schema-guided entity canonicalization using `BAAI/bge-m3` embeddings ($\theta_{\text{res}} = 0.88$).
3. **Bounded Multi-Relational Traversal:** Propagates relevance scores from balanced hybrid seeds (`BM25 + FAISS RRF`) across statutory citation edges and semantically gated entity bridges ($\gamma = 0.35, \tau_{\text{gate}} = 0.18$), achieving **70.0% Full-Hop Coverage** (`Recall@5 = 0.84`) at **2.68× lower latency** than Personalized PageRank (`101.92 ms` vs. `272.78 ms`).

## Repository Structure
```text
Light-ArGraphRAG/
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── graph_builder.py              # Structural chunking, citation parsing & BGE-M3 entity resolution
│   ├── bounded_retriever.py          # Hybrid seed selection & bounded local score propagation
│   └── evaluate_baselines.py         # Benchmark evaluation & Wilcoxon signed-rank significance tests
└── data/
    ├── corpus_sources.md             # 13 Jordanian statutes metadata & official legislative sources
    └── leak_free_benchmark_sample.json  # Sample queries from the Leak-Free Naturalistic Benchmark (n=50)
```

## Quick Start
```bash
git clone https://github.com/hossamalmahasneh/Light-ArGraphRAG.git
cd Light-ArGraphRAG
pip install -r requirements.txt
python src/graph_builder.py --corpus data/statutes_processed.json --theta 0.88
python src/evaluate_baselines.py --benchmark data/leak_free_benchmark_sample.json
```

## Key Benchmark Results (Leak-Free Multi-Hop QA, $n = 50$)
| Retrieval System | Recall@5 | MRR@5 | Full-Hop Cov.@5 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Naive Vector RAG (FAISS) | 0.570 | 0.950 | 0.18 | 29.26 |
| Hybrid RAG (BM25 + FAISS RRF) | 0.590 | 0.984 | 0.18 | 67.21 |
| Vanilla GraphRAG (Entity-Only) | 0.600 | 0.920 | 0.24 | 33.98 |
| HippoRAG-style PPR Baseline | 0.880 | 0.883 | 0.80 | 272.78 |
| **Light-ArGraphRAG (Ours)** | **0.840** | **0.847** | **0.70** | **101.92** |

## Citation
```bibtex
@article{almahasneh2026lightargraphrag,
  title={The Light-ArGraphRAG Framework: A Lightweight and Deterministic-Semantic Architecture for Graph-Based Retrieval-Augmented Generation in Arabic Legislative Texts},
  author={Almahasneh, Hossam},
  journal={Knowledge-Based Systems},
  year={2026}
}
```
