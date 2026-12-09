"""
Light-ArGraphRAG: Bounded Multi-Relational Graph Traversal & Score Propagation.
"""

import numpy as np
import networkx as nx


class BoundedGraphRetriever:
    def __init__(
        self,
        graph: nx.MultiDiGraph,
        article_ids: list[str],
        article_embeddings: np.ndarray,
        alpha_intra: float = 0.82,
        alpha_inter: float = 0.84,
        gamma: float = 0.35,
        tau_gate: float = 0.18,
    ):
        self.graph = graph
        self.article_ids = article_ids
        self.id_to_idx = {aid: i for i, aid in enumerate(article_ids)}
        norms = np.linalg.norm(article_embeddings, axis=1, keepdims=True) + 1e-12
        self.emb = article_embeddings / norms
        self.alpha_intra = alpha_intra
        self.alpha_inter = alpha_inter
        self.gamma = gamma
        self.tau_gate = tau_gate

    def retrieve(
        self,
        query_vec: np.ndarray,
        dense_ranks: list[str],
        bm25_ranks: list[str],
        top_seeds: int = 4,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[tuple[str, float]]:
        q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-12)

        # 1. Balanced Hybrid Seed Selection (RRF)
        rrf_scores = {}
        for rank, aid in enumerate(dense_ranks[:50], start=1):
            rrf_scores[aid] = rrf_scores.get(aid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, aid in enumerate(bm25_ranks[:50], start=1):
            rrf_scores[aid] = rrf_scores.get(aid, 0.0) + 1.0 / (rrf_k + rank)

        sorted_seeds = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_seeds]
        if not sorted_seeds:
            return []

        max_rrf = sorted_seeds[0][1]
        min_rrf = sorted_seeds[-1][1]
        scores = {}
        for aid, s in sorted_seeds:
            norm_w = 1.0 if max_rrf == min_rrf else 0.85 + 0.15 * ((s - min_rrf) / (max_rrf - min_rrf))
            scores[aid] = norm_w

        # 2. Multi-Relational Local Score Propagation
        for seed_id in [s[0] for s in sorted_seeds]:
            if not self.graph.has_node(seed_id):
                continue
            for _, nbr, data in self.graph.out_edges(seed_id, data=True):
                rel = data.get("rel")
                if rel == "REFERS_TO_ARTICLE":
                    scores[nbr] = max(scores.get(nbr, 0.0), self.alpha_intra)
                elif rel == "CITES_EXTERNAL_LAW":
                    law_articles = [
                        u for u, _, d in self.graph.in_edges(nbr, data=True) if d.get("rel") == "BELONGS_TO"
                    ]
                    if law_articles:
                        best_ext = max(
                            law_articles,
                            key=lambda a: float(np.dot(q_norm, self.emb[self.id_to_idx[a]])),
                        )
                        scores[best_ext] = max(scores.get(best_ext, 0.0), self.alpha_inter)
                elif rel == "MENTIONS_ENTITY":
                    linked_articles = [
                        u for u, _, d in self.graph.in_edges(nbr, data=True) if d.get("rel") == "MENTIONS_ENTITY"
                    ]
                    for cand in linked_articles:
                        if cand == seed_id:
                            continue
                        sim = float(np.dot(q_norm, self.emb[self.id_to_idx[cand]]))
                        delta = self.gamma * sim
                        if delta > self.tau_gate:
                            scores[cand] = max(scores.get(cand, 0.0), delta)

        # 3. Top-K Ranking
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
