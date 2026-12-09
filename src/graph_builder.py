"""
Light-ArGraphRAG: Deterministic-Semantic Heterogeneous Legal Knowledge Graph Builder.
Constructs Law, Article, and Canonical Entity nodes with intra-law, inter-law, and entity edges
at zero generative LLM token cost.
"""

import re
import json
import time
import argparse
import numpy as np
import networkx as nx


INTRA_LAW_PATTERN = re.compile(r"(?:المادة|للمادة|بالمادة|أحكام المادة)\s*\(?(\d+)\)?")


class LightArGraphBuilder:
    def __init__(self, embedder=None, theta_res: float = 0.88):
        self.embedder = embedder
        self.theta_res = theta_res
        self.graph = nx.MultiDiGraph()

    def build(self, articles: list[dict], law_titles: dict[str, str]) -> nx.MultiDiGraph:
        t0 = time.perf_counter()

        # 1. Instantiate Law and Article nodes
        for law_id, title in law_titles.items():
            self.graph.add_node(f"LAW::{law_id}", node_type="Law", title=title)

        for art in articles:
            art_node = f"ART::{art['law_id']}::{art['article_num']}"
            self.graph.add_node(
                art_node,
                node_type="Article",
                law_id=art["law_id"],
                article_num=str(art["article_num"]),
                text=art["text"],
            )
            self.graph.add_edge(art_node, f"LAW::{art['law_id']}", rel="BELONGS_TO")

        # 2. Deterministic Citation Parsing (Intra-law & Inter-law)
        for art in articles:
            src_node = f"ART::{art['law_id']}::{art['article_num']}"
            text = art["text"]

            for match in INTRA_LAW_PATTERN.findall(text):
                dst_node = f"ART::{art['law_id']}::{match}"
                if dst_node != src_node and self.graph.has_node(dst_node):
                    self.graph.add_edge(src_node, dst_node, rel="REFERS_TO_ARTICLE")

            for ext_law_id, ext_title in law_titles.items():
                if ext_law_id != art["law_id"] and ext_title in text:
                    self.graph.add_edge(src_node, f"LAW::{ext_law_id}", rel="CITES_EXTERNAL_LAW")

        # 3. Schema-Guided Entity Canonicalization (Cosine threshold theta_res)
        raw_entities = sorted({ent for art in articles for ent in art.get("entities", [])})
        canonical_map = self._resolve_entities(raw_entities)

        for canon_id in set(canonical_map.values()):
            self.graph.add_node(canon_id, node_type="Entity")

        for art in articles:
            src_node = f"ART::{art['law_id']}::{art['article_num']}"
            for ent in art.get("entities", []):
                canon_id = canonical_map[ent]
                self.graph.add_edge(src_node, canon_id, rel="MENTIONS_ENTITY")

        elapsed = time.perf_counter() - t0
        print(
            f"Built KG in {elapsed:.2f}s | Nodes: {self.graph.number_of_nodes()} | "
            f"Edges: {self.graph.number_of_edges()}"
        )
        return self.graph

    def _resolve_entities(self, raw_entities: list[str]) -> dict[str, str]:
        if not raw_entities:
            return {}
        if self.embedder is None:
            return {e: f"ENT::{i}" for i, e in enumerate(raw_entities)}

        vecs = self.embedder.encode(raw_entities)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs / norms

        mapping = {}
        canon_vecs = []
        canon_ids = []
        for idx, ent in enumerate(raw_entities):
            v = vecs[idx]
            if canon_vecs:
                sims = np.dot(np.vstack(canon_vecs), v)
                best_idx = int(np.argmax(sims))
                if sims[best_idx] >= self.theta_res:
                    mapping[ent] = canon_ids[best_idx]
                    continue
            cid = f"ENT::{len(canon_ids)}"
            canon_vecs.append(v)
            canon_ids.append(cid)
            mapping[ent] = cid
        return mapping


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, required=True)
    parser.add_argument("--theta", type=float, default=0.88)
    args = parser.parse_args()
    with open(args.corpus, "r", encoding="utf-8") as f:
        payload = json.load(f)
    builder = LightArGraphBuilder(theta_res=args.theta)
    builder.build(payload["articles"], payload["law_titles"])
