"""临时实验：在演示语料上找 v1/v2 排名分歧的查询（回滚剧本用）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vector_migration.encoders import get_encoder, cosine
from demo import corpus

v1, v2 = get_encoder("v1"), get_encoder("v2")

CANDIDATE_QUERIES = [
    "smartphone camera", "phone battery", "laptop battery life",
    "wireless headphones", "monitor screen", "portable ssd storage",
    "keyboard typing", "mouse sensor", "gaming performance",
    "python concurrency", "rust memory", "database transaction",
    "stream processing", "nearest neighbor search", "embedding training",
    "kubernetes scheduling", "camera review", "usb-c backup speed",
    "ergonomic desk", "rgb lighting",
]


def rank(enc, query, docs):
    qv = enc.encode(query)
    scored = sorted(
        ((cosine(qv, enc.encode(text)), did) for did, text in docs),
        key=lambda p: (-p[0], p[1]),
    )
    return scored


for tenant, docs in [("tenant-a", corpus.TENANT_A_DOCS), ("tenant-b", corpus.TENANT_B_DOCS)]:
    print(f"== {tenant} ==")
    for q in CANDIDATE_QUERIES:
        r1 = rank(v1, q, docs)
        r2 = rank(v2, q, docs)
        if r1[0][1] != r2[0][1]:
            print(
                f"分歧查询 {q!r}:\n"
                f"  v1 top3: {[(d, round(s, 3)) for s, d in r1[:3]]}\n"
                f"  v2 top3: {[(d, round(s, 3)) for s, d in r2[:3]]}"
            )
