"""临时实验：验证同空间 vs 混用空间的排名质量。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vector_migration.encoders import get_encoder, cosine

DOCS = [
    ("d1", "apple iphone 15 pro smartphone camera review"),
    ("d2", "best android phone smartphone battery life comparison"),
    ("d3", "wireless bluetooth earbuds headphones noise cancelling"),
    ("d4", "over ear headphones studio monitor audio review"),
    ("d5", "python rust golang backend programming language tutorial"),
    ("d6", "distributed systems database consensus engineering blog"),
    ("d7", "chocolate cake dessert recipe baking kitchen"),
    ("d8", "sourdough bread pizza dough baking recipe"),
]
QUERIES = [
    ("smartphone camera review", "d1"),
    ("headphones noise cancelling earbuds", "d3"),
    ("backend programming language tutorial", "d5"),
    ("baking dessert cake recipe", "d7"),
]


def rank(query, enc_q, enc_d, docs):
    qv = enc_q.encode(query)
    scored = [(cosine(qv, enc_d.encode(text)), did) for did, text in docs]
    scored.sort(reverse=True)
    return [did for _, did in scored]


def main() -> None:
    v1, v2 = get_encoder("v1"), get_encoder("v2")
    for label, eq, ed in [
        ("同空间 v1/v1", v1, v1),
        ("同空间 v2/v2", v2, v2),
        ("混用 v2查询/v1文档", v2, v1),
        ("混用 v1查询/v2文档", v1, v2),
    ]:
        top1 = 0
        ranks = []
        for q, gold in QUERIES:
            order = rank(q, eq, ed, DOCS)
            pos = order.index(gold) + 1
            ranks.append(pos)
            if pos == 1:
                top1 += 1
        print(f"{label:<22} top1={top1}/{len(QUERIES)}  gold排名={ranks}")

    # 看一下相似度数值分布：同空间相关文档 vs 跨空间
    q = "smartphone camera review"
    qv1, qv2 = v1.encode(q), v2.encode(q)
    print("\n查询:", q)
    for did, text in DOCS[:3]:
        print(
            f"  {did}: v1·v1={cosine(qv1, v1.encode(text)):+.4f}"
            f"  v2·v2={cosine(qv2, v2.encode(text)):+.4f}"
            f"  混用v2q·v1d={cosine(qv2, v1.encode(text)):+.4f}"
        )


if __name__ == "__main__":
    main()
