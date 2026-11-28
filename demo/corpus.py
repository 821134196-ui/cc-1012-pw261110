"""演示语料：两个租户、两个主题域，外加带标签的评测查询。

数据全部硬编码、确定性，便于本地反复复现。租户 A 是电商商品库，
租户 B 是技术文档库，二者物理隔离（检索时按 tenant 过滤）。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from vector_migration.evaluate import LabeledQuery

# (doc_id, text)
TENANT_A_DOCS: List[Tuple[str, str]] = [
    ("a-01", "apple iphone 15 pro smartphone camera review titanium frame"),
    ("a-02", "apple iphone 15 standard smartphone battery life dual camera"),
    ("a-03", "samsung galaxy s24 android smartphone screen camera comparison"),
    ("a-04", "google pixel 8 android smartphone photography software features"),
    ("a-05", "wireless bluetooth earbuds noise cancelling headphones review"),
    ("a-06", "over ear studio headphones monitor audio mixing reference"),
    ("a-07", "gaming laptop rtx graphics card performance review 2024"),
    ("a-08", "ultrabook business laptop lightweight battery life comparison"),
    ("a-09", "mechanical keyboard rgb hotswap switches typing review"),
    ("a-10", "wireless mouse ergonomic office productivity sensor"),
    ("a-11", "4k monitor hdr screen color accuracy desk setup"),
    ("a-12", "external ssd portable storage usb-c speed backup"),
]

TENANT_B_DOCS: List[Tuple[str, str]] = [
    ("b-01", "python asyncio event loop concurrency tutorial coroutine"),
    ("b-02", "python type hints mypy static checking dataclass guide"),
    ("b-03", "rust ownership borrowing lifetimes memory safety explained"),
    ("b-04", "rust async tokio runtime executor scheduling internals"),
    ("b-05", "distributed database consensus raft protocol replication"),
    ("b-06", "transaction isolation levels mvcc snapshot conflict retry"),
    ("b-07", "kafka stream processing partition offset consumer group"),
    ("b-08", "vector index approximate nearest neighbor hnsw recall"),
    ("b-09", "embedding model fine tuning contrastive loss retrieval"),
    ("b-10", "kubernetes pod scheduling resource quota namespace guide"),
]

# 带标签查询：relevant_doc_ids 第一个为最佳命中
TENANT_A_LABELED: List[LabeledQuery] = [
    LabeledQuery("apple iphone titanium pro camera", ("a-01", "a-02")),
    LabeledQuery("noise cancelling wireless earbuds", ("a-05",)),
    LabeledQuery("lightweight business laptop battery", ("a-08", "a-07")),
    LabeledQuery("mechanical keyboard switches", ("a-09",)),
    LabeledQuery("hdr 4k monitor color", ("a-11",)),
]

TENANT_B_LABELED: List[LabeledQuery] = [
    LabeledQuery("python asyncio event loop coroutine", ("b-01",)),
    LabeledQuery("python static type checking", ("b-02",)),
    LabeledQuery("rust ownership memory safety", ("b-03",)),
    LabeledQuery("raft consensus replication database", ("b-05",)),
    LabeledQuery("approximate nearest neighbor vector recall", ("b-08",)),
    LabeledQuery("contrastive fine tuning embedding retrieval", ("b-09",)),
]

LABELED: Dict[str, List[LabeledQuery]] = {
    "tenant-a": TENANT_A_LABELED,
    "tenant-b": TENANT_B_LABELED,
}

# 预热期间持续写入的增量文档（模拟文档继续写入，不允许停服）
TENANT_A_INCREMENTS: List[Tuple[str, str]] = [
    ("a-13", "foldable smartphone hinge durability review comparison"),
    ("a-14", "budget android phone battery camera value guide"),
]

TENANT_B_INCREMENTS: List[Tuple[str, str]] = [
    ("b-11", "grpc streaming service mesh load balancing retries"),
    ("b-12", "parquet columnar storage compression analytics query"),
]

# 预热期间的删除（模拟删除也要两边找齐）
DELETED_DOCS = {"tenant-a": "a-10", "tenant-b": "b-07"}

# 影子流量回归集：这些查询上两个编码器的首命中文档不同。
# 用于演示 NEW_ACTIVE 之后线上质量回归 -> 单租户回滚。
# 注意：剧本在运行时捕获旧索引基线，不硬编码 doc_id，因为预热阶段还有
# 增量写入与删除（见 run_demo.py 的 stage_rollback）。
SHADOW_REGRESSION_A = [
    "ergonomic desk",
    "rgb lighting",
]


def all_seed_docs() -> List[Tuple[str, str, str]]:
    return [("tenant-a", did, text) for did, text in TENANT_A_DOCS] + [
        ("tenant-b", did, text) for did, text in TENANT_B_DOCS
    ]
