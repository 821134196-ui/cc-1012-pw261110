"""换代质量门禁：排名一致性、带标签查询指标、双索引对账。

门禁分三层，全部基于确定性数据，可在本地反复跑：

1. **覆盖/新鲜度门禁**：新索引是否已追上主存储（文档集合一致、版本一致）；
2. **空间一致性门禁**：重算向量与物化向量的 L2 误差是否为 0
   （防止把错误编码器的向量装进新索引）；
3. **排名质量门禁**：带标签查询上的 Top-1 命中率 / MRR，以及新旧索引
   的排名重叠度。注意：跨*兼容*空间时排名应高度一致；v1→v2 本就不兼容，
   所以这里比较的是"新索引 vs 新编码器现场重算"，确保新索引自身正确，
   而不是要求 v1、v2 排名相同。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .store import DocumentStore, VectorIndex


@dataclass(frozen=True)
class LabeledQuery:
    query: str
    relevant_doc_ids: Tuple[str, ...]  # 有序：第一个是最佳命中文档


@dataclass
class GateReport:
    """单个租户在单个索引上的一次门禁结果。"""

    tenant: str
    encoder: str
    passed: bool
    # 覆盖/新鲜度
    missing_docs: List[str] = field(default_factory=list)
    stale_docs: List[str] = field(default_factory=list)
    extra_docs: List[str] = field(default_factory=list)
    # 空间一致性
    l2_max: float = 0.0
    l2_failures: List[str] = field(default_factory=list)
    # 排名质量
    top1_accuracy: float = 0.0
    mrr: float = 0.0
    failures: List[str] = field(default_factory=list)

    def summary(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (
            f"[{flag}] 租户={self.tenant} 索引={self.encoder} "
            f"top1={self.top1_accuracy:.2f} mrr={self.mrr:.2f} "
            f"缺失={len(self.missing_docs)} 过期={len(self.stale_docs)} "
            f"多余={len(self.extra_docs)} 空间不一致={len(self.l2_failures)}"
            + (f" :: {'; '.join(self.failures)}" if self.failures else "")
        )


def _rank(index: VectorIndex, query: str, tenant: str, top_k: int) -> List[str]:
    return [doc_id for doc_id, _ in index.search(query, tenant=tenant, top_k=top_k)]


def evaluate_labeled(
    tenant: str,
    index: VectorIndex,
    labeled: Sequence[LabeledQuery],
    *,
    min_top1: float = 0.99,
    min_mrr: float = 0.99,
    l2_tolerance: float = 1e-9,
    store: Optional[DocumentStore] = None,
) -> GateReport:
    """对一个租户跑完整三层门禁。"""
    missing: List[str] = []
    stale: List[str] = []
    extra: List[str] = []
    l2_failures: List[str] = []
    l2_max = 0.0
    failures: List[str] = []

    live = store.live_docs(tenant) if store is not None else []
    live_ids = {d.doc_id for d in live}
    indexed = set(index.doc_ids(tenant))

    if store is not None:
        missing = sorted(live_ids - indexed)
        extra = sorted(indexed - live_ids)
        for doc in live:
            vec_ver = index.vector_version(doc.doc_id)
            if vec_ver is not None and vec_ver != doc.version:
                stale.append(doc.doc_id)
        err = index.l2_error_against  # 局部别名，循环里少一次属性查找
        for doc in live:
            if doc.doc_id in indexed:
                e = err(doc)
                l2_max = max(l2_max, e)
                if e > l2_tolerance:
                    l2_failures.append(doc.doc_id)

    top1_hits = 0
    reciprocal_rank_sum = 0.0
    for lq in labeled:
        order = _rank(index, lq.query, tenant, top_k=max(10, len(live_ids) or 10))
        best = lq.relevant_doc_ids[0]
        if order and order[0] == best:
            top1_hits += 1
        rr = 0.0
        for position, doc_id in enumerate(order, start=1):
            if doc_id in lq.relevant_doc_ids:
                rr = 1.0 / position
                break
        reciprocal_rank_sum += rr

    n = max(1, len(labeled))
    top1 = top1_hits / n
    mrr = reciprocal_rank_sum / n

    if missing:
        failures.append(f"新索引缺少 {len(missing)} 个存活文档（回填未完成）")
    if stale:
        failures.append(f"{len(stale)} 个文档向量版本落后于主存储（双写有缺口）")
    if extra:
        failures.append(f"{len(extra)} 个已删除/不存在的文档仍在索引中（删除未同步）")
    if l2_failures:
        failures.append("物化向量与当前编码器重算结果不一致（编码器版本错配）")
    if top1 < min_top1:
        failures.append(f"Top1 命中率 {top1:.2f} 低于阈值 {min_top1:.2f}")
    if mrr < min_mrr:
        failures.append(f"MRR {mrr:.2f} 低于阈值 {min_mrr:.2f}")

    return GateReport(
        tenant=tenant,
        encoder=index.encoder.name,
        passed=not failures,
        missing_docs=missing,
        stale_docs=sorted(stale),
        extra_docs=extra,
        l2_max=l2_max,
        l2_failures=sorted(l2_failures),
        top1_accuracy=top1,
        mrr=mrr,
        failures=failures,
    )


def rank_agreement(
    tenant: str,
    left: VectorIndex,
    right: VectorIndex,
    queries: Sequence[str],
    *,
    top_k: int = 5,
) -> Dict[str, float]:
    """两个*同编码器*索引之间的排名重叠度（回填正确性的辅助证据）。

    返回 Top-k 重叠率均值与首命中文档一致率。仅当两个索引绑定同一编码器、
    因而处于同一向量空间时才有解释意义；跨编码器调用会直接抛错，避免
    再次制造混用空间。
    """
    if left.encoder.name != right.encoder.name:
        raise ValueError(
            f"排名一致性只能在同空间内比较：{left.encoder.name} vs {right.encoder.name}"
        )
    if not queries:
        return {"topk_overlap": 1.0, "top1_agreement": 1.0}
    overlap_sum = 0.0
    top1_sum = 0.0
    for q in queries:
        lr = _rank(left, q, tenant, top_k)
        rr = _rank(right, q, tenant, top_k)
        overlap_sum += len(set(lr) & set(rr)) / top_k
        if lr[:1] == rr[:1]:
            top1_sum += 1.0
    n = len(queries)
    return {"topk_overlap": overlap_sum / n, "top1_agreement": top1_sum / n}


def reconcile(tenant: str, store: DocumentStore, index: VectorIndex) -> Dict[str, object]:
    """主存储 vs 某个向量索引的全量对账（新增/删除是否两边找齐）。"""
    live = store.live_docs(tenant)
    dead = [d for d in store.all_docs(tenant) if not d.alive]
    live_ids = {d.doc_id for d in live}
    indexed = set(index.doc_ids(tenant))

    version_mismatch = sorted(
        d.doc_id for d in live if (v := index.vector_version(d.doc_id)) is not None and v != d.version
    )
    l2_max = 0.0
    l2_bad: List[str] = []
    for doc in live:
        if doc.doc_id in indexed:
            e = index.l2_error_against(doc)
            l2_max = max(l2_max, e)
            if e > 1e-9:
                l2_bad.append(doc.doc_id)

    return {
        "tenant": tenant,
        "encoder": index.encoder.name,
        "live_count": len(live_ids),
        "indexed_count": len(indexed),
        "missing_in_index": sorted(live_ids - indexed),     # 新增没同步过去
        "resurrected_in_index": sorted(indexed - live_ids),  # 删除后仍残留
        "tombstones_respected": all(d.doc_id not in indexed for d in dead),
        "version_mismatch": version_mismatch,
        "l2_max": l2_max,
        "l2_mismatch": sorted(l2_bad),
        "balanced": live_ids == indexed and not version_mismatch and not l2_bad,
    }
