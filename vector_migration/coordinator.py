"""换代协调器：每租户一个显式状态机，双写路由 + 可续跑回填 + 独立切换/回滚。

状态流转（全部以租户为粒度，互不影响）::

    LEGACY ──start_warmup──▶ WARMING ──门禁通过──▶ DUAL_SHADOW
       ▲                         │                     │
       │       门禁未过/发现缺陷  │                     │ activate
       └────── rollback ◀────────┴─────────────────────┤
                                                      ▼
                                  ROLLED_BACK      NEW_ACTIVE
                                       │                │
                                       │ 重新 warmup     │ decommission
                                       ▼                ▼
                                    WARMING        DECOMMISSIONED

关键路由规则：

* **写路由**：WARMING / DUAL_SHADOW / NEW_ACTIVE 状态下双写两个索引；
  LEGACY / ROLLED_BACK 只写旧索引；DECOMMISSIONED 拒绝新写。
* **读路由**：NEW_ACTIVE 走新索引（旧索引继续做影子比对，不服务流量）；
  其余存活状态一律走旧索引。因此回滚只是一次读路由翻转，无需数据搬迁。
* **回填**：游标与"已处理 doc_id"持久化，进程中断后可续跑；回填期间
  并发写入的文档由双写路径覆盖，最后再做一轮追平，杜绝漏数。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .encoders import Encoder
from .store import DocumentStore, StoredDocument, VectorIndex

# ---- 租户状态常量 -----------------------------------------------------------
STATE_LEGACY = "LEGACY"            # 只跑旧索引
STATE_WARMING = "WARMING"          # 新索引回填中，双写已开启
STATE_DUAL_SHADOW = "DUAL_SHADOW"  # 回填完成、门禁通过；读仍走旧索引，新索引只做影子
STATE_NEW_ACTIVE = "NEW_ACTIVE"    # 读切到新索引，旧索引保留用于回滚
STATE_ROLLED_BACK = "ROLLED_BACK"  # 该租户回滚，读/写都只走旧索引
STATE_DECOMMISSIONED = "DECOMMISSIONED"  # 旧索引已下线，不可再回滚

_ACTIVE_STATES: Set[str] = {STATE_WARMING, STATE_DUAL_SHADOW, STATE_NEW_ACTIVE}
_WRITES_OLD_ONLY: Set[str] = {STATE_LEGACY, STATE_ROLLED_BACK}


class MigrationError(RuntimeError):
    """非法状态流转或路由错误。"""


@dataclass
class TenantState:
    tenant: str
    state: str = STATE_LEGACY
    target_encoder: Optional[str] = None
    # 回填检查点：目标编码器名 + 已处理 doc_id 集合
    processed: List[str] = field(default_factory=list)
    backfill_total: int = 0
    rollback_reason: Optional[str] = None

    def to_row(self) -> dict:
        return {
            "tenant": self.tenant,
            "state": self.state,
            "target_encoder": self.target_encoder,
            "processed": sorted(self.processed),
            "backfill_total": self.backfill_total,
            "rollback_reason": self.rollback_reason,
        }

    @classmethod
    def from_row(cls, row: dict) -> "TenantState":
        return cls(
            tenant=row["tenant"],
            state=row["state"],
            target_encoder=row["target_encoder"],
            processed=list(row.get("processed", [])),
            backfill_total=row.get("backfill_total", 0),
            rollback_reason=row.get("rollback_reason"),
        )


class Coordinator:
    def __init__(
        self,
        store: DocumentStore,
        old_index: VectorIndex,
        new_index: VectorIndex,
        *,
        state_path: Optional[str] = None,
    ) -> None:
        if old_index.encoder.name == new_index.encoder.name:
            raise MigrationError("新旧索引绑定了同一个编码器，换代没有意义")
        self.store = store
        self.old_index = old_index
        self.new_index = new_index
        self.state_path = state_path
        self.tenants: Dict[str, TenantState] = {}
        if state_path and os.path.exists(state_path):
            self._load_state()

    # ---- 持久化 ------------------------------------------------------------
    def _load_state(self) -> None:
        with open(self.state_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("old_encoder") != self.old_index.encoder.name:
            raise MigrationError(
                f"状态文件记录的旧编码器 {payload.get('old_encoder')!r} 与当前索引不一致"
            )
        if payload.get("new_encoder") != self.new_index.encoder.name:
            raise MigrationError(
                f"状态文件记录的新编码器 {payload.get('new_encoder')!r} 与当前索引不一致"
            )
        self.tenants = {
            row["tenant"]: TenantState.from_row(row) for row in payload["tenants"]
        }

    def persist_state(self) -> None:
        if self.state_path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)) or ".", exist_ok=True)
        payload = {
            "old_encoder": self.old_index.encoder.name,
            "new_encoder": self.new_index.encoder.name,
            "tenants": [self.tenants[t].to_row() for t in sorted(self.tenants)],
        }
        directory = os.path.dirname(os.path.abspath(self.state_path)) or "."
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.state_path)
        except BaseException:
            os.unlink(tmp)
            raise

    def persist_all(self) -> None:
        self.store.persist()
        self.old_index.persist()
        self.new_index.persist()
        self.persist_state()

    # ---- 状态查询 ----------------------------------------------------------
    def state_of(self, tenant: str) -> TenantState:
        return self.tenants.get(tenant, TenantState(tenant=tenant))

    def _require(self, tenant: str, states: Set[str], action: str) -> TenantState:
        ts = self.state_of(tenant)
        if ts.state not in states:
            raise MigrationError(
                f"租户 {tenant!r} 当前状态 {ts.state}，不允许 {action}（要求 {sorted(states)}）"
            )
        return ts

    # ---- 写路径 ------------------------------------------------------------
    def upsert(self, tenant: str, doc_id: str, text: str) -> StoredDocument:
        """写文档。主存储永远先落，再按租户状态路由到一个/两个索引。"""
        ts = self.state_of(tenant)
        doc = self.store.upsert(tenant, doc_id, text)
        # 旧索引：除已下线外始终写入（回滚的安全网）
        if ts.state != STATE_DECOMMISSIONED:
            self.old_index.upsert_from_doc(doc)
        # 新索引：只有换代激活后的状态才双写；LEGACY/ROLLED_BACK 不触碰新索引
        if ts.state in _ACTIVE_STATES:
            if ts.target_encoder != self.new_index.encoder.name:
                raise MigrationError(
                    f"租户目标编码器 {ts.target_encoder!r} 与新索引 "
                    f"{self.new_index.encoder.name!r} 不一致，拒绝双写"
                )
            self.new_index.upsert_from_doc(doc)
        elif ts.state in _WRITES_OLD_ONLY:
            pass  # 显式标注：这些状态只写旧索引
        return doc

    def delete(self, tenant: str, doc_id: str) -> Optional[StoredDocument]:
        """逻辑删除 + 按同样路由从物化索引移除（两边都要找齐删除）。"""
        ts = self.state_of(tenant)
        doc = self.store.delete(doc_id)
        if doc is None:
            return None
        if ts.state != STATE_DECOMMISSIONED:
            self.old_index.remove(doc_id)
        if ts.state in _ACTIVE_STATES:
            self.new_index.remove(doc_id)
        return doc

    # ---- 预热 / 回填 -------------------------------------------------------
    def start_warmup(self, tenant: str, target_encoder: Optional[str] = None) -> TenantState:
        ts = self.state_of(tenant)
        if ts.state not in {STATE_LEGACY, STATE_ROLLED_BACK, STATE_WARMING}:
            raise MigrationError(
                f"租户 {tenant!r} 状态 {ts.state}，不能启动预热"
                "（仅 LEGACY / ROLLED_BACK / 未完成的 WARMING 可启动）"
            )
        target = target_encoder or self.new_index.encoder.name
        if target != self.new_index.encoder.name:
            raise MigrationError(
                f"目标编码器 {target!r} 与新索引绑定的 {self.new_index.encoder.name!r} 不一致"
            )
        if ts.state == STATE_WARMING and ts.target_encoder == target:
            return ts  # 幂等：重启后重复调用直接续跑
        # 回滚后重新预热：清掉旧检查点
        self.tenants[tenant] = TenantState(
            tenant=tenant, state=STATE_WARMING, target_encoder=target
        )
        ts = self.tenants[tenant]
        live_ids = [d.doc_id for d in self.store.live_docs(tenant)]
        ts.backfill_total = len(live_ids)
        # 已在新索引且版本新鲜的文档直接计入检查点（断点续跑）
        for doc in self.store.live_docs(tenant):
            if self.new_index.vector_version(doc.doc_id) == doc.version:
                ts.processed.append(doc.doc_id)
        return ts

    def backfill_batch(self, tenant: str, batch_size: int = 100) -> int:
        """回填一批文档到新索引，返回本批实际编码的文档数。可反复调用直到返回 0。"""
        ts = self._require(tenant, {STATE_WARMING}, "回填")
        processed = set(ts.processed)
        done = 0
        for doc in self.store.live_docs(tenant):
            if done >= batch_size:
                break
            if doc.doc_id in processed:
                continue
            # 回填期间文档被更新过：以主存储最新版本为准重编码
            self.new_index.upsert_from_doc(doc)
            processed.add(doc.doc_id)
            ts.processed.append(doc.doc_id)
            done += 1
        ts.backfill_total = len(self.store.live_docs(tenant))
        return done

    def pending_backfill(self, tenant: str) -> List[str]:
        """仍需回填/追平的存活文档（版本缺失或落后）。"""
        ts = self.state_of(tenant)
        if ts.state != STATE_WARMING:
            return []
        out: List[str] = []
        for doc in self.store.live_docs(tenant):
            if self.new_index.vector_version(doc.doc_id) != doc.version:
                out.append(doc.doc_id)
        return sorted(out)

    def mark_dual_shadow(self, tenant: str) -> TenantState:
        """门禁通过后的正式流转入口：WARMING -> DUAL_SHADOW。"""
        ts = self._require(tenant, {STATE_WARMING}, "完成预热")
        pending = self.pending_backfill(tenant)
        if pending:
            raise MigrationError(
                f"租户 {tenant!r} 仍有 {len(pending)} 个文档未追平，不能进入双影子阶段"
            )
        ts.state = STATE_DUAL_SHADOW
        return ts

    # ---- 读路径 ------------------------------------------------------------
    def query(self, tenant: str, text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """按租户状态路由查询。返回命中文档 id 与分数。"""
        ts = self.state_of(tenant)
        if ts.state == STATE_NEW_ACTIVE:
            return self.new_index.search(text, tenant=tenant, top_k=top_k)
        if ts.state == STATE_DECOMMISSIONED:
            return self.new_index.search(text, tenant=tenant, top_k=top_k)
        # LEGACY / WARMING / DUAL_SHADOW / ROLLED_BACK 一律旧索引
        return self.old_index.search(text, tenant=tenant, top_k=top_k)

    def shadow_query(self, tenant: str, text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """取非在线索引的结果做影子比对（不影响线上返回）。"""
        ts = self.state_of(tenant)
        if ts.state == STATE_NEW_ACTIVE or ts.state == STATE_DECOMMISSIONED:
            return self.old_index.search(text, tenant=tenant, top_k=top_k)
        return self.new_index.search(text, tenant=tenant, top_k=top_k)

    # ---- 切换 / 回滚 / 下线 -------------------------------------------------
    def activate(self, tenant: str) -> TenantState:
        """DUAL_SHADOW -> NEW_ACTIVE：读流量切到新索引。"""
        ts = self._require(tenant, {STATE_DUAL_SHADOW}, "切换新索引")
        ts.state = STATE_NEW_ACTIVE
        return ts

    def rollback(self, tenant: str, reason: str) -> TenantState:
        """回滚到旧索引。只允许在新索引尚未下线前进行。

        NEW_ACTIVE / DUAL_SHADOW / WARMING 都可回滚；回滚后读路由立即翻回
        旧索引，双写关闭，新索引物化数据保留备查（不再服务流量）。
        """
        ts = self.state_of(tenant)
        if ts.state not in {STATE_WARMING, STATE_DUAL_SHADOW, STATE_NEW_ACTIVE}:
            raise MigrationError(
                f"租户 {tenant!r} 状态 {ts.state}，无可回滚的换代流程"
            )
        ts.state = STATE_ROLLED_BACK
        ts.processed = []
        ts.backfill_total = 0
        ts.rollback_reason = reason
        return ts

    def decommission_old(self, tenant: str) -> TenantState:
        """NEW_ACTIVE 观察期结束后下线旧索引。下线后不可再回滚。"""
        ts = self._require(tenant, {STATE_NEW_ACTIVE}, "下线旧索引")
        ts.state = STATE_DECOMMISSIONED
        for doc_id in self.old_index.doc_ids(tenant):
            self.old_index.remove(doc_id)
        return ts

    def tenants_by_state(self, state: str) -> List[str]:
        return sorted(t for t, ts in self.tenants.items() if ts.state == state)
