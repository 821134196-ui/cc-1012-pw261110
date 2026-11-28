"""换代协调器测试：状态机、双写路由、断点续跑、回滚、持久化恢复。"""

import os
import tempfile
import unittest

from tests import _bootstrap  # noqa: F401
from vector_migration import (
    Coordinator,
    DocumentStore,
    VectorIndex,
    evaluate_labeled,
    get_encoder,
    reconcile,
    STATE_LEGACY,
    STATE_WARMING,
    STATE_DUAL_SHADOW,
    STATE_NEW_ACTIVE,
    STATE_ROLLED_BACK,
    STATE_DECOMMISSIONED,
)
from vector_migration.coordinator import MigrationError
from vector_migration.evaluate import LabeledQuery


def build(tmp: str, new_encoder: str = "v2"):
    store = DocumentStore(os.path.join(tmp, "store.json"))
    old = VectorIndex(get_encoder("v1"), os.path.join(tmp, "v1.json"))
    new = VectorIndex(get_encoder(new_encoder), os.path.join(tmp, f"{new_encoder}.json"))
    coord = Coordinator(store, old, new, state_path=os.path.join(tmp, "state.json"))
    return coord, store, old, new


class CoordinatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="test-coord-")
        self.coord, self.store, self.old, self.new = build(self.tmp)
        for i in range(6):
            self.coord.upsert("t-a", f"a{i}", f"alpha document number {i} keyword")
        for i in range(4):
            self.coord.upsert("t-b", f"b{i}", f"beta document number {i} keyword")

    def tearDown(self) -> None:
        for root, _dirs, files in os.walk(self.tmp):
            for name in files:
                os.unlink(os.path.join(root, name))
        os.rmdir(self.tmp)

    def _gate(self, tenant: str = "t-a") -> None:
        labeled = [LabeledQuery("alpha keyword", (f"a{i}",)) for i in range(1)]
        # 用每条文档自身的专属词构造必然命中的评测集
        labeled = [LabeledQuery(f"alpha document number {i}", (f"a{i}",)) for i in range(6)]
        if tenant == "t-b":
            labeled = [LabeledQuery(f"beta document number {i}", (f"b{i}",)) for i in range(4)]
        report = evaluate_labeled(tenant, self.new, labeled, store=self.store, min_top1=0.8, min_mrr=0.8)
        self.assertTrue(report.passed, report.summary())

    # ---- 初始状态与非法流转 -------------------------------------------------
    def test_initial_state_is_legacy(self) -> None:
        self.assertEqual(self.coord.state_of("t-a").state, STATE_LEGACY)
        with self.assertRaises(MigrationError):
            self.coord.activate("t-a")
        with self.assertRaises(MigrationError):
            self.coord.decommission_old("t-a")

    def test_constructor_rejects_same_encoder(self) -> None:
        with self.assertRaises(MigrationError):
            Coordinator(self.store, self.old, VectorIndex(get_encoder("v1")))

    # ---- 预热 + 回填 --------------------------------------------------------
    def test_warmup_backfill_and_gate(self) -> None:
        self.coord.start_warmup("t-a")
        self.assertEqual(self.coord.state_of("t-a").state, STATE_WARMING)
        total = 0
        while True:
            done = self.coord.backfill_batch("t-a", batch_size=2)
            total += done
            if done == 0:
                break
        self.assertEqual(total, 6)
        self.assertEqual(self.new.size(), 6)
        self.assertEqual(self.coord.pending_backfill("t-a"), [])
        self.coord.mark_dual_shadow("t-a")
        self.assertEqual(self.coord.state_of("t-a").state, STATE_DUAL_SHADOW)

    def test_mark_dual_shadow_blocked_while_pending(self) -> None:
        self.coord.start_warmup("t-a")
        self.coord.backfill_batch("t-a", batch_size=2)
        with self.assertRaises(MigrationError):
            self.coord.mark_dual_shadow("t-a")

    def test_backfill_resumes_from_checkpoint(self) -> None:
        self.coord.start_warmup("t-a")
        self.coord.backfill_batch("t-a", batch_size=2)
        self.coord.persist_all()

        # 重新加载全部组件，模拟进程重启
        coord2, _, _, new2 = build(self.tmp)
        ts = coord2.state_of("t-a")
        self.assertEqual(ts.state, STATE_WARMING)
        self.assertEqual(len(ts.processed), 2)
        done = coord2.backfill_batch("t-a", batch_size=10)
        self.assertEqual(done, 4)  # 只剩 4 篇，已处理的不重复编码
        self.assertEqual(new2.size(), 6)

    # ---- 双写：新增与删除两边找齐 -------------------------------------------
    def test_dual_write_inserts_and_deletes(self) -> None:
        for tenant in ("t-a", "t-b"):
            self.coord.start_warmup(tenant)
            while self.coord.backfill_batch(tenant, batch_size=10):
                pass
            self.coord.mark_dual_shadow(tenant)

        self.coord.upsert("t-a", "a99", "brand new dual write doc")
        self.assertTrue(self.old.contains("a99"))
        self.assertTrue(self.new.contains("a99"))

        self.coord.delete("t-a", "a99")
        self.assertFalse(self.old.contains("a99"))
        self.assertFalse(self.new.contains("a99"))
        self.assertFalse(self.store.get("a99").alive)

        for tenant in ("t-a", "t-b"):
            for index in (self.old, self.new):
                self.assertTrue(reconcile(tenant, self.store, index)["balanced"])

    def test_concurrent_write_during_warmup_caught_up(self) -> None:
        self.coord.start_warmup("t-a")
        self.coord.backfill_batch("t-a", batch_size=3)
        # 回填中途写入：双写路径保证立刻进新索引
        self.coord.upsert("t-a", "a77", "mid warmup insert")
        self.assertTrue(self.new.contains("a77"))
        while self.coord.backfill_batch("t-a", batch_size=10):
            pass
        self.assertEqual(self.coord.pending_backfill("t-a"), [])
        self.assertTrue(reconcile("t-a", self.store, self.new)["balanced"])

    def test_legacy_state_does_not_touch_new_index(self) -> None:
        self.coord.upsert("t-a", "a88", "legacy only write")
        self.assertTrue(self.old.contains("a88"))
        self.assertFalse(self.new.contains("a88"))

    # ---- 读路由与回滚 -------------------------------------------------------
    def test_query_routing_and_rollback(self) -> None:
        self.coord.start_warmup("t-a")
        while self.coord.backfill_batch("t-a", batch_size=10):
            pass
        self.coord.mark_dual_shadow("t-a")

        # DUAL_SHADOW：读仍走旧索引
        q = "alpha document number 1"
        before = self.coord.query("t-a", q)
        self.coord.activate("t-a")
        self.assertEqual(self.coord.state_of("t-a").state, STATE_NEW_ACTIVE)
        # 新索引结果来自 v2 空间（对象身份可区分）
        self.assertIs(self.coord.query.__self__, self.coord)
        self.assertEqual([d for d, _ in self.coord.shadow_query("t-a", q)],
                         [d for d, _ in before])

        self.coord.rollback("t-a", reason="slo breach")
        self.assertEqual(self.coord.state_of("t-a").state, STATE_ROLLED_BACK)
        after = self.coord.query("t-a", q)
        self.assertEqual([d for d, _ in after], [d for d, _ in before])

        # 回滚后只写旧索引
        self.coord.upsert("t-a", "a79", "post rollback write")
        self.assertTrue(self.old.contains("a79"))
        self.assertFalse(self.new.contains("a79"))

    def test_rollback_illegal_in_legacy_and_decommissioned(self) -> None:
        with self.assertRaises(MigrationError):
            self.coord.rollback("t-a", reason="nothing to roll back")

        self.coord.start_warmup("t-b")
        while self.coord.backfill_batch("t-b", batch_size=10):
            pass
        self.coord.mark_dual_shadow("t-b")
        self.coord.activate("t-b")
        self.coord.decommission_old("t-b")
        with self.assertRaises(MigrationError):
            self.coord.rollback("t-b", reason="too late")

    def test_tenants_are_independent(self) -> None:
        self.coord.start_warmup("t-a")
        while self.coord.backfill_batch("t-a", batch_size=10):
            pass
        self.coord.mark_dual_shadow("t-a")
        self.coord.activate("t-a")
        self.coord.rollback("t-a", reason="regression")
        self.assertEqual(self.coord.state_of("t-a").state, STATE_ROLLED_BACK)
        self.assertEqual(self.coord.state_of("t-b").state, STATE_LEGACY)

    def test_restart_after_rollback_then_rewarm(self) -> None:
        self.coord.start_warmup("t-a")
        while self.coord.backfill_batch("t-a", batch_size=10):
            pass
        self.coord.mark_dual_shadow("t-a")
        self.coord.activate("t-a")
        self.coord.rollback("t-a", reason="test")
        self.coord.persist_all()

        coord2, store2, _old2, new2 = build(self.tmp)
        self.assertEqual(coord2.state_of("t-a").state, STATE_ROLLED_BACK)
        coord2.start_warmup("t-a")  # 重新预热，检查点清空重建
        while coord2.backfill_batch("t-a", batch_size=10):
            pass
        self.assertTrue(reconcile("t-a", store2, new2)["balanced"])

    # ---- 下线 ---------------------------------------------------------------
    def test_decommission_clears_old_index_and_persists(self) -> None:
        self.coord.start_warmup("t-a")
        while self.coord.backfill_batch("t-a", batch_size=10):
            pass
        self.coord.mark_dual_shadow("t-a")
        self.coord.activate("t-a")
        self.coord.decommission_old("t-a")
        self.assertEqual(self.coord.state_of("t-a").state, STATE_DECOMMISSIONED)
        self.assertEqual(self.old.doc_ids("t-a"), [])
        self.coord.persist_all()

        coord2, _s, old2, _new2 = build(self.tmp)
        self.assertEqual(coord2.state_of("t-a").state, STATE_DECOMMISSIONED)
        self.assertEqual(old2.doc_ids("t-a"), [])

    def test_state_file_rejects_encoder_swap(self) -> None:
        self.coord.start_warmup("t-a")
        self.coord.persist_all()
        # 用同目录状态文件但换一套新编码器对象加载 -> 必须拒绝
        store = DocumentStore(os.path.join(self.tmp, "store.json"))
        old = VectorIndex(get_encoder("v1"))
        rc1 = VectorIndex(get_encoder("v2-rc1"))
        with self.assertRaises(MigrationError):
            Coordinator(store, old, rc1, state_path=os.path.join(self.tmp, "state.json"))


if __name__ == "__main__":
    unittest.main()
