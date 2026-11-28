"""门禁与对账测试：覆盖缺口、过期、残留、空间错配、排名指标。"""

import unittest

from tests import _bootstrap  # noqa: F401
from vector_migration import (
    DocumentStore,
    VectorIndex,
    evaluate_labeled,
    get_encoder,
    rank_agreement,
    reconcile,
)
from vector_migration.evaluate import LabeledQuery


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = DocumentStore()
        self.index = VectorIndex(get_encoder("v2"))
        self.docs = [
            ("d1", "apple iphone smartphone camera"),
            ("d2", "android phone battery screen"),
            ("d3", "wireless headphones noise cancel"),
            ("d4", "mechanical keyboard rgb switches"),
        ]
        for did, text in self.docs:
            self.index.upsert_from_doc(self.store.upsert("t-a", did, text))
        self.labeled = [
            LabeledQuery("iphone camera", ("d1",)),
            LabeledQuery("headphones noise", ("d3",)),
            LabeledQuery("keyboard rgb", ("d4",)),
        ]

    def test_clean_index_passes(self) -> None:
        report = evaluate_labeled("t-a", self.index, self.labeled, store=self.store)
        self.assertTrue(report.passed, report.summary())
        self.assertEqual(report.top1_accuracy, 1.0)
        self.assertEqual(report.mrr, 1.0)
        self.assertEqual(report.l2_max, 0.0)

    def test_missing_doc_fails_coverage(self) -> None:
        self.index.remove("d2")
        report = evaluate_labeled("t-a", self.index, self.labeled, store=self.store)
        self.assertFalse(report.passed)
        self.assertIn("d2", report.missing_docs)
        self.assertTrue(any("回填" in f for f in report.failures))

    def test_stale_doc_fails_freshness(self) -> None:
        # 主存储更新了文档，但索引没跟着重编码 -> 版本落后
        updated = self.store.upsert("t-a", "d1", "completely new smartphone content")
        self.assertNotEqual(self.index.vector_version("d1"), updated.version)
        report = evaluate_labeled("t-a", self.index, self.labeled, store=self.store)
        self.assertIn("d1", report.stale_docs)
        self.assertFalse(report.passed)

    def test_resurrected_doc_fails(self) -> None:
        self.store.delete("d4")
        report = evaluate_labeled("t-a", self.index, self.labeled, store=self.store)
        self.assertIn("d4", report.extra_docs)
        self.assertFalse(report.passed)

    def test_foreign_space_fails_l2(self) -> None:
        # 用 v1 向量替换 d1 的 v2 向量，模拟错空间物化
        self.index._vectors["d1"] = get_encoder("v1").encode(self.store.get("d1").text)
        report = evaluate_labeled("t-a", self.index, self.labeled, store=self.store)
        self.assertIn("d1", report.l2_failures)
        self.assertFalse(report.passed)

    def test_reconcile_balanced_and_tombstones(self) -> None:
        report = reconcile("t-a", self.store, self.index)
        self.assertTrue(report["balanced"])
        self.store.delete("d3")
        self.index.remove("d3")
        report = reconcile("t-a", self.store, self.index)
        self.assertTrue(report["balanced"])
        self.assertTrue(report["tombstones_respected"])

    def test_rank_agreement_same_space(self) -> None:
        mirror = VectorIndex(get_encoder("v2"))
        for did, text in self.docs:
            mirror.upsert_from_doc(self.store.get(did))
        agreement = rank_agreement(
            "t-a", self.index, mirror, [lq.query for lq in self.labeled], top_k=3
        )
        self.assertEqual(agreement["top1_agreement"], 1.0)
        self.assertEqual(agreement["topk_overlap"], 1.0)

    def test_rank_agreement_rejects_cross_space(self) -> None:
        v1_index = VectorIndex(get_encoder("v1"))
        with self.assertRaises(ValueError):
            rank_agreement("t-a", self.index, v1_index, ["iphone"])


if __name__ == "__main__":
    unittest.main()
