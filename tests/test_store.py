"""文档主存储与向量索引测试（含持久化、墓碑、编码器错配防线）。"""

import os
import tempfile
import unittest

from tests import _bootstrap  # noqa: F401
from vector_migration.encoders import get_encoder
from vector_migration.store import DocumentStore, VectorIndex


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="test-store-")

    def tearDown(self) -> None:
        for name in os.listdir(self.tmp):
            os.unlink(os.path.join(self.tmp, name))
        os.rmdir(self.tmp)

    def _paths(self) -> tuple[str, str, str]:
        return (
            os.path.join(self.tmp, "store.json"),
            os.path.join(self.tmp, "v1.json"),
            os.path.join(self.tmp, "v2.json"),
        )

    def test_upsert_versions_and_tenant_guard(self) -> None:
        store = DocumentStore()
        d1 = store.upsert("t-a", "d1", "first version")
        d2 = store.upsert("t-a", "d1", "second version")
        self.assertEqual(d1.version, 1)
        self.assertEqual(d2.version, 2)
        self.assertEqual(store.get("d1").text, "second version")
        with self.assertRaises(ValueError):
            store.upsert("t-b", "d1", "cross tenant write")

    def test_tombstone_delete_is_idempotent(self) -> None:
        store = DocumentStore()
        store.upsert("t-a", "d1", "text")
        deleted = store.delete("d1")
        self.assertFalse(deleted.alive)
        self.assertIsNone(store.delete("d1"))
        self.assertIsNone(store.delete("missing"))
        self.assertEqual(store.live_docs("t-a"), [])
        self.assertEqual(len(store.all_docs("t-a")), 1)  # 墓碑仍保留

    def test_index_upsert_and_search_tenant_isolation(self) -> None:
        store = DocumentStore()
        index = VectorIndex(get_encoder("v1"))
        for tenant, did, text in [
            ("t-a", "a1", "python programming tutorial"),
            ("t-a", "a2", "baking cake recipe"),
            ("t-b", "b1", "python async guide"),
        ]:
            index.upsert_from_doc(store.upsert(tenant, did, text))
        # 带租户过滤：只在 t-a 的文档内排名（零余弦的 a2 也在结果内，但没有 b1）
        hits_a = [d for d, _ in index.search("python", tenant="t-a")]
        self.assertEqual(set(hits_a), {"a1", "a2"})
        self.assertNotIn("b1", hits_a)
        # 不带过滤：跨租户的命中文档都能返回
        hits_all = [d for d, _ in index.search("python")]
        self.assertEqual(set(hits_all), {"a1", "b1", "a2"})
        # 带词面匹配的命中排在零余弦文档前面
        self.assertEqual(index.search("python", tenant="t-a", top_k=1)[0][0], "a1")

    def test_persistence_roundtrip(self) -> None:
        sp, p1, p2 = self._paths()
        store = DocumentStore(sp)
        v1 = VectorIndex(get_encoder("v1"), p1)
        doc = store.upsert("t-a", "d1", "persisted text")
        v1.upsert_from_doc(doc)
        store.persist()
        v1.persist()

        store2 = DocumentStore(sp)
        v1_reloaded = VectorIndex(get_encoder("v1"), p1)
        self.assertEqual(store2.get("d1").text, "persisted text")
        self.assertEqual(v1_reloaded.size(), 1)
        self.assertEqual(v1_reloaded.vector_version("d1"), doc.version)

    def test_encoder_mismatch_file_refused(self) -> None:
        _, p1, p2 = self._paths()
        v2 = VectorIndex(get_encoder("v2"), p2)
        store = DocumentStore()
        v2.upsert_from_doc(store.upsert("t-a", "d1", "text"))
        v2.persist()
        with self.assertRaises(ValueError):
            VectorIndex(get_encoder("v1"), p2)

    def test_l2_error_detects_foreign_space(self) -> None:
        store = DocumentStore()
        doc = store.upsert("t-a", "d1", "some meaningful document text")

        # 同编码器：重算向量与物化向量一致，L2 误差为 0
        same = VectorIndex(get_encoder("v2"))
        same.upsert_from_doc(doc)
        self.assertAlmostEqual(same.l2_error_against(doc), 0.0, places=9)

        # 跨编码器：把 v2 向量装进一个"绑定 v1"的索引对象，误差显著
        foreign = VectorIndex(get_encoder("v1"))
        foreign._vectors["d1"] = get_encoder("v2").encode(doc.text)
        foreign._versions["d1"] = doc.version
        foreign._tenants["d1"] = doc.tenant
        self.assertGreater(foreign.l2_error_against(doc), 0.5)


if __name__ == "__main__":
    unittest.main()
