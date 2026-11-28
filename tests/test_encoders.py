"""编码器确定性与空间不兼容性测试。"""

import unittest

from tests import _bootstrap  # noqa: F401
from vector_migration.encoders import (
    DIM,
    ENCODERS,
    cosine,
    get_encoder,
    tokenize,
)


class EncoderTests(unittest.TestCase):
    def test_deterministic_across_calls(self) -> None:
        for enc in ENCODERS.values():
            text = "deterministic encoding smoke test 123"
            a = enc.encode(text)
            b = enc.encode(text)
            self.assertEqual(a, b)

    def test_normalized_and_dimension(self) -> None:
        for enc in ENCODERS.values():
            vec = enc.encode("hello world vector")
            self.assertEqual(len(vec), DIM)
            norm = sum(v * v for v in vec) ** 0.5
            self.assertAlmostEqual(norm, 1.0, places=9)

    def test_empty_text_is_zero_vector(self) -> None:
        self.assertEqual(get_encoder("v1").encode(""), [0.0] * DIM)
        self.assertEqual(cosine([0.0] * DIM, get_encoder("v1").encode("x")), 0.0)

    def test_spaces_are_incompatible(self) -> None:
        v1, v2 = get_encoder("v1"), get_encoder("v2")
        # 事实 1：同文本跨空间余弦与同空间余弦(=1.0)之间存在数量级差距。
        # 稀疏哈希在 64 维下会有偶然坐标重叠，短文本上可能到 ~0.3，
        # 但永远不可能逼近同空间的 1.0。
        cross = [cosine(v1.encode(t), v2.encode(t)) for t in (
            "apple iphone camera", "rust ownership safety",
            "baking recipe", "mechanical keyboard rgb",
        )]
        self.assertTrue(all(c < 0.5 for c in cross))

        # 事实 2（更本质）：跨空间区分度坍塌。定义
        #   margin = sim(查询, 相关文档) - sim(查询, 无关文档)
        # 同空间下 margin 显著为正、可用于排名；跨空间下 margin 趋近 0。
        q = "smartphone camera review"
        related, unrelated = "apple iphone smartphone camera", "chocolate cake recipe"
        margin_same = (
            cosine(v1.encode(q), v1.encode(related))
            - cosine(v1.encode(q), v1.encode(unrelated))
        )
        margin_cross = (
            cosine(v2.encode(q), v1.encode(related))
            - cosine(v2.encode(q), v1.encode(unrelated))
        )
        self.assertGreater(margin_same, 0.3)
        self.assertLess(abs(margin_cross), 0.15)

    def test_within_space_similarity_beats_cross_space(self) -> None:
        v1, v2 = get_encoder("v1"), get_encoder("v2")
        q = "smartphone camera review"
        related = "apple iphone smartphone camera"
        unrelated = "chocolate cake baking recipe"
        # 同空间：相关文档相似度高于无关文档
        self.assertGreater(
            cosine(v1.encode(q), v1.encode(related)),
            cosine(v1.encode(q), v1.encode(unrelated)),
        )
        self.assertGreater(
            cosine(v2.encode(q), v2.encode(related)),
            cosine(v2.encode(q), v2.encode(unrelated)),
        )
        # 跨空间：相关文档没有任何优势（排名信号丢失）
        cross_related = cosine(v2.encode(q), v1.encode(related))
        cross_unrelated = cosine(v2.encode(q), v1.encode(unrelated))
        self.assertLess(abs(cross_related - cross_unrelated), 0.2)

    def test_rc1_is_a_distinct_space(self) -> None:
        v2, rc1 = get_encoder("v2"), get_encoder("v2-rc1")
        text = "wireless headphones noise cancelling"
        self.assertNotEqual(v2.encode(text), rc1.encode(text))
        self.assertLess(abs(cosine(v2.encode(text), rc1.encode(text))), 0.3)

    def test_tokenizer(self) -> None:
        self.assertEqual(tokenize("Hello, WORLD 123!"), ["hello", "world", "123"])

    def test_unknown_encoder_rejected(self) -> None:
        with self.assertRaises(KeyError):
            get_encoder("does-not-exist")

    def test_cosine_dimension_guard(self) -> None:
        with self.assertRaises(ValueError):
            cosine([1.0, 0.0], [1.0])


if __name__ == "__main__":
    unittest.main()
