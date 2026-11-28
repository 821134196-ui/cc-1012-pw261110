"""两套确定性的哈希编码器。

两套编码器都输出 64 维、L2 归一化的稠密向量，可以直接算余弦相似度，
但它们的向量空间*不兼容*：

* ``v1``（旧）：词袋哈希，每个词经 blake2b 派生哈希后取模落桶；
* ``v2``（新）：词 + 词三元组特征，并且用 SplitMix64 派生的固定置换
  把哈希桶重新映射到完全不同的坐标，再做坐标符号翻转。

二者维度相同、归一化方式相同，因此"混用"时系统不会报任何维度错误——
这正是最危险的地方：查询向量和文档向量落在两套互不相干的坐标系里，
余弦相似度退化为接近随机的数，排名静默出错。所有随机源都是纯函数
（blake2b / SplitMix64），同版本、同输入在任何机器上输出完全一致。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

DIM = 64
_MASK64 = (1 << 64) - 1
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _blake2b_int(*parts: str) -> int:
    """对若干字符串部件做一次确定性的 64 位 blake2b 摘要。"""
    import hashlib

    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")  # 部件分隔符，避免 ("ab","c") 与 ("a","bc") 撞哈希
    return int.from_bytes(h.digest(), "little")


class _SplitMix64:
    """SplitMix64 —— 确定性 PRNG，仅依赖种子，进程/机器无关。"""

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK64

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)


def _permutation(rng: _SplitMix64, n: int) -> List[int]:
    """用确定性 PRNG 生成 [0, n) 的 Fisher–Yates 置换。"""
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.next_u64() % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def tokenize(text: str) -> List[str]:
    """统一的小写分词，两个编码器共用，保证差异只来自编码方式。"""
    return _TOKEN_RE.findall(text.lower())


def word_trigrams(tokens: Sequence[str]) -> List[Tuple[str, str, str]]:
    if len(tokens) < 3:
        return []
    return list(zip(tokens, tokens[1:], tokens[2:]))


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        # 空文本退化为零向量：调用方可据此识别"无法编码"
        return [0.0] * len(vec)
    return [v / norm for v in vec]


@dataclass(frozen=True)
class Encoder:
    """一个编码器版本：名称 + 纯函数编码逻辑。"""

    name: str
    _salt: str
    _perm_seed: int
    _use_trigrams: bool
    _trigram_weight: float = 1.0

    def encode(self, text: str) -> List[float]:
        tokens = tokenize(text)
        raw = [0.0] * DIM
        for tok in tokens:
            h = _blake2b_int(self._salt, tok)
            raw[h % DIM] += 1.0
        if self._use_trigrams:
            for tri in word_trigrams(tokens):
                h = _blake2b_int(self._salt, "tri", *tri)
                raw[h % DIM] += self._trigram_weight

        rng = _SplitMix64(self._perm_seed)
        perm = _permutation(rng, DIM)
        # 同一 PRNG 流继续派生每个目标坐标的符号，保证确定性
        signs = [1.0 if (rng.next_u64() & 1) == 0 else -1.0 for _ in range(DIM)]
        mapped = [0.0] * DIM
        for src_idx, value in enumerate(raw):
            if value != 0.0:
                dst_idx = perm[src_idx]
                mapped[dst_idx] = signs[dst_idx] * value
        return _l2_normalize(mapped)

    def encode_batch(self, texts: Iterable[str]) -> List[List[float]]:
        return [self.encode(t) for t in texts]


# ---------------------------------------------------------------------------
# 编码器版本注册表
# ---------------------------------------------------------------------------
# v1：旧版线上编码器。词袋 + 单位置换（坐标即哈希桶），符号全正。
ENCODER_V1 = Encoder(
    name="v1",
    _salt="encoder-v1-salt",
    _perm_seed=0,
    _use_trigrams=False,
)

# v2：新版正式编码器。词 + 词三元组，置换种子与 v1 完全不同 -> 坐标系不兼容。
ENCODER_V2 = Encoder(
    name="v2",
    _salt="encoder-v2-salt",
    _perm_seed=0x243F6A8885A308D3,
    _use_trigrams=True,
    _trigram_weight=0.7,
)

# v2-rc1：灰度中被发现有缺陷的候选版本（置换种子配错，等价于另一套空间）。
# 用它演示"灰度发现缺陷 -> 拒绝切换 / 回滚"，缺陷是确定性、可复现的。
ENCODER_V2_RC1 = Encoder(
    name="v2-rc1",
    _salt="encoder-v2-salt",
    _perm_seed=0x0BADCAFEDEADC0DE,
    _use_trigrams=True,
    _trigram_weight=0.7,
)

ENCODERS: Dict[str, Encoder] = {
    ENCODER_V1.name: ENCODER_V1,
    ENCODER_V2.name: ENCODER_V2,
    ENCODER_V2_RC1.name: ENCODER_V2_RC1,
}


def get_encoder(name: str) -> Encoder:
    try:
        return ENCODERS[name]
    except KeyError as exc:  # pragma: no cover - 纯防御
        raise KeyError(f"未知编码器版本: {name!r}，可选: {sorted(ENCODERS)}") from exc


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """余弦相似度。输入约定为 L2 归一化向量，但这里不依赖该约定。"""
    if len(a) != len(b):
        raise ValueError(f"向量维度不一致: {len(a)} vs {len(b)}")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)
