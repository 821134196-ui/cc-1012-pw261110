"""文档主存储与向量索引。

* :class:`DocumentStore` 是唯一的事实来源（source of truth）：保存文档原文、
  租户归属、逻辑版本号、墓碑标记。
* :class:`VectorIndex` 是某一个编码器版本派生出来的*物化视图*：
  只存 ``doc_id -> 向量``，可以随时从主存储全量重建。
  每个索引文件头部记录所用编码器名称，加载时可校验，防止把 v2 向量
  误装进 v1 索引（混用空间的第一道工程防线）。

全部以 JSON 原子落盘（写临时文件后 ``os.replace``），无第三方依赖。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

from .encoders import DIM, Encoder, cosine


@dataclass
class StoredDocument:
    doc_id: str
    tenant: str
    text: str
    version: int          # 逻辑版本号，每次 upsert 自增
    alive: bool = True    # False 即墓碑

    def to_row(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "StoredDocument":
        return cls(**row)


def _atomic_write_json(path: str, payload: dict) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


class DocumentStore:
    """租户共享的文档主存储（带墓碑）。"""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self._docs: Dict[str, StoredDocument] = {}
        self._seq = 0
        if path and os.path.exists(path):
            self._load()

    def _load(self) -> None:
        with open(self.path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self._docs = {row["doc_id"]: StoredDocument.from_row(row) for row in payload["docs"]}
        self._seq = payload["seq"]

    def persist(self) -> None:
        if self.path is None:
            return
        _atomic_write_json(
            self.path,
            {
                "seq": self._seq,
                "docs": [doc.to_row() for doc in sorted(self._docs.values(), key=lambda d: d.doc_id)],
            },
        )

    def upsert(self, tenant: str, doc_id: str, text: str) -> StoredDocument:
        existing = self._docs.get(doc_id)
        if existing is not None and existing.tenant != tenant:
            raise ValueError(f"文档 {doc_id!r} 已属于租户 {existing.tenant!r}，不能被 {tenant!r} 写入")
        self._seq += 1
        doc = StoredDocument(doc_id=doc_id, tenant=tenant, text=text, version=self._seq, alive=True)
        self._docs[doc_id] = doc
        return doc

    def delete(self, doc_id: str) -> Optional[StoredDocument]:
        """逻辑删除：写墓碑并自增版本。删除不存在的文档返回 None（幂等）。"""
        existing = self._docs.get(doc_id)
        if existing is None or not existing.alive:
            return None
        self._seq += 1
        existing.alive = False
        existing.version = self._seq
        return existing

    def get(self, doc_id: str) -> Optional[StoredDocument]:
        return self._docs.get(doc_id)

    def live_docs(self, tenant: Optional[str] = None) -> List[StoredDocument]:
        out = [d for d in self._docs.values() if d.alive and (tenant is None or d.tenant == tenant)]
        return sorted(out, key=lambda d: d.doc_id)

    def all_docs(self, tenant: Optional[str] = None) -> List[StoredDocument]:
        out = [d for d in self._docs.values() if tenant is None or d.tenant == tenant]
        return sorted(out, key=lambda d: d.doc_id)

    def tenants(self) -> List[str]:
        return sorted({d.tenant for d in self._docs.values()})


class VectorIndex:
    """绑定单一编码器版本的向量索引（可全量重建的物化视图）。"""

    SCHEMA = "vector-index/v1"

    def __init__(self, encoder: Encoder, path: Optional[str] = None) -> None:
        self.encoder = encoder
        self.path = path
        self._vectors: Dict[str, List[float]] = {}
        self._versions: Dict[str, int] = {}
        self._tenants: Dict[str, str] = {}
        if path and os.path.exists(path):
            self._load()

    def _load(self) -> None:
        with open(self.path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("schema") != self.SCHEMA:
            raise ValueError(f"索引 schema 不识别: {payload.get('schema')!r}")
        if payload.get("encoder") != self.encoder.name:
            raise ValueError(
                f"编码器不匹配：文件由 {payload.get('encoder')!r} 编码，"
                f"当前索引绑定 {self.encoder.name!r}，拒绝混用空间"
            )
        if payload.get("dim") != DIM:
            raise ValueError(f"维度不匹配: 文件 {payload.get('dim')} vs 当前 {DIM}")
        self._vectors = payload["vectors"]
        self._versions = payload["versions"]
        self._tenants = payload.get("tenants", {})

    def persist(self) -> None:
        if self.path is None:
            return
        _atomic_write_json(
            self.path,
            {
                "schema": self.SCHEMA,
                "encoder": self.encoder.name,
                "dim": DIM,
                "versions": dict(sorted(self._versions.items())),
                "tenants": dict(sorted(self._tenants.items())),
                "vectors": dict(sorted(self._vectors.items())),
            },
        )

    def upsert_from_doc(self, doc: StoredDocument) -> None:
        if not doc.alive:
            self.remove(doc.doc_id)
            return
        self._vectors[doc.doc_id] = self.encoder.encode(doc.text)
        self._versions[doc.doc_id] = doc.version
        self._tenants[doc.doc_id] = doc.tenant

    def remove(self, doc_id: str) -> bool:
        existed = doc_id in self._vectors
        self._vectors.pop(doc_id, None)
        self._versions.pop(doc_id, None)
        self._tenants.pop(doc_id, None)
        return existed

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._vectors

    def doc_ids(self, tenant: Optional[str] = None) -> List[str]:
        if tenant is None:
            return sorted(self._vectors)
        return sorted(doc_id for doc_id, owner in self._tenants.items() if owner == tenant)

    def vector_version(self, doc_id: str) -> Optional[int]:
        return self._versions.get(doc_id)

    def size(self) -> int:
        return len(self._vectors)

    def search(
        self,
        query_text: str,
        tenant: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """余弦检索。``tenant`` 做物理隔离过滤，只在该租户的文档内排名。"""
        qv = self.encoder.encode(query_text)
        scored: List[Tuple[str, float]] = []
        for doc_id, vec in self._vectors.items():
            if tenant is not None and self._tenants.get(doc_id) != tenant:
                continue
            scored.append((doc_id, cosine(qv, vec)))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]

    def l2_error_against(self, doc: StoredDocument) -> float:
        """用当前编码器重算文档向量，与索引内物化向量的 L2 距离。

        同编码器下应为 0；若索引里存的是别的编码器产出的向量，该值显著 > 0。
        这是比"文件头标签"更深一层的运行时防线。
        """
        existing = self._vectors.get(doc.doc_id)
        if existing is None:
            return math.nan
        fresh = self.encoder.encode(doc.text)
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(existing, fresh)))
