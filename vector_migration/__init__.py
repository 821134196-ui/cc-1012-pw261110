"""编码器换代演示 —— 纯标准库实现，无任何第三方依赖。"""

from .encoders import (
    DIM,
    Encoder,
    ENCODERS,
    cosine,
    get_encoder,
)
from .store import DocumentStore, VectorIndex, StoredDocument
from .coordinator import (
    Coordinator,
    TenantState,
    STATE_LEGACY,
    STATE_WARMING,
    STATE_DUAL_SHADOW,
    STATE_NEW_ACTIVE,
    STATE_ROLLED_BACK,
    STATE_DECOMMISSIONED,
)
from .evaluate import (
    GateReport,
    evaluate_labeled,
    rank_agreement,
    reconcile,
    LabeledQuery,
)

__all__ = [
    "DIM",
    "Encoder",
    "ENCODERS",
    "cosine",
    "get_encoder",
    "DocumentStore",
    "VectorIndex",
    "StoredDocument",
    "Coordinator",
    "TenantState",
    "STATE_LEGACY",
    "STATE_WARMING",
    "STATE_DUAL_SHADOW",
    "STATE_NEW_ACTIVE",
    "STATE_ROLLED_BACK",
    "STATE_DECOMMISSIONED",
    "GateReport",
    "evaluate_labeled",
    "rank_agreement",
    "reconcile",
    "LabeledQuery",
]
