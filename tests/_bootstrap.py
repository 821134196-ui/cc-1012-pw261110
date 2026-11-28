"""测试引导：在 `python -I`（隔离模式，忽略 PYTHONPATH/cwd）下把仓库根注入 sys.path。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
