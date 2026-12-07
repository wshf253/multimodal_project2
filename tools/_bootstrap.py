# tools/*.py 를 프로젝트 루트에서 `python tools/xxx.py` 로 실행할 수 있게 경로를 잡아 줍니다.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
