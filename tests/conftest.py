# 저장소 루트의 모듈(parse_kakao, extract, app)을 import할 수 있게 경로 추가
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
