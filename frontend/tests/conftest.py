import sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))                      # api_client, app
sys.path.insert(0, str(FRONTEND.parent / "backend"))   # only used by the live-server integration test
