import os
from pathlib import Path

ROOT = Path(os.environ.get("MINIVEC_HOME", "data"))
CHECKPOINT_EVERY = 100
