from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "baseline_v1"))
import data
import vision
import baseline
from model import Forest
