"""Reuse audited project interfaces without modifying historical experiments."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/pilot_study/scripts'))
sys.path.insert(0, str(ROOT))
