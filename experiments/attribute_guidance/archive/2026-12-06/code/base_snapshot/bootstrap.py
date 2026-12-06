import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT/'experiments/attribute_transition', ROOT/'experiments/pilot_study/scripts'):

    if str(path) not in sys.path: sys.path.append(str(path))
