"""The guide's pip step names the current wheel."""
import re
from pathlib import Path

import simsoftcond

ROOT = Path(__file__).resolve().parents[1]


def test_guide_wheel_name_is_current_version():
    guide = (ROOT / "docs" / "guide.md").read_text(encoding="utf-8")
    names = re.findall(r"sim_softcond-([0-9][^-]*)-py3-none-any\.whl", guide)
    assert names, "the guide names no wheel"
    assert set(names) == {simsoftcond.__version__}, names
