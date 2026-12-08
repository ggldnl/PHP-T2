"""Retarget PHP's G1 motion-matching databases onto the Booster T2."""

import os
from importlib.resources import files
from pathlib import Path

PKG_ROOT: Path = Path(str(files("g1_to_t2"))).resolve()
T2_XML: Path = PKG_ROOT / "assets" / "t2" / "t2.xml"

# Same cache the motion-matching stage downloads the G1 databases into
DATABASE_DIR: Path = Path(
    os.environ.get("PHP_MOTION_DATABASE_DIR", "~/.cache/php-parkour/databases")
).expanduser().resolve()


def g1_xml() -> Path:
    """G1 model with sphere hands and sole spheres, shipped with holosoma_retargeting."""
    import holosoma_retargeting

    return Path(holosoma_retargeting.__file__).parent / "models" / "g1" / "g1_29dof_spherehand.xml"
