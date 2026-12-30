"""The pictures the MSIX package names (packaging/msix/AppxManifest.xml), drawn
from the app's own icon: the Start menu and taskbar sizes, the tile and the
Store's logo. Run by tools/build_msix.ps1.

    uv run python tools/msix_assets.py <folder>
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ICON = ROOT / "src" / "ramansuite_app" / "resources" / "RamanSuite_512.png"

# name -> (width, height, share of the height the icon fills)
ASSETS = {
    "Square44x44Logo.png": (44, 44, 1.0),
    "Square44x44Logo.targetsize-44_altform-unplated.png": (44, 44, 1.0),
    "Square44x44Logo.targetsize-24_altform-unplated.png": (24, 24, 1.0),
    "Square44x44Logo.targetsize-256_altform-unplated.png": (256, 256, 1.0),
    "Square150x150Logo.png": (150, 150, 0.66),
    "Wide310x150Logo.png": (310, 150, 0.66),
    "StoreLogo.png": (50, 50, 1.0),
}


def draw(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    icon = Image.open(ICON).convert("RGBA")
    out = []
    for name, (w, h, share) in ASSETS.items():
        side = max(1, round(h * share))
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        canvas.alpha_composite(icon.resize((side, side), Image.LANCZOS), ((w - side) // 2, (h - side) // 2))
        f = folder / name
        canvas.save(f)
        out.append(f)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for f in draw(Path(sys.argv[1])):
        print(f.name)
