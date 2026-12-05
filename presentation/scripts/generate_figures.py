"""Generate all 15 300-DPI PNG and vector PDF presentation figures from cached SPECULA insets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from PIL import Image  # noqa: E402

from figs_part1_foundations import generate_part1  # noqa: E402
from figs_part2_architecture import generate_part2  # noqa: E402
from figs_part3_training_ablations import generate_part3  # noqa: E402
from palette import FIG_DIR, load_insets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional figure stems (e.g. fig06_arch_interleaved fig11_hellinger_vs_mse_loss)",
    )
    args = parser.parse_args()
    only = set(args.only) if args.only else None

    insets, meta = load_insets()
    generated: list[str] = []
    generated.extend(generate_part1(insets, meta, only=only))
    generated.extend(generate_part2(insets, meta, only=only))
    generated.extend(generate_part3(insets, meta, only=only))

    if not generated:
        raise SystemExit(f"No matching figure names for --only={args.only}")

    for name in generated:
        png = FIG_DIR / f"{name}.png"
        pdf = FIG_DIR / f"{name}.pdf"
        w, h = Image.open(png).size
        print(f"OK  {name:36s}  PNG={w}x{h}  PDF={pdf.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
