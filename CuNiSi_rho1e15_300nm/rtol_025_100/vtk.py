"""Convert saved ParaDiS configurations to a dislocation VTK series."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-step", type=int, default=0, help="First simulation step (inclusive)")
    parser.add_argument("--end-step", type=int, help="Last simulation step (inclusive)")
    parser.add_argument("--phase", choices=["relaxation", "loading"], default="loading")
    parser.add_argument("--subdir", help="Folder name under vtk_output/<phase>/")
    args = parser.parse_args()
    if args.subdir is not None and (not args.subdir or args.subdir in (".", "..")
                                    or Path(args.subdir).name != args.subdir):
        parser.error("--subdir requires a single folder name")
    if args.start_step < 0 or (args.end_step is not None and args.end_step < args.start_step):
        parser.error("Require 0 <= start-step <= end-step")
    case = Path(__file__).resolve().parent
    repo = Path(os.environ.get("OPENDIS_ROOT", case.parent.parent))
    source = case / ("relaxation" if args.phase == "relaxation" else "output")
    frames = []
    for frame in source.glob("config.*.data"):
        step = int(frame.stem.split(".")[-1])
        if step >= args.start_step and (args.end_step is None or step <= args.end_step):
            frames.append((step, frame))
    frames.sort()
    if not frames:
        parser.error(f"No saved frames in the selected range in {source}")
    print(f"Selected {len(frames)} saved frames: steps {frames[0][0]} to {frames[-1][0]}", flush=True)

    for part in ("core/exadis/python", "core/pydis/python", "python", "lib"):
        sys.path.insert(0, str(repo / part))
    import pyexadis
    from pyexadis_utils import read_paradis, write_vtk

    orientation = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]], dtype=float)
    orientation /= np.linalg.norm(orientation, axis=1)[:, None]
    target = case / "vtk_output" / args.phase
    if args.subdir:
        target /= args.subdir
    target.mkdir(parents=True, exist_ok=True)
    pyexadis.initialize()
    try:
        for step, frame in frames:
            write_vtk(read_paradis(str(frame)), str(target / f"config.{step:09d}.vtk"),
                      crystal="FCC", Rorient=orientation, split_pbc=True)
    finally:
        pyexadis.finalize()
    print(f"{len(frames)} frames in {target}")


if __name__ == "__main__":
    main()
