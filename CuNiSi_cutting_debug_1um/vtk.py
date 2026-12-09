"""Convert saved ParaDiS configurations to a dislocation VTK series."""
import os
from pathlib import Path
import sys

import numpy as np


def main():
    case = Path(__file__).resolve().parent
    repo = Path(os.environ.get("OPENDIS_ROOT", case.parent))
    source = case / "output"
    frames = sorted(source.glob("config.*.data"), key=lambda p: int(p.stem.split(".")[-1]))
    if not frames:
        raise FileNotFoundError(f"No config.*.data in {source}")

    for part in ("core/exadis/python", "core/pydis/python", "python", "lib"):
        sys.path.insert(0, str(repo / part))
    import pyexadis
    from pyexadis_utils import read_paradis, write_vtk

    orientation = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]], dtype=float)
    orientation /= np.linalg.norm(orientation, axis=1)[:, None]
    target = case / "vtk_output"
    target.mkdir(exist_ok=True)
    pyexadis.initialize()
    try:
        for frame in frames:
            write_vtk(read_paradis(str(frame)), str(target / (frame.stem + ".vtk")),
                      crystal="FCC", Rorient=orientation)
    finally:
        pyexadis.finalize()
    print(f"{len(frames)} frames in {target}")


if __name__ == "__main__":
    main()
