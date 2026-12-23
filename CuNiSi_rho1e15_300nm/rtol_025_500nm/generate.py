"""Uniform periodic 500 nm FCC cell with 1000 pinned FR sources."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("OPENDIS_ROOT", BASE_DIR.parent.parent))
for part in ("python", "lib", "core/pydis/python", "core/exadis/python"):
    sys.path.append(str(REPO_ROOT / part))

LBOX, BURGMAG, FR_LENGTH, MAXSEG = 0.5e-6, 0.2556e-9, 125e-9, 40.
RHO, NUM_FR = 1e15, 1000
Rorient = np.array([[1., -1., 0.], [1., 1., -2.], [1., 1., 1.]])
Rorient /= np.linalg.norm(Rorient, axis=1)[:, None]


def make_arrays(insert_fr, cell, seed):
    rng = np.random.default_rng(seed)
    planes = np.array([[1,1,1], [-1,1,1], [1,-1,1], [1,1,-1]], float)
    burgers = np.array([[0,1,1], [0,-1,1], [1,0,1], [-1,0,1], [1,1,0], [-1,1,0]], float)
    systems = [(Rorient @ (b/np.linalg.norm(b)), Rorient @ (n/np.linalg.norm(n)))
               for n in planes for b in burgers if abs(b@n) < 1e-10]
    ids = np.tile(np.arange(12), NUM_FR//12)
    # Add one randomly chosen slip direction per plane to reach 250 sources per plane.
    extra = 3*np.arange(4) + rng.integers(0, 3, size=4)
    ids = np.concatenate((ids, extra))
    rng.shuffle(ids)
    box, length = LBOX/BURGMAG, FR_LENGTH/BURGMAG
    nodes, segs, layout = [], [], []
    for sid in ids:
        b, n = systems[sid]
        theta = rng.uniform(0., 180.)
        center = np.asarray(cell.origin) + rng.uniform(0, box, size=3)

        # PHYS-APPROX: pinned FR seeds; ceiling = artificial endpoints;
        # upgrade = relaxed, predeformed connected dislocation networks.
        insert_fr(cell, nodes, segs, b, n, length, center, theta=theta,
                  numnodes=int(np.ceil(length/MAXSEG))+1)
        layout.append([sid, theta, *center])
    nodes, segs = np.asarray(nodes), np.asarray(segs)

    origin = np.asarray(cell.origin)
    nodes[:, :3] = origin + (nodes[:, :3] - origin) % box
    i, j = segs[:, :2].astype(int).T
    delta = nodes[j, :3] - nodes[i, :3]
    delta -= box * np.rint(delta / box)
    lengths = np.linalg.norm(delta, axis=1)
    rho = lengths.sum() * BURGMAG / LBOX**3
    if not np.isclose(rho, RHO, rtol=1e-10) or lengths.max() > MAXSEG:
        raise ValueError("Invalid periodic lengths or density")
    print(f"FR={NUM_FR}, nodes={len(nodes)}, segments={len(segs)}, rho={rho:.8e} m^-2")
    return nodes, segs, layout


def main():
    import pyexadis
    from pyexadis_base import ExaDisNet, DisNetManager
    from pyexadis_utils import insert_frank_read_src, write_vtk
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    folder = BASE_DIR / "init"
    folder.mkdir(exist_ok=False)
    pyexadis.initialize()
    try:
        cell = pyexadis.Cell(h=(LBOX/BURGMAG)*np.eye(3), is_periodic=[True]*3)
        nodes, segs, layout = make_arrays(insert_frank_read_src, cell, args.seed)
        net = ExaDisNet(cell, nodes.tolist(), segs.tolist())
        net.write_data(str(folder / "init_config.data"))
        write_vtk(DisNetManager(net), str(folder / "init_config.vtk"), crystal="FCC",
                  Rorient=Rorient, split_pbc=True)
        np.savetxt(folder / "source_layout.csv", layout, delimiter=",",
                   header="slip_id,theta_deg,x_b,y_b,z_b", comments="")
    finally:
        pyexadis.finalize()


if __name__ == "__main__":
    main()
