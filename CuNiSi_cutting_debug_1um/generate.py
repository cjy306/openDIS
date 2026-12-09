"""Generate the initial CuNiSi FR network and 50 breakaway point obstacles."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("OPENDIS_ROOT", BASE_DIR.parent))
for part in ("python", "lib", "core/pydis/python", "core/exadis/python"):
    sys.path.append(str(REPO_ROOT / part))

NUM_PARTICLES = 50
LBOX, BURGMAG, FR_LENGTH, MAXSEG = 1e-6, 0.2556e-9, 500e-9, 100.
NUM_FR = 96
Rorient = np.array([[1., -1., 0.], [1., 1., -2.], [1., 1., 1.]])
Rorient /= np.linalg.norm(Rorient, axis=1)[:, None]
def make_arrays(insert_fr, cell, seed):
    rng = np.random.default_rng(seed)
    planes = np.array([[1,1,1], [-1,1,1], [1,-1,1], [1,1,-1]], float)
    burgers = np.array([[0,1,1], [0,-1,1], [1,0,1], [-1,0,1], [1,1,0], [-1,1,0]], float)
    systems = [(Rorient @ (b/np.linalg.norm(b)), Rorient @ (n/np.linalg.norm(n)))
               for n in planes for b in burgers if abs(b@n) < 1e-10]
    ids = np.tile(np.arange(12), NUM_FR//12)
    rng.shuffle(ids)
    box, length = LBOX/BURGMAG, FR_LENGTH/BURGMAG
    nodes, segs = [], []
    for sid in ids:
        b, n = systems[sid]
        theta = rng.uniform(0., 180.)
        tangent = np.cos(np.deg2rad(theta))*b + np.sin(np.deg2rad(theta))*np.cross(n,b)
        margin = .5*length*np.abs(tangent) + 1e-6*box
        low, high = margin.copy(), box-margin
        center = np.asarray(cell.origin) + rng.uniform(low, high)
        # PHYS-APPROX: pinned FR seeds; ceiling = artificial endpoints;
        # upgrade = relaxed, predeformed connected dislocation networks.
        insert_fr(cell, nodes, segs, b, n, length, center, theta=theta,
                  numnodes=int(np.ceil(length/MAXSEG))+1)
    nodes, segs = np.asarray(nodes), np.asarray(segs)
    rng = np.random.default_rng(seed+101)
    radius = 2.45e-9 / BURGMAG
    centers = []
    excluded = nodes[nodes[:, 3] == 7, :3]
    for _ in range(NUM_PARTICLES):
        for attempt in range(10000):
            # PHYS-APPROX: face margin slightly depletes boundaries; upgrade to wrapped spheres.
            center = np.asarray(cell.origin) + rng.uniform(1.05*radius, box-1.05*radius, 3)
            delta = center - excluded
            delta -= box * np.rint(delta / box)
            if np.any(np.linalg.norm(delta, axis=1) < radius):
                continue
            if centers:
                delta = center - np.asarray(centers)
                delta -= box * np.rint(delta / box)
                if np.any(np.linalg.norm(delta, axis=1) < 2*radius):
                    continue
            centers.append(center)
            break
        else:
            raise RuntimeError("Could not place all particles")
    return nodes, segs, np.asarray(centers)


def write_spheres(path, centers, radius):
    # Unit sphere with two poles and seven latitude rings.
    sides = 16
    points = [[0, 0, 1]]
    faces = []
    for ring in range(1, 8):
        polar = np.pi * ring / 8
        for j in range(sides):
            azimuth = 2*np.pi*j/sides
            points.append([np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth), np.cos(polar)])
    south = len(points)
    points.append([0, 0, -1])
    for j in range(sides):
        a, b = 1+j, 1+(j+1)%sides
        faces.append([0, a, b])
        for _ in range(6):
            faces.append([a, a+sides, b+sides, b])
            a, b = a+sides, b+sides
        faces.append([a, south, b])
    surface = radius * np.asarray(points)
    with path.open("w", encoding="ascii") as f:
        f.write("# vtk DataFile Version 3.0\nSmall particles (b units)\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {len(centers)*len(points)} double\n")
        for center in centers:
            np.savetxt(f, center + surface, fmt="%.12g")
        f.write(f"POLYGONS {len(centers)*len(faces)} {len(centers)*sum(1+len(face) for face in faces)}\n")
        for i in range(len(centers)):
            for face in faces:
                print(len(face), *(i*len(points)+v for v in face), file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    import pyexadis
    from pyexadis_base import ExaDisNet, DisNetManager
    from pyexadis_utils import insert_frank_read_src, write_vtk
    folder = BASE_DIR / "init"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} already contains inputs")
    pyexadis.initialize()
    try:
        cell = pyexadis.Cell(h=(LBOX/BURGMAG)*np.eye(3), is_periodic=[True]*3)
        nodes, segs, centers = make_arrays(insert_frank_read_src, cell, args.seed)
        folder.mkdir(parents=True, exist_ok=True)
        network = ExaDisNet(cell, nodes.tolist(), segs.tolist())
        network.write_data(str(folder / "init_config.data"))
        write_vtk(DisNetManager(network), str(folder / "init_config.vtk"), crystal="FCC", Rorient=Rorient, verbose=False)
        count = len(centers)
        table = np.column_stack((np.arange(1, count+1), centers*(BURGMAG/1e-9),
                                 np.full(count, 2.45), np.ones(count), np.full(count, 90.)))
        write_spheres(folder/"particles_small.vtk", centers, 2.45e-9/BURGMAG)
        np.savetxt(folder/"particles_small.data", table, fmt="%d %.15g %.15g %.15g %.8g %d %.8g",
                   header="id x_nm y_nm z_nm radius_nm type phi_deg")
        print(f"FR sources: {NUM_FR}, density: {NUM_FR*FR_LENGTH/LBOX**3:.4g} m^-2, particles: {count}")
    finally:
        pyexadis.finalize()


if __name__ == "__main__":
    main()
