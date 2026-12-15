"""Unrelaxed initial network under [112] tension at 1e3/s to 0.5% (cutting control)."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("OPENDIS_ROOT", BASE_DIR.parent))
for part in ("python", "lib", "core/pydis/python", "core/exadis/python"):
    sys.path.append(str(REPO_ROOT / part))
Rorient = np.array([[1., -1., 0.], [1., 1., -2.], [1., 1., 1.]])
Rorient /= np.linalg.norm(Rorient, axis=1)[:, None]
state = {
    "crystal": "fcc", "Rorient": Rorient.tolist(),
    "burgmag": 0.2556e-9, "mu": 48e9, "nu": .324, "a": 6.,
    # PHYS-APPROX: trial mesh/reaction distance; ceiling = unverified convergence;
    # upgrade = mesh and reaction-distance sensitivity checks.
    "maxseg": 100., "minseg": 25., "rtol": 1.5, "rann": 3.,
    "nextdt": 1e-12, "maxdt": 1e-9,
    "use_glide_planes": 1, "enforce_glide_planes": 1,
}


def make_modules(net, state):
    from pyexadis_base import CalForce, MobilityLaw, TimeIntegration, Collision, Topology, Remesh, ExaDisNet
    force = CalForce(force_mode="SUBCYCLING_MODEL", state=state, Ngrid=64, cell=net.get_disnet(ExaDisNet).cell)
    # PHYS-APPROX: pure-Cu drag and velocity cap; ceiling = no CuNiSi/293K fit;
    # upgrade = alloy mobility and velocity-law calibration.
    mobility = MobilityLaw(mobility_law="FCC_0", state=state, Medge=62500., Mscrew=62500., vmax=1557.9)
    timeint = TimeIntegration(integrator="Subcycling", rgroups=[], state=state, force=force, mobility=mobility)
    collision = Collision(collision_mode="Orowan", state=state)
    topology = Topology(topology_mode="TopologyParallel", state=state, force=force, mobility=mobility)
    remesh = Remesh(remesh_rule="LengthBased", state=state, remove_small_loops=False)
    return dict(calforce=force, mobility=mobility, timeint=timeint, collision=collision,
                topology=topology, remesh=remesh, cross_slip=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", default="init")
    parser.add_argument("--out", default=None)
    parser.add_argument("--restart-from", type=Path, help="Previous loading output directory")
    parser.add_argument("--check-runtime", action="store_true")
    args = parser.parse_args()
    import pyexadis
    from pyexadis_base import ExaDisNet, DisNetManager, SimulateNetworkPerf
    if not hasattr(pyexadis.ExaDisNet,"load_obstacles_mixed"):
        raise RuntimeError("The loaded pyexadis is missing load_obstacles_mixed")
    if args.check_runtime:
        print(pyexadis.__file__)
        return
    init, out = BASE_DIR/args.init, BASE_DIR/(args.out or ('output_005' if args.restart_from else 'output'))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Output exists; select a new --out")
    table = np.loadtxt(init/"particles_small.data", ndmin=2)
    if (table.shape != (50, 7) or not np.all(np.isfinite(table))
            or not np.all(table[:, 5] == 1) or not np.allclose(table[:, 4], 2.45)
            or not np.allclose(table[:, 6], 90.0)):
        raise ValueError("Expected 50 type-1 particles with radius 2.45 nm and angle 90 degrees")
    geometry = table[:, 1:5] * (1e-9/state["burgmag"])
    angles = np.deg2rad(table[:, 6])
    pyexadis.initialize()
    try:
        network = ExaDisNet()
        network.read_paradis(str(init/"init_config.data"))
        network.net.load_obstacles_mixed(geometry[:, :3].tolist(), geometry[:, 3].tolist(),
                                         table[:, 5].astype(int).tolist(), angles.tolist())
        print(f"Loaded {len(table)} type-1 particles: radius={geometry[0,3]:.4f} b, angle={np.rad2deg(angles[0]):g} deg")
        restart = None
        if args.restart_from:
            from loading_restart import prepare_restart
            restart = prepare_restart(BASE_DIR/args.restart_from, out, np.asarray(network.net.get_nodes_array()))
        net = DisNetManager(network)
        # PHYS-APPROX: load unrelaxed seeds; ceiling = initial transients can affect yield;
        # upgrade = compare with equilibrated initial networks.
        out.mkdir(parents=True, exist_ok=True)
        if not restart:
            network.write_data(str(out/"loading_start.data"))
        loading_state = dict(state)
        edir = Rorient @ (np.array([1.,1.,2.])/np.sqrt(6))
        sim = SimulateNetworkPerf(**make_modules(net,loading_state),state=loading_state,
            burgmag=state["burgmag"],loading_mode="strain_rate",applied_stress=np.zeros(6),
            erate=1e3,edir=edir,max_strain=0.005,restart=restart,rotation=False,
            print_freq=1,write_freq=500,write_dir=str(out),
            out_props=["step","strain","stress","density","time","dt","Nnodes","Nsegs"])
        (out/"run_settings.json").write_text(json.dumps(dict(state=state,erate=1e3,
            edir=edir.tolist(),target_strain=0.005,relaxation=False),indent=2),encoding="utf-8")
        final = sim.run(net,loading_state)
        print("Final strain:",final["strain"])
    finally:
        pyexadis.finalize()


if __name__ == "__main__":
    main()
