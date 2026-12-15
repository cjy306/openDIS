"""Density-relaxed network under [112] tension at 1e3/s to 0.5% (cutting control)."""
import argparse
import os
from pathlib import Path
import sys
from time import monotonic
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


def plateau(samples):
    # 31 equally spaced values span three adjacent, inclusive 10 ns windows.
    if len(samples) < 31:
        return False
    windows = np.array([samples[i:i+11] for i in (0, 10, 20)])
    means = windows.mean(axis=1)
    return bool(np.all(means > 0) and np.all(np.ptp(windows, axis=1) <= .01*means)
                and np.ptp(means) <= .005*means.mean())


def phase_driver(system, modules, folder, loading, edir, restart=None):
    import pyexadis
    driver = pyexadis.Driver(system)
    driver.set_modules(modules["calforce"].force, modules["mobility"].mobility,
                       modules["timeint"].integrator, modules["collision"].collision,
                       modules["topology"].topology, modules["remesh"].remesh)
    driver.outputdir = str(folder)
    driver.set_simulation(restart or "")
    ctrl = pyexadis.Driver.Control()
    ctrl.loading = (pyexadis.Driver.STRAIN_RATE_CONTROL if loading else pyexadis.Driver.STRESS_CONTROL)
    ctrl.appstress = np.zeros((3, 3))
    ctrl.edir = edir
    ctrl.rotation = False
    ctrl.erate = 1e3 if loading else 0.
    ctrl.printfreq = ctrl.propfreq = 1 if loading else 1000
    ctrl.outfreq = 500 if loading else 1000000
    ctrl.write_data_config = loading
    ctrl.set_props(["step","strain","stress","density","time","dt","Nnodes","Nsegs"])
    driver.initialize(ctrl)
    return driver, ctrl


def relax(system, modules, folder, edir):
    import pyexadis
    driver, ctrl = phase_driver(system, modules, folder, False, edir)
    previous = driver.update_state({})
    rho = previous["density"]
    t = plastic = 0.
    samples = [rho]
    sample_ns = 1
    deadline = monotonic() + 1800
    stepper = pyexadis.Driver.MAX_WALLTIME(1800.)
    with (folder/"density_time.dat").open("w", buffering=1) as log:
        log.write("# time_ns density_m-2 cumulative_axial_plastic_strain\n")
        log.write(f"0 {rho:.12e} 0\n")
        while monotonic() < deadline and stepper.iterate(driver):
            driver.step(ctrl)
            current = driver.update_state(previous)
            now = current["time"]
            dep, _, new_rho = system.get_plastic_strain()
            new_plastic = plastic + float(edir @ np.asarray(dep).reshape(3,3) @ edir)
            while sample_ns*1e-9 <= now:
                weight = (sample_ns*1e-9-t)/(now-t)
                value = rho + weight*(new_rho-rho)
                ep = plastic + weight*(new_plastic-plastic)
                log.write(f"{sample_ns} {value:.12e} {ep:.12e}\n")
                samples.append(value)
                samples = samples[-31:]
                if sample_ns % 10 == 0 and plateau(samples):
                    print(f"Density plateau at {sample_ns} ns, final 10 ns axial plastic increment: {ep-window_ep:.6e}")
                    return
                if sample_ns % 10 == 0:
                    window_ep = ep
                sample_ns += 1
            t, rho, plastic = now, new_rho, new_plastic
    raise RuntimeError("Relaxation stopped before density convergence; see relaxation/density_time.dat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", default="../CuNiSi_cutting_debug_1um/init")
    parser.add_argument("--out", default=None)
    parser.add_argument("--restart-from", type=Path, help="Previous loading output directory")
    parser.add_argument("--check-runtime", action="store_true")
    args = parser.parse_args()
    import pyexadis
    from pyexadis_base import ExaDisNet, DisNetManager, get_exadis_params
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
            sys.path.insert(0, str(BASE_DIR.parent/"CuNiSi_cutting_debug_1um"))
            from loading_restart import prepare_restart
            restart = prepare_restart(BASE_DIR/args.restart_from, out, np.asarray(network.net.get_nodes_array()))
        net = DisNetManager(network)
        folder = BASE_DIR/"relaxation"
        if not restart and folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Relaxation output already exists: {folder}")
        edir = Rorient @ (np.array([1.,1.,2.])/np.sqrt(6))
        modules = make_modules(net, dict(state))
        system = pyexadis.System(network.net, get_exadis_params(state))
        system.set_neighbor_cutoff(modules["calforce"].force.neighbor_cutoff)
        # PHYS-APPROX: density plateau indicates stable length; it does not prove
        # mechanical equilibrium. Track axial plastic drift for a stronger check.
        if not restart:
            relax(system, modules, folder, edir)
        # New driver resets time/strain/step; same native system retains pins and obstacles.
        driver, ctrl = phase_driver(system, modules, out, True, edir, restart)
        stepper = pyexadis.Driver.MAX_STRAIN(0.005)
        while stepper.iterate(driver):
            driver.step(ctrl)
        final = driver.update_state({})
        print("Final loading strain:", final["strain"])
        if abs(final["strain"]) < 0.005:
            raise RuntimeError("Loading stopped before target strain")
    finally:
        pyexadis.finalize()


if __name__ == "__main__":
    main()
