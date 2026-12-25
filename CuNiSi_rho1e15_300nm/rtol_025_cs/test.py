"""Density-relaxed network under [112] tension at 1e3/s to 1% with FCC cross-slip."""
import argparse
import os
from pathlib import Path
import sys
import json
import shutil
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("OPENDIS_ROOT", BASE_DIR.parent.parent))
for part in ("python", "lib", "core/pydis/python", "core/exadis/python"):
    sys.path.append(str(REPO_ROOT / part))
Rorient = np.array([[1., -1., 0.], [1., 1., -2.], [1., 1., 1.]])
Rorient /= np.linalg.norm(Rorient, axis=1)[:, None]
state = {
    "crystal": "fcc", "Rorient": Rorient.tolist(),
    "burgmag": 0.2556e-9, "mu": 48e9, "nu": .324, "a": 4.,
    # PHYS-APPROX: trial mesh/reaction distance; ceiling = unverified convergence;
    # upgrade = mesh and reaction-distance sensitivity checks.
    "maxseg": 40., "minseg": 10., "rtol": 0.25, "rann": 2.,
    "nextdt": 1e-12, "maxdt": 1e-9,
    "use_glide_planes": 1, "enforce_glide_planes": 1,
}


def make_modules(net, state):
    from pyexadis_base import CalForce, MobilityLaw, TimeIntegration, Collision, Topology, Remesh, CrossSlip, ExaDisNet
    force = CalForce(force_mode="SUBCYCLING_MODEL", state=state, Ngrid=64, cell=net.get_disnet(ExaDisNet).cell)
    # PHYS-APPROX: pure-Cu drag and velocity cap; ceiling = no CuNiSi/293K fit;
    # upgrade = alloy mobility and velocity-law calibration.
    mobility = MobilityLaw(mobility_law="FCC_0", state=state, Medge=62500., Mscrew=62500., vmax=1557.9)
    timeint = TimeIntegration(integrator="Subcycling", rgroups=[], state=state, force=force, mobility=mobility)
    collision = Collision(collision_mode="Retroactive", state=state)
    topology = Topology(topology_mode="TopologyParallel", state=state, force=force, mobility=mobility)
    remesh = Remesh(remesh_rule="LengthBased", state=state, remove_small_loops=False)
    cross_slip = CrossSlip(state=state, cross_slip_mode="ForceBasedParallel", force=force)
    return dict(calforce=force, mobility=mobility, timeint=timeint, collision=collision,
                topology=topology, remesh=remesh, cross_slip=cross_slip)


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
                       modules["topology"].topology, modules["remesh"].remesh,
                       modules["cross_slip"].cross_slip)
    driver.outputdir = str(folder)
    driver.set_simulation(restart or "")
    ctrl = pyexadis.Driver.Control()
    ctrl.loading = (pyexadis.Driver.STRAIN_RATE_CONTROL if loading else pyexadis.Driver.STRESS_CONTROL)
    ctrl.appstress = np.zeros((3, 3))
    ctrl.edir = edir
    ctrl.rotation = False
    ctrl.erate = 1e3 if loading else 0.
    ctrl.printfreq = ctrl.propfreq = 1
    ctrl.outfreq = 500
    ctrl.write_data_config = True
    ctrl.set_props(["step","strain","stress","density","time","dt","Nnodes","Nsegs"])
    driver.initialize(ctrl)
    return driver, ctrl


def checkpoint(folder, step, plastic=0., sample=0):
    # Commit only after ExaDiS has finished writing this frame.
    src = folder / f"restart.{step}.exadis"
    if not src.is_file():
        raise FileNotFoundError(src)
    tmp = folder / "progress.tmp"
    tmp.write_text(json.dumps([step, plastic, sample]))
    tmp.replace(folder / "progress.json")


def resume(folder):
    step, plastic, sample = json.loads((folder / "progress.json").read_text())
    # initialize() re-emits the restored step. Keep an intact fallback copy.
    src = folder / f"restart.{step}.exadis"
    safe = folder / f"resume_{step}.exadis"
    if not safe.exists():
        tmp = safe.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(safe)
    history = folder / "stress_strain_dens.dat"
    tmp = history.with_suffix(".tmp")
    with history.open() as f, tmp.open("w") as out:
        for line in f:
            if step == 0 or (line.strip() and not line.startswith("#") and int(line.split()[0]) >= step):
                break
            out.write(line)
    tmp.replace(history)
    return str(safe), step, plastic, sample


def relax(system, modules, folder, edir, restarting):
    import pyexadis
    restart, step, plastic, sample = resume(folder) if restarting else (None, 0, 0., 0)
    driver, ctrl = phase_driver(system, modules, folder, False, edir, restart)
    current = driver.update_state({})
    t, rho = current["time"], current["density"]
    path = folder / "density_time.dat"
    if restarting:
        rows = np.loadtxt(path, max_rows=sample+1, ndmin=2)
        if len(rows) != sample+1 or rows[-1, 0] != sample:
            raise ValueError("Missing relaxation samples")
        # Retain only the history corresponding to the committed checkpoint.
        tmp = path.with_suffix(".tmp")
        np.savetxt(tmp, rows, header="time_ns density_m-2 cumulative_axial_plastic_strain")
        tmp.replace(path)
        samples = rows[-31:, 1].tolist()
    else:
        path.write_text(f"# time_ns density_m-2 cumulative_axial_plastic_strain\n0 {rho:.17g} 0\n")
        samples = [rho]
        checkpoint(folder, 0)
    stepper = pyexadis.Driver.MAX_TIME(float("inf"))
    with path.open("a", buffering=1) as log:
        while stepper.iterate(driver):
            driver.step(ctrl)
            current = driver.update_state(current)
            now, step = current["time"], current["istep"]
            dep, _, new_rho = system.get_plastic_strain()
            new_plastic = plastic + float(edir @ np.asarray(dep).reshape(3, 3) @ edir)
            while (sample+1)*1e-9 <= now:
                sample += 1
                w = (sample*1e-9 - t)/(now-t)
                value = rho + w*(new_rho-rho)
                ep = plastic + w*(new_plastic-plastic)
                log.write(f"{sample} {value:.17g} {ep:.17g}\n")
                samples = (samples + [value])[-31:]
                # PHYS-APPROX: stable length alone cannot prove equilibrium;
                # upgrade by adding an axial plastic drift threshold.
                if sample % 10 == 0 and plateau(samples):
                    print(f"Density plateau at {sample} ns, rho={new_rho:.6e}")
                    return
            t, rho, plastic = now, new_rho, new_plastic
            if step % 500 == 0:
                checkpoint(folder, step, plastic, sample)
    raise RuntimeError("Relaxation stopped before density convergence")


def run(restarting):
    import pyexadis
    from pyexadis_base import ExaDisNet, DisNetManager, get_exadis_params
    folder, out = BASE_DIR/"relaxation", BASE_DIR/"output"
    if not restarting and (folder.exists() or out.exists()):
        raise FileExistsError("Existing run. Use --restart.")
    if (out/"complete").exists():
        print("Loading already complete.")
        return
    network = ExaDisNet()
    network.read_paradis(str(BASE_DIR/"init/init_config.data"))
    modules = make_modules(DisNetManager(network), dict(state))
    system = pyexadis.System(network.net, get_exadis_params(state))
    system.set_neighbor_cutoff(modules["calforce"].force.neighbor_cutoff)
    edir = Rorient @ (np.array([1., 1., 2.])/np.sqrt(6))
    if (out/"progress.json").exists():
        restart, step, _, _ = resume(out)
    else:
        if out.exists():
            raise RuntimeError("Incomplete loading initialization. Preserve output and move it aside before retrying.")
        relax(system, modules, folder, edir, restarting)
        restart, step = None, 0
    driver, ctrl = phase_driver(system, modules, out, True, edir, restart)
    if not restart:
        checkpoint(out, 0)
    stepper = pyexadis.Driver.MAX_STRAIN(0.01)
    while stepper.iterate(driver):
        driver.step(ctrl)
        step += 1
        if step % 500 == 0:
            checkpoint(out, step)
    strain = driver.update_state({})["strain"]
    print("Final loading strain:", strain)
    if strain < 0.01:
        raise RuntimeError("Loading stopped before target strain")
    (out/"complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    import pyexadis
    pyexadis.initialize()
    try:
        run(args.restart)
    finally:
        pyexadis.finalize()
