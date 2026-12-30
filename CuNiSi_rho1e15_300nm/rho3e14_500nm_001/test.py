"""Density-relaxed network under [001] tension at 1e3/s to 1% (no cross-slip)."""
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
MAX_STRAIN = 0.01
NS = 1e-9
PLASTIC_LIMIT = 1e-7  # Fan et al. (2021), Methods, DOI 10.1038/s41467-021-21939-1
state = {
    "crystal": "fcc", "Rorient": Rorient.tolist(),
    "burgmag": 0.2556e-9, "mu": 48e9, "nu": .324, "a": 4.,
    # PHYS-APPROX: trial mesh/reaction distance; ceiling = unverified convergence;
    # upgrade = mesh and reaction-distance sensitivity checks.
    "maxseg": 40., "minseg": 10., "rtol": 1., "rann": 2.,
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
    collision = Collision(collision_mode="Retroactive", state=state)
    topology = Topology(topology_mode="TopologyParallel", state=state, force=force, mobility=mobility)
    remesh = Remesh(remesh_rule="LengthBased", state=state, remove_small_loops=False)
    return dict(calforce=force, mobility=mobility, timeint=timeint, collision=collision,
                topology=topology, remesh=remesh, cross_slip=None)


def density_metrics(samples):
    # Keep the original three inclusive 10 ns windows, now using 1 ns means.
    windows = np.array([samples[i:i+11] for i in (0, 10, 20)])
    means = windows.mean(axis=1)
    if not np.all(means > 0):
        return np.inf, np.inf
    spread = np.max(np.ptp(windows, axis=1) / means)
    drift = np.ptp(means) / means.mean()
    return spread, drift


def relaxed(rows):
    if len(rows) < 31:
        return False
    spread, drift = density_metrics([row[3] for row in rows[-31:]])
    # PHYS-APPROX: net axial strain can hide cancelling slip or transverse
    # motion. Track the full plastic strain tensor to test all components.
    delta_ep = abs(rows[-1][2] - rows[-11][2])
    print(f"Relaxation {int(rows[-1][0])} ns: max density range={spread:.4%}, "
          f"mean drift={drift:.4%}, |delta_ep_axial_10ns|={delta_ep:.6e}")
    return bool(spread <= .01 and drift <= .005 and delta_ep < PLASTIC_LIMIT)


def legacy_means(folder, step, sample, rho0):
    # Older checkpoints saved instantaneous samples only. Recover the means
    # and unfinished bin from the per-step trace using plot.py's convention.
    if not step:
        return np.array([rho0]), 0.
    steps, rho, dt = np.loadtxt(folder / "stress_strain_dens.dat", skiprows=1,
                               usecols=(0, 3, 5), max_rows=step, ndmin=2).T
    if len(steps) != step or steps[-1] != step or not np.all(np.diff(steps) == 1) or np.any(dt <= 0):
        raise ValueError("Incomplete relaxation history for legacy checkpoint")
    end = np.r_[0., np.cumsum(dt / NS)]
    integral = np.r_[0., np.cumsum(rho * (dt / NS))]
    at_ns = np.interp(np.arange(sample + 1), end, integral)
    return np.r_[rho0, np.diff(at_ns)], integral[-1] - at_ns[-1]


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
    ctrl.printfreq = ctrl.propfreq = 1
    ctrl.outfreq = 500
    ctrl.write_data_config = True
    ctrl.set_props(["step","strain","stress","density","time","dt","Nnodes","Nsegs"])
    driver.initialize(ctrl)
    return driver, ctrl


def checkpoint(folder, step, plastic=0., sample=0, partial=None):
    # Commit only after ExaDiS has finished writing this frame.
    src = folder / f"restart.{step}.exadis"
    if not src.is_file():
        raise FileNotFoundError(src)
    tmp = folder / "progress.tmp"
    progress = [step, plastic, sample]
    if partial is not None:
        progress.append(float(partial))
    tmp.write_text(json.dumps(progress))
    tmp.replace(folder / "progress.json")


def resume(folder, step):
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
    return str(safe)


def relax(system, modules, folder, edir, restarting):
    import pyexadis
    path = folder / "density_time.dat"
    header = "time_ns density_m-2 cumulative_axial_plastic_strain preceding_1ns_mean_density_m-2"
    if restarting:
        step, plastic, sample, *saved = json.loads((folder / "progress.json").read_text())
        rows = np.loadtxt(path, skiprows=1, max_rows=sample+1, ndmin=2)
        if not np.array_equal(rows[:, 0], np.arange(sample+1)):
            raise ValueError("Missing relaxation samples")
        if saved:
            if rows.shape[1] != 4:
                raise ValueError("Missing 1 ns means for relaxation checkpoint")
            partial = saved[0]
        else:
            means, partial = legacy_means(folder, step, sample, rows[0, 1])
            rows = np.column_stack((rows[:, :3], means))
        restart = resume(folder, step)
        # Retain only the history corresponding to the committed checkpoint.
        tmp = path.with_suffix(".tmp")
        np.savetxt(tmp, rows, header=header, fmt="%.17g")
        tmp.replace(path)
        samples = rows[-31:].tolist()
    else:
        restart, plastic, sample, partial = None, 0., 0, 0.
    driver, ctrl = phase_driver(system, modules, folder, False, edir, restart)
    current = driver.update_state({})
    t, rho = current["time"], current["density"]
    if not restarting:
        path.write_text(f"# {header}\n0 {rho:.17g} 0 {rho:.17g}\n")
        samples = [[0, rho, 0., rho]]
        checkpoint(folder, 0, partial=partial)
    stepper = pyexadis.Driver.MAX_TIME(float("inf"))
    with path.open("a", buffering=1) as log:
        while stepper.iterate(driver):
            driver.step(ctrl)
            current = driver.update_state(current)
            now, step = current["time"], current["istep"]
            dep, _, new_rho = system.get_plastic_strain()
            new_plastic = plastic + float(edir @ np.asarray(dep).reshape(3, 3) @ edir)
            # Match plot.py: weight step-end density by the time spent in
            # each 1 ns bin, splitting a step exactly at the bin boundary.
            left = t
            while (sample+1)*NS <= now:
                sample += 1
                edge = sample * NS
                partial += new_rho * ((edge - left) / NS)
                w = (edge - t)/(now-t)
                value = rho + w*(new_rho-rho)
                ep = plastic + w*(new_plastic-plastic)
                log.write(f"{sample} {value:.17g} {ep:.17g} {partial:.17g}\n")
                samples = (samples + [[sample, value, ep, partial]])[-31:]
                left, partial = edge, 0.
                if sample % 10 == 0 and relaxed(samples):
                    print(f"Relaxation converged at {sample} ns, step={step}, rho={new_rho:.6e}")
                    return
            partial += new_rho * ((now - left) / NS)
            t, rho, plastic = now, new_rho, new_plastic
            if step % 500 == 0:
                checkpoint(folder, step, plastic, sample, partial)
    raise RuntimeError("Relaxation stopped before density and plastic strain converged")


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
    edir = Rorient @ np.array([0., 0., 1.])
    if (out/"progress.json").exists():
        step, _, _ = json.loads((out / "progress.json").read_text())
        restart = resume(out, step)
    else:
        if out.exists():
            raise RuntimeError("Incomplete loading initialization. Preserve output and move it aside before retrying.")
        relax(system, modules, folder, edir, restarting)
        restart, step = None, 0
    driver, ctrl = phase_driver(system, modules, out, True, edir, restart)
    if not restart:
        checkpoint(out, 0)
    stepper = pyexadis.Driver.MAX_STRAIN(MAX_STRAIN)
    while stepper.iterate(driver):
        driver.step(ctrl)
        step += 1
        if step % 500 == 0:
            checkpoint(out, step)
    strain = driver.update_state({})["strain"]
    print("Final loading strain:", strain)
    if strain < MAX_STRAIN:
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
