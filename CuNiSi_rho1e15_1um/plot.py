"""Plot relaxation history and tensile response."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def relaxation_average(path):
    step, rho, time, dt = np.loadtxt(path, usecols=(0, 3, 4, 5), ndmin=2).T
    if not len(step):
        return np.array([]), np.array([])
    if step[0] != 1 or np.any(np.diff(step) != 1) or np.any(dt <= 0):
        raise ValueError("Expected consecutive relaxation steps from step 1 with positive dt")
    # Use dt to avoid rounding small increments in the printed absolute time.
    end_ns = np.cumsum(dt * 1e9)
    if not np.allclose(end_ns, time * 1e9, rtol=1e-6):
        raise ValueError("Relaxation time and accumulated dt disagree")
    # Interpolate the cumulative integral to split boundary-crossing steps.
    # Place each complete 1 ns mean at its right edge.
    edges = np.arange(int(end_ns[-1] + 1e-9) + 1)
    integral = np.interp(edges, np.r_[0., end_ns], np.r_[0., np.cumsum(rho * (dt * 1e9))])
    return edges[1:], np.diff(integral)


def plot_relaxation(path, plots):
    time, rho = relaxation_average(path)
    initial = path.with_name("density_time.dat")
    if initial.is_file():
        t0, rho0 = np.loadtxt(initial, usecols=(0, 1), skiprows=1, max_rows=1, ndmin=2)[0]
        if t0 != 0 or not np.isfinite(rho0) or rho0 <= 0:
            raise ValueError(f"Invalid initial density at 0 ns in {initial}")
        time, rho = np.r_[t0, time], np.r_[rho0, rho]
    else:
        print(f"Skipping initial density at 0 ns: missing {initial}")
    if not len(time):
        print("No complete 1 ns relaxation interval yet.")
        return
    fig, ax = plt.subplots(layout="constrained")
    if time[0] == 0:
        ax.plot(0, rho[0], "o", color="C0", ms=4, label="Initial density")
    if time[-1] > 0:
        ax.plot(time, rho, color="C0", lw=1.2, marker="." if len(time) == 1 else None,
                label="Time-weighted mean over preceding 1 ns")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    ax.set(xlabel="Relaxation time (ns)", ylabel=r"Dislocation density (m$^{-2}$)")
    fig.savefig(plots/"relaxation.png", dpi=200)
    plt.close(fig)


def strain_average(strain, values, dt, bins):
    if len(strain) <= bins:
        return strain, values
    # Constant strain rate: split each adaptive time step across bin edges.
    edges = np.linspace(0, strain[-1], bins + 1)
    x = np.r_[0., strain]
    duration = np.diff(np.interp(edges, x, np.r_[0., np.cumsum(dt)]))
    integral = np.interp(edges, x, np.r_[0., np.cumsum(values * dt)])
    return (edges[:-1] + edges[1:]) / 2, np.diff(integral) / duration


def plot_loading(history, plots):
    strain, stress, rho, dt = np.loadtxt(history, usecols=(1, 2, 3, 5), ndmin=2).T
    if not len(strain):
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    axes[0].plot(*strain_average(100*strain, stress/1e6, dt, 2000), lw=1.2)
    axes[0].set_ylabel("Stress (MPa)")
    axes[1].plot(*strain_average(100*strain, rho, dt, 1000), lw=1.2)
    axes[1].set_ylabel(r"Dislocation density (m$^{-2}$)")
    # Fixed-axis strain control, starting from zero applied stress (driver.cpp).
    young = 2 * 54.6e9 * (1 + 0.324)
    plastic = strain - stress / young
    axes[2].plot(*strain_average(100*strain, 100*plastic, dt, 2000), lw=1.2)
    axes[2].set_ylabel("Axial plastic strain (%)")
    for ax in axes:
        ax.set_xlabel("Total strain (%)")
        ax.grid(alpha=0.25)
    fig.savefig(plots/"curves.png", dpi=200)
    plt.close(fig)


def main():
    case = Path(__file__).resolve().parent
    plots = case / "plots"
    plots.mkdir(exist_ok=True)
    trace = case / "relaxation/stress_strain_dens.dat"
    history = case / "output/stress_strain_dens.dat"
    if not trace.is_file() and not history.is_file():
        raise FileNotFoundError("Expected stress_strain_dens.dat in relaxation/ or output/")
    if trace.is_file():
        plot_relaxation(trace, plots)
    else:
        print(f"Skipping relaxation plot: missing per-step data in {trace}")
    if history.is_file():
        plot_loading(history, plots)


if __name__ == "__main__":
    main()
