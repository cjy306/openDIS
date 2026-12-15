"""Plot relaxation history and compare loading with the unrelaxed case."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    case = Path(__file__).resolve().parent
    plots = case / "plots"
    plots.mkdir(exist_ok=True)
    trace = np.loadtxt(case/"relaxation/density_time.dat", ndmin=2)
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(trace[:, 0], trace[:, 1])
    ax.set(xlabel="Relaxation time (ns)", ylabel=r"Dislocation density (m$^{-2}$)")
    fig.savefig(plots/"relaxation_density.png", dpi=200)
    plt.close(fig)
    folder = "output_005" if (case/"output_005/stress_strain_dens.dat").is_file() else "output"
    if not (case/folder/"stress_strain_dens.dat").is_file():
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for directory, label in [(case.parent/"CuNiSi_cutting_debug_1um", "Unrelaxed"),
                             (case, "Relaxed")]:
        with (directory/folder/"stress_strain_dens.dat").open() as f:
            names = f.readline().lstrip("#").lower().split()
            strain, stress, rho = np.loadtxt(f, usecols=[names.index(k) for k in
                ("strain", "stress", "density")], ndmin=2).T
        axes[0].plot(100*strain, stress/1e6, label=label)
        axes[1].plot(100*strain, rho, label=label)
    for ax, ylabel in zip(axes, ["Stress (MPa)", r"Dislocation density (m$^{-2}$)"]):
        ax.set(xlabel="Total strain (%)", ylabel=ylabel)
        ax.legend()
    fig.savefig(plots/"compare.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
