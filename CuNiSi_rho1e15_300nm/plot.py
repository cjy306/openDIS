"""Plot relaxation history and tensile response."""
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
    fig.savefig(plots/"relaxation.png", dpi=200)
    plt.close(fig)
    history = case / "output/stress_strain_dens.dat"
    if not history.is_file():
        return
    strain, stress, rho = np.loadtxt(history, usecols=(1, 2, 3), ndmin=2).T
    if not len(strain):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    axes[0].plot(100*strain, stress/1e6)
    axes[0].set_ylabel("Stress (MPa)")
    axes[1].plot(100*strain, rho)
    axes[1].set_ylabel(r"Dislocation density (m$^{-2}$)")
    for ax in axes:
        ax.set_xlabel("Total strain (%)")
        ax.grid(alpha=0.25)
    fig.savefig(plots/"curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
