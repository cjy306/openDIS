"""Plot relaxation history and tensile response."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_relaxation(path, plots):
    time, rho = np.loadtxt(path, usecols=(0, 1), ndmin=2).T
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(time, rho, color="C0", alpha=0.28, lw=0.8, label="Raw")
    # Samples are 1 ns apart. Use only complete, centered 20 ns windows.
    if len(time) >= 21:
        weights = np.ones(21)
        weights[[0, -1]] = 0.5
        mean = np.convolve(rho, weights / 20, mode="valid")
        ax.plot(time[10:-10], mean, color="C0", lw=1.6, label="20 ns moving average")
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
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    axes[0].plot(*strain_average(100*strain, stress/1e6, dt, 2000), lw=1.2)
    axes[0].set_ylabel("Stress (MPa)")
    axes[1].plot(*strain_average(100*strain, rho, dt, 1000), lw=1.2)
    axes[1].set_ylabel(r"Dislocation density (m$^{-2}$)")
    for ax in axes:
        ax.set_xlabel("Total strain (%)")
        ax.grid(alpha=0.25)
    fig.savefig(plots/"curves.png", dpi=200)
    plt.close(fig)


def main():
    case = Path(__file__).resolve().parent
    plots = case / "plots"
    plots.mkdir(exist_ok=True)
    trace = case / "relaxation/density_time.dat"
    history = case / "output/stress_strain_dens.dat"
    if not trace.is_file() and not history.is_file():
        raise FileNotFoundError("No relaxation or loading history found")
    if trace.is_file():
        plot_relaxation(trace, plots)
    if history.is_file():
        plot_loading(history, plots)


if __name__ == "__main__":
    main()
