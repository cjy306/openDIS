"""Plot the two loading curves from the ExaDiS properties file."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    case = Path(__file__).resolve().parent
    folder = "output_005" if (case/"output_005/stress_strain_dens.dat").is_file() else "output"
    source = case / folder / "stress_strain_dens.dat"
    with source.open() as stream:
        columns = stream.readline().lstrip("#").lower().split()
        indices = [columns.index(key) for key in ("strain", "stress", "density")]
        data = np.loadtxt(stream, usecols=indices, ndmin=2)
    if not data.size:
        raise ValueError(f"No loading records in {source}")

    strain, stress, density = data.T
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(strain * 100, stress / 1e6)
    axes[0].set_ylabel("Stress (MPa)")
    axes[1].plot(strain * 100, density)
    axes[1].set_ylabel(r"Dislocation density (m$^{-2}$)")
    for ax in axes:
        ax.set_xlabel("Total strain (%)")
        ax.grid(alpha=0.25)
    target = case / "plots" / "curves.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=220)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
