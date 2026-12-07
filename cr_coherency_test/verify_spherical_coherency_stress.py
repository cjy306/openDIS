"""Compare a periodic 3D FFT stress profile with the isolated Eshelby sphere."""
import argparse
from pathlib import Path

import numpy as np

from coherency_field import COMPONENT_ORDER, isotropic_coherency_stress


RADIUS_NM = 10.0
C_IN, C_OUT = 0.15, 0.10
BETA, MU_PA, NU = 0.02, 81e9, 0.30


def eshelby_mpa(r_over_R):
    """Return radial and either tangential stress, tension positive."""
    mismatch = BETA * (C_IN - C_OUT)
    scale = 4 * MU_PA * (1 + NU) * mismatch / (3 * (1 - NU)) / 1e6
    radial = np.full_like(r_over_R, -scale, dtype=float)
    tangent = radial.copy()
    outside = r_over_R >= 1
    radial[outside] /= r_over_R[outside] ** 3
    tangent[outside] = -radial[outside] / 2
    return radial, tangent


def plot_profile(path, s, stress):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for i, (ax, title) in enumerate(zip(axes, ["Radial (xx)", "Tangential (yy)"])):
        for left, right in [(0, np.nextafter(1., 0.)), (1, s[-1])]:
            x = np.linspace(left, right, 400)
            ax.plot(x, eshelby_mpa(x)[i], color="black",
                    label="Eshelby" if left == 0 else None)
        ax.plot(s, stress[:, i], "o", ms=3, label="Periodic FFT")
        ax.axvline(1, color="gray", ls=":", lw=1)
        ax.set(xlabel="Distance from center, r/R", title=title)
        ax.legend()
    axes[0].set_ylabel("Stress (MPa)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--box-nm", type=float, default=160.)
    parser.add_argument("--output-dir", type=Path, default=Path("sphere_verification"))
    parser.add_argument("--no-plot", action="store_true", help="Write CSV and log only")
    args = parser.parse_args()
    n, length = args.grid, args.box_nm
    if n < 8 or not np.isfinite(length) or length <= 6 * RADIUS_NM:
        parser.error("Use grid >= 8 and box-nm > 6R to sample the exterior profile.")
    dx = length / n
    if RADIUS_NM / dx < 4:
        parser.error("Resolve the sphere radius with at least four grid spacings.")
    mid = n // 2
    x = (np.arange(n) - mid) * dx
    # PHYS-APPROX: voxel-center sharp sphere; interface is resolved to grid
    # spacing only. Refine at fixed box size to assess this error.
    r2 = x[:, None, None]**2 + x[None, :, None]**2 + x[None, None, :]**2
    c = np.where(r2 < RADIUS_NM**2, C_IN, C_OUT)
    del r2
    print(f"Grid={n}^3, box={length:g} nm, R={RADIUS_NM:g} nm, dx={dx:g} nm")
    print(f"Cr fractions: inside={C_IN}, outside={C_OUT}, grid mean={c.mean():.9f}")
    print(f"beta={BETA}, mu={MU_PA/1e9:g} GPa, nu={NU}, zero mean stress")
    # PHYS-APPROX: a periodic cell approximates an isolated sphere; images
    # affect the far field. Increase the box at fixed dx to test this limit.
    field = isotropic_coherency_stress(c, c.mean(), BETA, MU_PA, NU, length * 1e-9)
    s = x[mid:] / RADIUS_NM
    stress = field[mid:, mid, mid, :] / 1e6
    if not np.isfinite(field).all():
        raise ValueError("Nonfinite FFT stress")
    radial, tangent = eshelby_mpa(s)
    error = stress[:, :2] - np.column_stack((radial, tangent))
    scale = abs(radial[0])
    print("Nearest +x grid samples (MPa); interface uses exterior reference:")
    print("r/R     xx_FFT   rr_ref  abs_err  err_%     yy_FFT   tt_ref  abs_err  err_%")
    for target in [0, 2, 3]:
        j = np.argmin(abs(s - target))
        values = []
        for i, ref in enumerate((radial[j], tangent[j])):
            diff = abs(error[j, i])
            values.extend([stress[j, i], ref, diff, 100 * diff / abs(ref)])
        print(f"{s[j]:5.3f} " + " ".join(f"{v:8.3f}" for v in values))
    print("Maximum absolute errors on +x, MPa (xx, yy); percent of |center reference|:")
    interface = abs(s - 1) <= dx / RADIUS_NM
    for label, mask in [("inside", (s < 1) & ~interface), ("interface +/- dx", interface),
                        ("outside to 3R", (s > 1) & (s <= 3) & ~interface)]:
        peak = np.max(abs(error[mask]), axis=0)
        print(f"{label}: {peak} MPa, {100 * peak / scale} %")
    print(f"Axis symmetry: max |yy-zz|={max(abs(stress[:,1]-stress[:,2])):.4g} MPa,"
          f" max |shear|={np.max(abs(stress[:,3:])):.4g} MPa")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sphere_N{n}_L{length:g}nm"
    csv = args.output_dir / (stem + ".csv")
    header = ["r_nm", "r_over_R", *[f"fft_{v}_MPa" for v in COMPONENT_ORDER],
              "ref_rr_MPa", "ref_tt_MPa", "fft_minus_ref_rr_MPa", "fft_minus_ref_tt_MPa"]
    np.savetxt(csv, np.column_stack((x[mid:], s, stress, radial, tangent, error)),
               delimiter=",", header=",".join(header), comments="")
    print(csv)
    if not args.no_plot:
        png = args.output_dir / (stem + ".png")
        plot_profile(png, s, stress)
        print(png)


if __name__ == "__main__":
    main()
