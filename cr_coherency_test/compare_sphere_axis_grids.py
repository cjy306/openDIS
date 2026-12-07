"""Evaluate the periodic FFT sphere on +x without storing the 3D stress tensor."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from verify_spherical_coherency_stress import BETA, C_IN, C_OUT, MU_PA, NU, RADIUS_NM, eshelby_mpa


def axis_stress(n, length):
    # Origin at grid index zero. All y-z slices at a given |x| are disks.
    q = np.rint(np.fft.fftfreq(n) * n).astype(int)
    yz2 = q[:, None]**2 + q[None, :]**2
    radius = RADIUS_NM * n / length
    disks = [np.fft.fft2(yz2 + j*j < radius**2).real
             for j in range(int(np.ceil(radius)))]
    modes = np.zeros((n//2 + 1, 2))
    # The subtracted mean affects only DC, which the solver sets to zero.
    scale = 2 * MU_PA * (1 + NU)/(1 - NU) * BETA * (C_IN - C_OUT) / 1e6
    for k in range(n//2):  # omit the x Nyquist plane, as in coherency_field
        source = disks[0].copy()
        for j, disk in enumerate(disks[1:], 1):
            source += 2 * np.cos(2*np.pi*k*j/n) * disk
        source[n//2, :] = source[:, n//2] = 0
        k2 = yz2 + k*k
        if k == 0:
            source[0, 0] = 0
            k2[0, 0] = 1
        # Inverse transform at y=z=0 is the normalized sum over ky,kz.
        for i, ki2 in enumerate((k*k, q[:, None]**2)):
            modes[k, i] = np.sum(source * (ki2/k2 - 1)) * scale / n**2
    return np.fft.irfft(modes, n=n, axis=0)[:n//2]


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sphere_verification"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for i, ax in enumerate(axes):
        for a, b in [(0, np.nextafter(1., 0.)), (1, 4)]:
            s = np.linspace(a, b, 350)
            ax.plot(s, eshelby_mpa(s)[i], color="black", label="Eshelby" if a == 0 else None)
    for n, marker in [(64, "s"), (128, "o"), (256, "+")]:
        s = np.arange(n//2) * 160 / n / RADIUS_NM
        values = axis_stress(n, 160)
        refs = np.column_stack(eshelby_mpa(s))
        if n < 256:
            old = np.loadtxt(out / f"sphere_N{n}_L160nm.csv", delimiter=",", skiprows=1)
            print(n, "max difference from full FFT (MPa)", np.max(abs(values-old[:, 2:4])))
            np.testing.assert_allclose(values, old[:, 2:4], atol=1e-9, rtol=0)
        else:
            np.savetxt(out / "sphere_axis_N256_L160nm.csv", np.column_stack((s, values, refs)),
                       delimiter=",", comments="", header="r_over_R,fft_xx_MPa,fft_yy_MPa,ref_rr_MPa,ref_tt_MPa")
        for r in [0, 1, 2, 3]:
            j = np.argmin(abs(s-r))
            print(n, r, values[j], "error %", 100*abs(values[j]/refs[j]-1))
        for i, ax in enumerate(axes):
            ax.plot(s[s<=4], values[s<=4, i], marker, ms=4, fillstyle="none", label=f"FFT {n} cubed")
    for ax, title in zip(axes, ["Radial (xx)", "Tangential (yy)"]):
        ax.axvline(1, color="gray", ls=":")
        ax.set(title=title, xlabel="Distance from center, r/R", ylabel="Stress (MPa)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sphere_axis_grid_comparison.png", dpi=180)
