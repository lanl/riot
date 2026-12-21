#!/usr/bin/env python3
# ========================================================================================
# (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.
"""Residual and convergence plot for the self-gravity sphere tests.

Reads the outputs of tst/scripts/self_gravity/sphere_{convergence,smr,offset}.py and
draws three panels:
  (a) |phi - phi_exact| in the z = 0 plane of one run (the 16^3 SMR run if present),
  (b) L2 errors of phi and g_x against the number of radial bins of the monopole
      solver (4 per base grid cell per dimension), uniform and SMR runs, with
      second-order reference lines,
  (c) L2 errors of the offset sphere: centered, expanded about the center of mass,
      expanded about the origin.
Missing SMR or offset outputs are skipped.

Usage, from the repository root:
    python script/plot_self_gravity_sphere.py [--dir tst/build/src] [-o out.png]
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PHDF = "external/parthenon/scripts/python/packages/parthenon_tools/parthenon_tools"
sys.path.insert(0, os.path.join(ROOT, "tst"))
sys.path.insert(0, os.path.join(ROOT, PHDF))
import scripts.self_gravity as sg  # noqa: E402
import scripts.self_gravity.sphere_convergence as conv  # noqa: E402
import scripts.self_gravity.sphere_offset as offs  # noqa: E402
import scripts.self_gravity.sphere_smr as smr  # noqa: E402
from phdf import phdf  # noqa: E402

# Two series, categorical slots 1 and 2 (validated for CVD and contrast on white)
COLOR = {"phi": "#2a78d6", "g_x": "#eb6834"}
MARKER = {"phi": "o", "g_x": "s"}
LABEL = {"phi": r"$\phi$", "g_x": r"$g_x$"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
QUANTITIES = ("phi", "g_x")


def output(run_dir, job_id):
    return os.path.join(run_dir, job_id + ".out1.final.phdf")


def errors(run_dir, job_id, center=(0.0, 0.0, 0.0)):
    sg.run_dir = run_dir
    return sg.l2_errors(job_id, center)


def style(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def residual_slice(fig, ax, path, title):
    """|phi - phi_exact| in the cells just above z = 0, block by block."""
    data = phdf(path)
    zz, yy, xx = data.GetVolumeLocations(flatten=False)
    phi = data.Get("grav.phi", flatten=False).reshape(xx.shape)
    res = np.abs(phi - sg.analytic_phi(np.sqrt(xx**2 + yy**2 + zz**2)))

    pieces = []
    for b in range(res.shape[0]):
        k = np.searchsorted(data.zf[b], 0.0, side="right") - 1
        if 0 <= k < res.shape[1]:
            pieces.append((data.xf[b], data.yf[b], res[b, k]))
    vals = np.concatenate([p[2].ravel() for p in pieces])
    vmax = vals.max()
    vmin = max(vals[vals > 0].min(), 1.0e-4 * vmax)
    norm = LogNorm(vmin=vmin, vmax=vmax)
    for xf, yf, v in pieces:
        mesh = ax.pcolormesh(xf, yf, np.maximum(v, vmin), norm=norm, cmap="Blues")
        # Block outlines make the refinement visible
        ax.plot(
            [xf[0], xf[-1], xf[-1], xf[0], xf[0]],
            [yf[0], yf[0], yf[-1], yf[-1], yf[0]],
            color="white",
            linewidth=0.5,
        )
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title, color=INK, fontsize=10)
    fig.colorbar(mesh, ax=ax, label=r"$|\phi - \phi_\mathrm{exact}|$", shrink=0.85)


def convergence(ax, run_dir, have_smr):
    # Compare at equal radial bin counts; the base grid sets both
    bases = sorted(set(conv.resolutions) | set(smr.resolutions if have_smr else []))
    ticks = [sg.nrbin(n) for n in bases]
    res = np.array([sg.nrbin(n) for n in conv.resolutions], dtype=float)
    errs = np.array([errors(run_dir, conv.job_id(n)) for n in conv.resolutions])
    for q, name in enumerate(QUANTITIES):
        ax.plot(
            res,
            errs[:, q],
            color=COLOR[name],
            marker=MARKER[name],
            markersize=7,
            linewidth=2,
            label=LABEL[name] + " uniform",
        )
        # Second-order reference through the coarsest point
        ax.plot(res, errs[0, q] * (res / res[0]) ** -2, color=MUTED, ls="--", lw=1)
    if have_smr:
        n_base = np.array([sg.nrbin(n) for n in smr.resolutions], dtype=float)
        e_smr = np.array([errors(run_dir, smr.job_id(n)) for n in smr.resolutions])
        for q, name in enumerate(QUANTITIES):
            ax.plot(
                n_base,
                e_smr[:, q],
                color=COLOR[name],
                linestyle=":",
                linewidth=1.5,
                marker=MARKER[name],
                markersize=8,
                markerfacecolor="white",
                markeredgecolor=COLOR[name],
                markeredgewidth=2,
                label=LABEL[name] + " SMR",
            )
    ax.plot([], [], color=MUTED, ls="--", lw=1, label="second order")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        ["%d\n($%d^3$)" % (nb, n) for nb, n in zip(ticks, bases)], fontsize=8
    )
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.3, ticks[-1] * 1.6)
    ax.set_ylabel("L2 error")
    ax.set_title("(b) convergence, centered sphere", color=INK, fontsize=10)
    ax.set_xlabel("radial bins of the monopole solver  (base grid cells)")
    ax.legend(frameon=False, fontsize=8)


def offset(ax, run_dir):
    names = {
        "sg_offset_centered": "centered",
        "sg_offset_com": "offset,\ncenter = com",
        "sg_offset_origin": "offset,\ncenter = origin",
    }
    jobs = list(offs.cases)
    e_off = np.array([errors(run_dir, j, offs.cases[j][0]) for j in jobs])
    xpos = np.arange(len(jobs))
    for q, name in enumerate(QUANTITIES):
        ax.plot(
            xpos + (q - 0.5) * 0.15,
            e_off[:, q],
            linestyle="none",
            color=COLOR[name],
            marker=MARKER[name],
            markersize=8,
            label=LABEL[name],
        )
    ax.set_xticks(xpos)
    ax.set_xticklabels([names[j] for j in jobs], fontsize=8)
    ax.set_xlim(-0.5, len(jobs) - 0.5)
    ax.set_yscale("log")
    ax.set_ylabel("L2 error")
    ax.set_title(r"(c) offset sphere, $%d^3$" % offs.res, color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dir", default=os.path.join(ROOT, "tst/build/src"), help="test output dir"
    )
    parser.add_argument("-o", "--output", default="self_gravity_convergence.png")
    args = parser.parse_args()

    have_smr = all(
        os.path.isfile(output(args.dir, smr.job_id(n))) for n in smr.resolutions
    )
    have_offset = all(os.path.isfile(output(args.dir, j)) for j in offs.cases)

    fig, axes = plt.subplots(
        1, 3, figsize=(14.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0, 0.8]}
    )
    for ax in axes[1:]:
        style(ax)

    if have_smr:
        path = output(args.dir, smr.job_id(smr.limit_res))
        title = r"(a) residual at z = 0, $%d^3$ base grid with SMR" % smr.limit_res
    else:
        n = conv.resolutions[-1]
        path = output(args.dir, conv.job_id(n))
        title = r"(a) residual at z = 0, $%d^3$ uniform" % n
    residual_slice(fig, axes[0], path, title)

    convergence(axes[1], args.dir, have_smr)

    if have_offset:
        offset(axes[2], args.dir)
    else:
        axes[2].set_axis_off()
        axes[2].text(0.5, 0.5, "offset outputs not found", ha="center", color=MUTED)

    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print("wrote " + args.output)


if __name__ == "__main__":
    main()
