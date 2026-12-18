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
# Shared run and analysis helpers for the self-gravity sphere tests (not a test itself)

import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

input_script = "self_gravity/sphere.py"
input_file = "self_gravity/sphere.rin"
run_dir = "build/src"
nranks = 1

# Must match <sphere/params> in inputs/self_gravity/sphere.py
rho0 = 1.0
r0 = 0.25


def nrbin(res):
    """Radial bins of the monopole solver for a res^3 base grid (its default)."""
    return 4 * res + 1


def run_sphere(job_id, res, meshblock, extra=(), nproc=nranks):
    """Run one step of the sphere at res^3 with the given meshblock size."""
    arguments = [
        "self_gravity/nrbin=" + repr(nrbin(res)),
        "parthenon/job/problem_id=" + job_id,
        "parthenon/mesh/nx1=" + repr(res),
        "parthenon/mesh/nx2=" + repr(res),
        "parthenon/mesh/nx3=" + repr(res),
        "parthenon/meshblock/nx1=" + repr(meshblock),
        "parthenon/meshblock/nx2=" + repr(meshblock),
        "parthenon/meshblock/nx3=" + repr(meshblock),
    ] + list(extra)
    riot.mpirun(nproc, input_file, arguments)


def analytic_phi(r, grav_g=1.0):
    """Potential of rho0 (1 - r^2/r0^2)^2 for r < r0, zero outside.
    Following Section 4.1 of Mandal, Mukherjee, & Mignone 2023
    """
    r = np.asarray(r)
    phi = np.empty_like(r, dtype=float)
    inside = r <= r0
    mtot = 32.0 * np.pi * rho0 * r0**3 / 105.0
    phi[~inside] = -grav_g * mtot / r[~inside]
    rin = r[inside]
    phi[inside] = (
        -2.0 / 3.0 * np.pi * grav_g * rho0 * r0**2
        + 4.0
        * np.pi
        * grav_g
        * (rho0 * (rin**2 / 6.0 - rin**4 / (10.0 * r0**2) + rin**6 / (42.0 * r0**4)))
    )

    return phi


def analytic_g(r, grav_g=1.0):
    """Radial acceleration g = -d phi/dr = -G M(r)/r^2 of the same profile."""
    r = np.asarray(r)
    g = np.empty_like(r, dtype=float)
    inside = r <= r0
    mtot = 32.0 * np.pi * rho0 * r0**3 / 105.0
    g[~inside] = -grav_g * mtot / r[~inside] ** 2
    rin = r[inside]
    g[inside] = (
        -4.0
        * np.pi
        * grav_g
        * rho0
        * (rin / 3.0 - 2.0 / 5.0 * rin**3 / r0**2 + rin**5 / (7.0 * r0**4))
    )
    return g


def l2_errors(job_id, center=(0.0, 0.0, 0.0)):
    """L2 errors of phi and g_x against the sphere centered at center.

    g_x comes from phi by central differences inside each block, so no ghost data is
    needed; the outermost cell layer of every block in x is skipped.
    """
    data = phdf("{:s}/{:s}.out1.final.phdf".format(run_dir, job_id))
    zz, yy, xx = data.GetVolumeLocations(flatten=False)
    phi = data.Get("grav.phi", flatten=False).reshape(xx.shape)

    dx, dy, dz = xx - center[0], yy - center[1], zz - center[2]
    r = np.sqrt(dx**2 + dy**2 + dz**2)
    phi_err = phi - analytic_phi(r)

    gx = -(phi[..., 2:] - phi[..., :-2]) / (xx[..., 2:] - xx[..., :-2])
    ri = r[..., 1:-1]
    gx_exact = np.zeros_like(ri)
    nonzero = ri > 0.0
    gx_exact[nonzero] = analytic_g(ri[nonzero]) * dx[..., 1:-1][nonzero] / ri[nonzero]
    gx_err = gx - gx_exact

    return np.sqrt(np.mean(phi_err**2)), np.sqrt(np.mean(gx_err**2))
