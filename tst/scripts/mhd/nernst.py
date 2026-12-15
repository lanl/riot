# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC, and the U.S. Department
#  of Energy/National Nuclear Security Administration. The Government is granted for
#  itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
#  license in this material to reproduce, prepare derivative works, distribute copies to
#  the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.

#
# Regression test for the Nernst effect of the generalized Ohm's law in fully ionized
# hydrogen (inputs/mhd/nernst.py), with the coefficient nu = (beta_wedge / x_e) k_B tau_e
# / m_e from the output:
#  - half, compress, compress_64, advect, oblique: the field of the first step matches the
#    donor cell constrained transport update of the Nernst velocity u_N = -nu grad_perp
#    T_e of the initial state, reproduced here.
#  - compress, compress_64: the field is expelled from the hot region, and the rate of
#    the first step converges to -d_x(u_N,x B_z) at second order.
#  - half: on the hot half, at B = 0, the coefficient is finite and the Nernst velocity
#    carries no field in.
#  - timestep: on a small square the Nernst limit cfl / max sum_d |u_N,d| / dx sets the
#    step.
# Every run checks that the total and ion energies are unchanged to round-off. Only
# meaningful in a UniformCartesian build; skipped otherwise.

# Modules
import logging
import os
import sys
import numpy as np
import scripts.utils.riot as riot

sys.path.insert(
    0,
    "../external/parthenon/scripts/python/packages/parthenon_tools/parthenon_tools",
)
from phdf import phdf

sys.path.insert(0, "../inputs/mhd")
from nernst import face_field

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
# (problem_id, generator arguments). The first run decides whether the build is
# UniformCartesian.
RUNS = [
    ("nernst_half", ["--case", "half"]),
    ("nernst_compress", ["--case", "compress"]),
    ("nernst_compress_64", ["--case", "compress", "--nx", "64"]),
    ("nernst_advect", ["--case", "advect"]),
    ("nernst_oblique", ["--case", "oblique"]),
    (
        "nernst_timestep",
        ["--case", "compress", "--length", "1.0e-3", "--free_dt", "--nsteps", "2"],
    ),
]
# Defaults of the generator
DEFAULTS = dict(length=1.0, b0=1.5e4, delta=0.5, temp=1.0e7, amp=0.1)
CFL = 0.4
# Max |B - discrete prediction| over max |dB| of the first step, measured 2e-12
# (compress, oblique), 2e-9 (advect) and 2e-8 (half), the residual diffusion
MAX_DISCRETE_ERR = 1.0e-6
# Max |B| on the hot half of half over B0, measured 3e-10, the residual diffusion
# across the jump
MAX_HOT_FIELD = 1.0e-8
# Max |dB_z / dt - continuum| over max |continuum| of the first step at 32^2, measured
# 1.3e-2 (3.2e-3 at 64^2), and the min order of convergence, measured 2.0
MAX_CONTINUUM_ERR = 2.0e-2
MIN_ORDER = 1.8
# Max |dt / Nernst limit - 1|, measured below the 6 digits of the history
MAX_DT_ERR = 1.0e-5
# Max |dE / E| of the total energy, measured 0, and max |du_ion| over the mean ion
# energy, measured 1.4e-15
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def options(args):
    """The generator options of a run, with the defaults"""
    opts = dict(DEFAULTS)
    for key, value in zip(args[::2], args[1::2]):
        if key[2:] in opts:
            opts[key[2:]] = float(value)
    opts["case"] = args[args.index("--case") + 1]
    return opts


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/nernst.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(nranks, "mhd/nernst.rin", ["parthenon/job/problem_id=" + problem_id])


def cartesian(problem_id):
    """Whether the build is UniformCartesian, from the first output of problem_id"""
    data = phdf("build/src/" + problem_id + ".out1.00000.phdf")
    return data.Coordinates == "UniformCartesian"


# Run riot
def run(**kwargs):
    for n, (problem_id, generator_args) in enumerate(RUNS):
        run_one(problem_id, generator_args)
        # The coordinates of the first run decide whether the others are meaningful
        if n == 0 and not cartesian(problem_id):
            return


def grid(data, var, length):
    """var on the global (y, x) grid of the periodic square, its components first, and
    the cell width"""
    q = data.Get(var, flatten=False)
    if q.ndim == 4:
        q = q[:, None]
    dx = data.x[0, 1] - data.x[0, 0]
    nx = int(round(length / dx))
    out = np.zeros((q.shape[1], nx, nx))
    for b in range(q.shape[0]):
        i = np.floor(data.x[b] / dx).astype(int)
        j = np.floor(data.y[b] / dx).astype(int)
        out[:, j[:, None], i[None, :]] = q[b, :, 0]
    return out, dx


def cell_velocity(nu, tele, bc, dx):
    """u_N = -nu (g - bhat (bhat . g)) of the cells, with g the centred gradient"""
    g = np.array(
        [
            (np.roll(tele, -1, axis=1) - np.roll(tele, 1, axis=1)) / (2.0 * dx),
            (np.roll(tele, -1, axis=0) - np.roll(tele, 1, axis=0)) / (2.0 * dx),
            0.0 * tele,
        ]
    )
    bsq = np.sum(bc * bc, axis=0)
    b_g = np.where(bsq > 0.0, np.sum(bc * g, axis=0) / np.where(bsq > 0, bsq, 1.0), 0.0)
    return -nu * (g - bc * b_g)


def discrete_step(u, faces, dx, dt):
    """The cell field after a step of the donor cell Nernst update of the face field
    (B_x on the lower x faces, B_y on the lower y faces, B_z in the cells)"""
    bx, by, bz = faces
    ux, uy, uz = u

    def lo(f, axis):
        return np.roll(f, 1, axis=axis)

    def up(f, axis):
        return np.roll(f, -1, axis=axis)

    # E_z on the lower corners, the mean of the four cells, with B_y upwind along x and
    # B_x upwind along y
    ux_z = 0.25 * (ux + lo(ux, 1) + lo(ux, 0) + lo(lo(ux, 0), 1))
    uy_z = 0.25 * (uy + lo(uy, 1) + lo(uy, 0) + lo(lo(uy, 0), 1))
    ez = -(
        ux_z * np.where(ux_z > 0, lo(by, 1), by)
        - uy_z * np.where(uy_z > 0, lo(bx, 0), bx)
    )
    # E_x on the lower y edges and E_y on the lower x edges, with B_z upwind
    uy_x = 0.5 * (uy + lo(uy, 0))
    uz_x = 0.5 * (uz + lo(uz, 0))
    ex = -(uy_x * np.where(uy_x > 0, lo(bz, 0), bz) - uz_x * by)
    uz_y = 0.5 * (uz + lo(uz, 1))
    ux_y = 0.5 * (ux + lo(ux, 1))
    ey = -(uz_y * bx - ux_y * np.where(ux_y > 0, lo(bz, 1), bz))
    bx1 = bx - dt * (up(ez, 0) - ez) / dx
    by1 = by + dt * (up(ez, 1) - ez) / dx
    bz1 = bz - dt * ((up(ey, 1) - ey) / dx - (up(ex, 0) - ex) / dx)
    return np.array([0.5 * (bx1 + up(bx1, 1)), 0.5 * (by1 + up(by1, 0)), bz1])


def initial_faces(opts, nx, dx):
    """The face field of the generator on the faces of discrete_step"""
    xf = np.broadcast_to(np.arange(nx) * dx, (nx, nx))
    xc = xf + 0.5 * dx
    args = (opts["case"], opts["b0"], opts["delta"], opts["length"])
    return face_field(*args, xf)[0], face_field(*args, xc)[1], face_field(*args, xc)[2]


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    if not cartesian(RUNS[0][0]):
        logger.warning("Skipping " + __name__ + " outside a UniformCartesian build")
        return True
    analyze_status = True
    continuum = {}
    for problem_id, args in RUNS:
        opts = options(args)
        length = opts["length"]
        base = "build/src/" + problem_id + ".out1."
        data0 = phdf(base + "00000.phdf")
        data1 = phdf(base + "00001.phdf")
        data = phdf(base + "final.phdf")
        hst = riot.history(problem_id)
        if any(np.isnan(c).any() for c in hst.values()):
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue

        # Uniform cells, so the totals are the means over the cells
        e0, _ = grid(data0, "c.c.bulk.total_material_energy", length)
        e1, _ = grid(data, "c.c.bulk.total_material_energy", length)
        de = abs(e1.mean() - e0.mean()) / e0.mean()
        u0, _ = grid(data0, "c.c.bulk.internal_energy", length)
        u1, _ = grid(data, "c.c.bulk.internal_energy", length)
        ue0, _ = grid(data0, "c.c.bulk.electron_internal_energy", length)
        ue1, _ = grid(data, "c.c.bulk.electron_internal_energy", length)
        dion = np.abs((u1 - ue1) - (u0 - ue0)).max() / (u0 - ue0).mean()
        logger.debug(
            "{0}: total energy change {1:g}, ion energy change {2:g}".format(
                problem_id, de, dion
            )
        )
        if not de <= MAX_ENERGY_ERR:
            logger.warning("{0}: total energy changed by {1:g}".format(problem_id, de))
            analyze_status = False
        if not dion <= MAX_ION_ERR:
            logger.warning("{0}: ion energy changed by {1:g}".format(problem_id, dion))
            analyze_status = False

        tele, dx = grid(data0, "c.c.bulk.electron_temperature", length)
        nu, _ = grid(data0, "c.c.bulk.nernst_coefficient", length)
        b0, _ = grid(data0, "c.c.bulk.bfield", length)
        b1, _ = grid(data1, "c.c.bulk.bfield", length)
        dt = hst["time"][1] - hst["time"][0]
        u = cell_velocity(nu[0], tele[0], b0, dx)

        if problem_id == "nernst_timestep":
            limit = CFL / np.max((np.abs(u[0]) + np.abs(u[1])) / dx)
            err = abs(dt / limit - 1.0)
            logger.debug(
                "{0}: dt {1:g}, Nernst limit {2:g}".format(problem_id, dt, limit)
            )
            if not err <= MAX_DT_ERR:
                logger.warning(
                    "{0}: dt {1:g} is not the Nernst limit {2:g}".format(
                        problem_id, dt, limit
                    )
                )
                analyze_status = False
            continue

        pred = discrete_step(u, initial_faces(opts, tele.shape[1], dx), dx, dt)
        err = np.abs(b1 - pred).max() / np.abs(b1 - b0).max()
        logger.debug("{0}: discrete field error {1:g}".format(problem_id, err))
        if not err <= MAX_DISCRETE_ERR:
            logger.warning(
                "{0}: discrete field error {1:g} > {2:g}".format(
                    problem_id, err, MAX_DISCRETE_ERR
                )
            )
            analyze_status = False

        if opts["case"] == "half":
            # The hot half, 0 < x < L / 2, at B = 0
            hot = grid(data, "c.c.bulk.bfield", length)[0][:, :, : tele.shape[1] // 2]
            field = np.abs(hot).max() / opts["b0"]
            logger.debug(
                "{0}: field {1:g} on the hot half, nu in [{2:g}, {3:g}]".format(
                    problem_id, field, nu.min(), nu.max()
                )
            )
            if not (
                np.isfinite(nu).all() and nu.min() > 0.0 and field <= MAX_HOT_FIELD
            ):
                logger.warning(
                    "{0}: field {1:g} on the hot half".format(problem_id, field)
                )
                analyze_status = False

        if opts["case"] == "compress":
            # -d_x(u_x B0) = B0 d_x(nu T'), with nu(T) a smooth fit of the cell values
            k = 2.0 * np.pi / length
            x = (np.arange(tele.shape[1]) + 0.5) * dx
            t = opts["temp"] * (1.0 + opts["amp"] * np.sin(k * x))
            dt_dx = opts["temp"] * opts["amp"] * k * np.cos(k * x)
            d2t_dx2 = -opts["temp"] * opts["amp"] * k * k * np.sin(k * x)
            fit = np.polynomial.Polynomial.fit(np.log(tele[0, 0]), np.log(nu[0, 0]), 6)
            nu_c = np.exp(fit(np.log(t)))
            dnu_dt = nu_c / t * fit.deriv()(np.log(t))
            cont = opts["b0"] * (dnu_dt * dt_dx**2 + nu_c * d2t_dx2)
            rate = (b1[2] - b0[2]) / dt
            continuum[tele.shape[1]] = np.abs(rate - cont).max() / np.abs(cont).max()
            # Expelled from the hot region, around x = L / 4
            hot = np.argmax(t)
            expelled = (rate[:, hot] < 0.0).all()
            logger.debug(
                "{0}: continuum error {1:g}, expelled from the hot region {2}".format(
                    problem_id, continuum[tele.shape[1]], expelled
                )
            )
            if not expelled:
                logger.warning(problem_id + ": field not expelled from the hot region")
                analyze_status = False
            if tele.shape[1] == 32 and not continuum[32] <= MAX_CONTINUUM_ERR:
                logger.warning(
                    "{0}: continuum error {1:g} > {2:g}".format(
                        problem_id, continuum[32], MAX_CONTINUUM_ERR
                    )
                )
                analyze_status = False

    if 32 in continuum and 64 in continuum:
        order = np.log2(continuum[32] / continuum[64])
        logger.debug("Order of the rate in dx {0:g}".format(order))
        if not order >= MIN_ORDER:
            logger.warning("Order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False
    return analyze_status
