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

# Regression test of the electron heat-flux limiter. One implicit step of a large
# Spitzer-Harm Fourier mode in a hot, low-density, fully ionized plasma, where the
# Spitzer-Harm flux exceeds the free-streaming flux q_fs = n_e k T_e (k T_e / m_e)^(1/2)
# by up to ~35x, is run without and with the limiter (f = 0.5), on several blocks and two
# ranks. The update is conservative, so the face fluxes F are recovered exactly from the
# change of the electron energy in each cell. The limited flux must be the harmonic
# combination F = F_SH / (1 + |F_SH| / (f q_fs)) of the unlimited one, with q_fs the mean
# of the two adjacent cells: it saturates at f q_fs where F_SH >> f q_fs and equals F_SH
# where F_SH << f q_fs. The step is short enough that the temperature hardly changes, so
# both fluxes are those of the start-of-step temperature (at which the lagged limiter is
# evaluated) up to a relative error ~1e-4. The unlimited run also checks that the limiter
# is off by default.

import logging

import numpy as np
from phdf import phdf

import scripts.utils.conduction as conduction

file_id = "ionization/conduction_energy_conservation"
problem_id = "conduction_flux_limiter"
logger = logging.getLogger("riot" + __name__[7:])

fraction = 0.5
dt = 1.0e-24
# CouplingModelConstants (src/ionization/ionization_base.hpp)
kberg = 1.3807e-16
me = 9.10938e-28

arguments = [
    "parthenon/time/nlim=1",
    f"parthenon/time/dt_force={dt}",
    f"parthenon/output1/dt={dt}",
    "parthenon/output1/variables=c.c.bulk.electron_temperature,"
    "c.c.bulk.electron_internal_energy,c.c.bulk.electron_number_density",
    "parthenon/meshblock/nx1=32",
    "conduction_analytic/nx=1",
    "conduction_analytic/rho0=1.0e-6",
    "conduction_analytic/constant=3.0e7",
    "conduction_analytic/amplitude=2.4e7",
    "ionization/fully_ionized=true",
    "ionization/electron_conductivity_model=spitzer_volume_average_arithmetic",
    "ionization/conduction_nonlinear_tolerance=1.0e-13",
]


def run(**kwargs):
    logger.debug("Runnning test " + __name__)
    conduction.run(file_id, problem_id + "_unlimited", 2, arguments)
    conduction.run(
        file_id,
        problem_id + "_limited",
        2,
        arguments
        + [
            "ionization/electron_flux_limiter=true",
            f"ionization/electron_flux_limit_fraction={fraction}",
        ],
    )


def ordered(data, variable):
    """Cell values of a 1D mesh in order of increasing x."""
    values = data.Get(variable, flatten=False).reshape(data.NumBlocks, -1)
    x = data.x.reshape(data.NumBlocks, -1)
    order = np.argsort(x.ravel())
    return values.ravel()[order]


def fluxes(run_id):
    """Face fluxes F_{i+1/2} and face-mean free-streaming fluxes q_fs of one step."""
    start = phdf("build/src/" + run_id + ".out1.00000.phdf")
    end = phdf("build/src/" + run_id + ".out1.final.phdf")
    energy = ordered(start, "c.c.bulk.electron_internal_energy")
    change = ordered(end, "c.c.bulk.electron_internal_energy") - energy
    temperature = ordered(start, "c.c.bulk.electron_temperature")
    density = ordered(start, "c.c.bulk.electron_number_density")
    dx = (start.xf.max() - start.xf.min()) / temperature.size
    step = end.Time - start.Time
    # dE_i = -(F_{i+1/2} - F_{i-1/2}) dt / dx on the periodic mesh; the mode is symmetric
    # about its extrema, so the mean face flux is zero
    flux = -np.cumsum(change) * dx / step
    flux -= flux.mean()
    kt = kberg * temperature
    q_fs = density * kt * np.sqrt(kt / me)
    return flux, 0.5 * (q_fs + np.roll(q_fs, -1))


def analyze():
    logger.debug("Analyzing test " + __name__)
    unlimited, q_face = fluxes(problem_id + "_unlimited")
    limited, _ = fluxes(problem_id + "_limited")
    limit = fraction * q_face

    # the problem must exercise both regimes of the limiter
    ratio = np.abs(unlimited) / limit
    regimes = conduction.within(
        logger, "1 / max(F_SH / (f q_fs))", 1.0 / np.max(ratio), 0.1
    ) and conduction.within(logger, "min(F_SH / (f q_fs))", np.min(ratio), 0.1)

    expected = unlimited / (1.0 + np.abs(unlimited) / limit)
    harmonic = conduction.within(
        logger,
        "max |F - F_SH / (1 + |F_SH| / (f q_fs))| / max |F|",
        np.max(np.abs(limited - expected)) / np.max(np.abs(expected)),
        1.0e-3,
    )
    bounded = conduction.within(
        logger, "max |F| / (f q_fs)", np.max(np.abs(limited) / limit), 1.0
    )
    return regimes and harmonic and bounded
