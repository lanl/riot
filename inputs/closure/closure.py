#!/usr/bin/env python3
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

# A uniform, periodic mixture out of pressure and temperature equilibrium.  The closure
# (closure/pressure, closure/thermal, their rates and schedule) and physics/fixed_fluid
# are set on the command line.

import argparse
import riot

# Ideal gases: (Gamma, Cv, volume fraction, rho, temperature)
IDEAL = [
    (1.4, 1.0, 0.4, 1.0, 1000.0),
    (5.0 / 3.0, 3.0, 0.6, 0.5, 200.0),
    (1.2, 2.0, 1.0e-3, 2.0, 500.0),
]

# be_shell beryllium, with a realistic Cv, against a hot light gas
BERYLLIUM = dict(
    eos_type="Gruneisen",
    C0=1.287e6,
    s1=1.124,
    s2=0.0,
    s3=0.0,
    G0=2.0,
    b=0.0,
    rho0=1.845,
    T0=0.0,
    P0=0.0,
    Cv=1.82e7,
)
GRUNEISEN = [
    (5.0 / 3.0, 2.0e7, 0.5, 0.1, 3000.0),
    (None, None, 0.5, 1.84, 300.0),
]


def materials(eos, nmat):
    if eos == "gruneisen":
        return GRUNEISEN
    return IDEAL[:nmat]


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eos", choices=["ideal", "gruneisen"], default="ideal")
    parser.add_argument("--nmat", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument(
        "--equilibrated",
        action="store_true",
        help="Start the ideal gases at a common pressure and temperature",
    )
    args = parser.parse_args()
    mats = materials(args.eos, args.nmat)
    if args.equilibrated:
        assert args.eos == "ideal"
        p, T = 300.0, 400.0
        mats = [(g, cv, a, p / ((g - 1.0) * cv * T), T) for g, cv, a, _, _ in mats]
    vf = [m[2] for m in mats]
    vf = [a / sum(vf) for a in vf]

    riot.input("riot", problem="region_pgen", trap_fpes=False)
    riot.input("parthenon/job", problem_id="closure")

    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.mat.volume_fraction",
            "c.c.mat.rho",
            "c.c.mat.total_material_energy",
            "c.m.rho",
            "c.m.sie",
            "c.m.pressure",
            "c.m.temperature",
            "c.c.bulk.pressure",
            "c.c.bulk.temperature",
            "c.c.bulk.total_energy",
            "c.c.bulk.momentum",
        ],
        file_type="hdf5",
        dt=0.05,
    )

    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=5.0,
        integrator="rk2",
        ncycle_out=100,
        dt_force=0.01,
    )

    riot.input(
        "parthenon/mesh",
        nghost=2,
        nx1=4,
        x1min=-0.5,
        x1max=0.5,
        ix1_bc="periodic",
        ox1_bc="periodic",
        nx2=1,
        x2min=-0.5,
        x2max=0.5,
        ix2_bc="periodic",
        ox2_bc="periodic",
        nx3=1,
        x3min=-0.5,
        x3max=0.5,
        ix3_bc="periodic",
        ox3_bc="periodic",
    )

    riot.input("materials", sparse_dealloc=False)
    for m, (g, cv, _, _, _) in enumerate(mats):
        riot.input(f"material{m}", eos=f"eos{m}")
        if g is None:
            riot.input(f"eos{m}", **BERYLLIUM)
        else:
            riot.input(f"eos{m}", eos_type="IdealGas", Gamma=g, Cv=cv)

    state = {}
    for m, (_, _, _, rho, T) in enumerate(mats):
        state[f"c_c_mat_volume_fraction_{m}"] = vf[m]
        state[f"c_m_rho_{m}"] = rho
        state[f"c_m_temperature_{m}"] = T
    riot.input("region0", mask_type="background", matid=list(range(len(mats))), **state)

    riot.input("physics", hydro=True, fixed_fluid=False)
    riot.input("hydro", temp_floor=1.0e-10)
    riot.input("closure", pressure="rate", thermal="rate", tau_p=1.0, tau_T=1.0)


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
