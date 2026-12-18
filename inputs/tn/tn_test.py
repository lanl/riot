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

# DT fuel at fixed density and temperature, sharing each cell with an
# inert ideal gas at the same temperature and INERT_P of the pressure, so that the inert
# heat capacity is negligible (--alpha 1 for the fuel alone). The closure is set on the
# command line.

import argparse
from pathlib import Path
import riot

ifile_dir = Path(__file__).resolve().parent

M_D, M_T = 2.01410208, 3.01550056
RHO_FUEL = M_D + M_T
T_KEV = 1.0e3 * 1.602176634e-12 / 1.380649e-16
FUEL = dict(Gamma=1.4, Cv=3.0e12)
INERT = dict(Gamma=5.0 / 3.0, Cv=1.0e12)
INERT_P = 1.0e-12


def inert_density():
    p = INERT_P * (FUEL["Gamma"] - 1.0) * RHO_FUEL * FUEL["Cv"] * T_KEV
    return p / ((INERT["Gamma"] - 1.0) * INERT["Cv"] * T_KEV)


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.4, help="Fuel volume fraction")
    alpha = parser.parse_args().alpha

    riot.input("riot", problem="region_pgen", trap_fpes=False)
    riot.input("parthenon/job", problem_id="tn_test")

    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.mat.rho",
            "c.c.mat.iso",
            "c.c.mat.volume_fraction",
            "c.m.temperature",
            "c.m.pressure",
            "c.c.bulk.total_energy",
        ],
        file_type="hdf5",
        dt=1.0e-9,
    )

    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=1.0e-8,
        integrator="rk2",
        ncycle_out=1,
    )

    riot.input(
        "parthenon/mesh",
        nghost=2,
        refinement="none",
        nx1=4,
        x1min=0.0,
        x1max=4.0,
        ix1_bc="reflecting",
        ox1_bc="reflecting",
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
    riot.input("parthenon/meshblock", nx1=4, nx2=1, nx3=1)

    riot.input("materials", sparse_dealloc=False)
    riot.input(
        "material0",
        eos_type="IdealGas",
        **FUEL,
        isotope0=1002,
        isotope0_mfrac=M_D / RHO_FUEL,
        isotope1=1003,
        isotope1_mfrac=M_T / RHO_FUEL,
        isotope2=2004,
        isotope3="0001",
    )
    state = dict(
        c_c_mat_volume_fraction_0=alpha, c_m_rho_0=RHO_FUEL, c_m_temperature_0=T_KEV
    )
    if alpha < 1.0:
        riot.input("material1", eos_type="IdealGas", **INERT)
        state.update(
            c_c_mat_volume_fraction_1=1.0 - alpha,
            c_m_rho_1=inert_density(),
            c_m_temperature_1=T_KEV,
        )
    riot.input(
        "region0", mask_type="background", matid=[0, 1] if alpha < 1.0 else [0], **state
    )

    riot.input("physics", hydro=True, scalars=False, tn=True, sparse_physics=False)
    riot.input("hydro", recon="plm", cfl=0.9, temp_floor=1.0e-10)
    riot.input("isotope_data", filename=ifile_dir / "dummy_tn_data.hdf5")
    riot.input("tnburn", reaction0="d+t->n+a", deposit_locally_1=True)


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
