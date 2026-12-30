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

# Electron conduction of an axial (z) Fourier mode in r-z cylindrical coordinates, with a
# statically refined region. The temperature has no radial dependence, so any radial
# variation is spurious, and the decay is checked against the analytic solution.
# tst/scripts/ionization/conduction_cylindrical_constant.py runs this deck with
# overrides as a constant-state (no-flux) test.
#
# Requires a build with -DPARTHENON_COORDINATES=UniformCylindrical.

import riot


def make_input():
    riot.input("riot", problem="conduction_analytic", trap_fpes=False, verbose=False)
    riot.input("parthenon/job", problem_id="conduction_cylindrical_axial")
    riot.input(
        "parthenon/output1",
        variables=["c.c.bulk.electron_temperature"],
        file_type="hdf5",
        dt=1.0e-4,
    )
    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=1.0e-4,
        integrator="rk2",
        ncycle_out=100,
        dt_force=1.0e-6,
    )
    riot.input(
        "parthenon/mesh",
        refinement="static",
        nghost=2,
        multigrid=True,
        nx1=16,
        x1min=0.0,
        x1max=1.0,
        ix1_bc="reflecting",
        ox1_bc="outflow",
        nx2=64,
        x2min=-5.0,
        x2max=5.0,
        ix2_bc="periodic",
        ox2_bc="periodic",
        nx3=1,
        x3min=0.0,
        x3max=6.283185307179586,
        ix3_bc="periodic",
        ox3_bc="periodic",
    )
    riot.input("parthenon/meshblock", nx1=8, nx2=16, nx3=1)
    riot.input(
        "parthenon/static_refinement0",
        x1min=0.0,
        x1max=1.0,
        x2min=-2.5,
        x2max=0.0,
        x3min=0.0,
        x3max=6.283185307179586,
        level=1,
    )
    riot.input("materials", sparse_dealloc=False)
    riot.input("material0", eos="eos", electron_eos="eos")
    riot.input(
        "eos",
        eos_type="IdealGas",
        Gamma=1.4,
        Cv=2.0,
        mean_atomic_mass=1,
        mean_atomic_number=1,
    )
    riot.input(
        "conduction_analytic",
        rho0=4.0,
        nx=0,
        ny=2,
        nz=0,
        amplitude=0.5,
        constant=1.0,
    )
    riot.input(
        "physics",
        hydro=True,
        ionization=True,
        sparse_physics=False,
        strength=False,
        fixed_fluid=True,
    )
    riot.input("hydro", recon="plm", riemann="hllc", cfl=0.8, amr_interface=True)
    riot.input(
        "ionization",
        root_tol=1.0e-20,
        fully_ionized=True,
        electron_ion_coupling=False,
        electron_thermal_conduction=True,
        electron_conductivity_model="constant",
        electron_conductivity=5.0,
    )
    riot.input(
        "ionization/linear_solver_params",
        residual_tolerance=1.0e-12,
        max_coarsenings=10000,
        precondition=True,
        max_iterations=200,
        smoother="SRJ2",
        print_per_step=False,
    )


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
