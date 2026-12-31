//========================================================================================
// (C) (or copyright) 2024-2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================
// This file was made in part with generative AI.

// Conductive thermal diffusion of a sinusoidal temperature (electron or ion, selected by
// conduction_analytic/species) with a constant conductivity K:
//   T = T0 + beta sin(k.x) exp(-|k|^2 D t),  D = K / (rho c_v),
// with k = 2 pi (nx/Lx, ny/Ly, nz/Lz). UserWorkAfterLoop appends to
// <problem_id>-errs.dat the volume-averaged L1 error of the temperature, the relative
// change of the total electron and material energies (conservation), and the L1 norm of
// the analytic change T(t) - T(0) (the size of the signal the error is measured against).

#include <limits>

#include <singularity-eos/eos/eos.hpp>

#include "ionization/ionization_base.hpp"
#include "riot_pgen/pgen.hpp"

namespace conduction_analytic {

using parthenon::ParArray1D;
using namespace RiotEOS;

//----------------------------------------------------------------------------------------
//! \fn  void conduction_analytic::ProblemGenerator
//! \brief
void ProblemGenerator(MeshBlock *pmb, ParameterInput *pin) {
  using parthenon::MakePackDescriptor;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto &rc = pmb->meshblock_data.Get();

  for (auto &var : rc->GetVariableVector()) {
    if (!var->IsAllocated()) pmb->AllocateSparse(var->label());
  }

  static auto desc = MakePackDescriptor<
      cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccmat::internal_energy,
      ccmat::volume_fraction, ccbulk::total_material_energy, ccbulk::momentum,
      ccbulk::temperature, ccbulk::electron_temperature, ccbulk::electron_internal_energy,
      ccbulk::electron_pressure, ccbulk::pressure, ccbulk::electron_number_density,
      ccmat::ionization_zbar, cm::ionization_zbar>((pmb->resolved_packages).get());
  auto v = desc.GetPack(rc.get());

  // EoS (assuming single material)
  auto mat_pkg = pmb->packages.Get("materials");
  const auto &ion_eos = mat_pkg->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &electron_eos = mat_pkg->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &eos_from_matid =
      mat_pkg->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  // Problem parameters
  const Real rho0 = pin->GetReal("conduction_analytic", "rho0");
  const Real constant = pin->GetReal("conduction_analytic", "constant");
  const Real beta = pin->GetReal("conduction_analytic", "amplitude");
  // Uniform x-velocity of the (fixed) fluid. Conduction is Galilean invariant, so the
  // solution must not depend on it; it tests that only thermal energy is conducted.
  const Real velocity = pin->GetOrAddReal("conduction_analytic", "velocity", 0.0);
  const int nx = pin->GetInteger("conduction_analytic", "nx");
  const int ny = pin->GetInteger("conduction_analytic", "ny");
  const int nz = pin->GetInteger("conduction_analytic", "nz");
  const auto &ionization_options = pmb->packages.Get("ionization");
  const bool fully_ionized = ionization_options->Param<bool>("fully_ionized");

  const Mesh *pmesh = pmb->pmy_mesh;
  const parthenon::RegionSize &mesh_size = pmesh->mesh_size;
  const Real dx1_mesh = (mesh_size.xmax(X1DIR) - mesh_size.xmin(X1DIR));
  const Real dx2_mesh = (mesh_size.xmax(X2DIR) - mesh_size.xmin(X2DIR));
  const Real dx3_mesh = (mesh_size.xmax(X3DIR) - mesh_size.xmin(X3DIR));

  // wavevector
  const Real kx = 2.0 * M_PI * nx / dx1_mesh;
  const Real ky = 2.0 * M_PI * ny / dx2_mesh;
  const Real kz = 2.0 * M_PI * nz / dx3_mesh;

  // Indexing
  IndexRange ib = pmb->cellbounds.GetBoundsI(IndexDomain::entire);
  IndexRange jb = pmb->cellbounds.GetBoundsJ(IndexDomain::entire);
  IndexRange kb = pmb->cellbounds.GetBoundsK(IndexDomain::entire);

  auto &coords = pmb->coords;

  const int mat_id = 0;

  pmb->par_for(
      "ProblemGenerator::conduction_analytic", kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int k, const int j, const int i) {
        const Real x = coords.Xc<parthenon::X1DIR>(i);
        const Real y = coords.Xc<parthenon::X2DIR>(j);
        const Real z = coords.Xc<parthenon::X3DIR>(k);

        const Real dx = coords.Dxf<parthenon::X1DIR>(i);
        const Real dy = coords.Dxf<parthenon::X2DIR>(j);
        const Real dz = coords.Dxf<parthenon::X3DIR>(k);

        // EoS parameters and lambdas
        const Real abar = ion_eos[mat_id].MeanAtomicMass();
        const Real znuc = ion_eos[mat_id].MeanAtomicNumber();
        const int eos_id = eos_from_matid(mat_id);
        auto &eose = electron_eos(eos_id);
        auto &eosi = ion_eos(eos_id);
        RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, 0, k, j, i);

        // density and vol frac
        v(0, ccmat::rho(0), k, j, i) = rho0;
        v(0, ccmat::volume_fraction(mat_id), k, j, i) = 1.0;

        // electron temperature - Fourier mode
        // solution at t=0
        const Real Te = constant + cell_average_solution(x, y, z, dx, dy, dz, kx, ky, kz,
                                                         beta, 0.0, 0.0);
        v(0, ccbulk::electron_temperature(), k, j, i) = Te;
        // set Ti = Te
        const Real Ti = Te;
        v(0, ccbulk::temperature(), k, j, i) = Ti;

        Real zbar;
        Ionization::ComputeIonizationState(abar, znuc, rho0, Te, zbar, fully_ionized);
        const Real ne = rho0 / abar / 1.66054e-24 * zbar;
        v(0, ccbulk::electron_number_density(), k, j, i) = ne;
        v(0, ccmat::ionization_zbar(mat_id), k, j, i) = rho0 * zbar;
        // have to set prim zbar also because it's used in the eos calls below
        v(0, cm::ionization_zbar(mat_id), k, j, i) = zbar;

        // internal energy density
        const Real sie_e =
            eose.InternalEnergyFromDensityTemperature(rho0, Te, lambda[mat_id]);
        const Real sie_i =
            eosi.InternalEnergyFromDensityTemperature(rho0, Ti, lambda[mat_id]);
        const Real ue = sie_e * rho0;
        const Real ui = sie_i * rho0;

        // electron and total material energy (the latter includes the kinetic energy)
        v(0, ccbulk::electron_internal_energy(), k, j, i) = ue;
        v(0, ccbulk::momentum(0), k, j, i) = rho0 * velocity;
        v(0, ccbulk::total_material_energy(), k, j, i) =
            ui + ue + 0.5 * rho0 * velocity * velocity;

        // electron and total pressure
        const Real pe = eose.PressureFromDensityTemperature(rho0, Te, lambda[mat_id]);
        const Real pi = eosi.PressureFromDensityTemperature(rho0, Ti, lambda[mat_id]);
        v(0, ccbulk::electron_pressure(), k, j, i) = pe;
        v(0, ccbulk::pressure(), k, j, i) = pi + pe;
      });

  return;
}

//----------------------------------------------------------------------------------------
//! \fn  void conduction_analytic::ProblemModifier
//! \brief
void ProblemModifier(parthenon::ParthenonManager *pman) {
  pman->app_input->UserWorkAfterLoop = conduction_analytic::UserWorkAfterLoop;
}

//----------------------------------------------------------------------------------------
//! \fn  void conduction_analytic::UserWorkAfterLoop
//! \brief
void UserWorkAfterLoop(Mesh *pmesh, ParameterInput *pin, parthenon::SimTime &tm) {
  // packing
  using parthenon::MakePackDescriptor;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  const int nvars = 7;
  auto &md = pmesh->mesh_data.Get();
  static auto desc = MakePackDescriptor<
      cm::lT_cache, cm::lr_cache, cm::rho, ccmat::rho, ccmat::internal_energy,
      ccmat::volume_fraction, ccbulk::total_material_energy, ccbulk::momentum,
      ccbulk::temperature, ccbulk::electron_temperature, ccbulk::electron_internal_energy,
      ccbulk::electron_pressure, ccbulk::pressure, ccbulk::electron_number_density,
      cm::ionization_zbar>(md.get());
  auto v = desc.GetPack(md.get());

  // EoS (assuming single material)
  auto mat_pkg = pmesh->packages.Get("materials");
  const auto &ion_eos = mat_pkg->Param<RiotEOS::EOS_Array_t>("d.d.EOS");
  const auto &electron_eos = mat_pkg->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &eos_from_matid =
      mat_pkg->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");

  // Problem parameters
  const Real rho0 = pin->GetReal("conduction_analytic", "rho0");
  const Real constant = pin->GetReal("conduction_analytic", "constant");
  const Real beta = pin->GetReal("conduction_analytic", "amplitude");
  const Real velocity = pin->GetOrAddReal("conduction_analytic", "velocity", 0.0);
  const int nx = pin->GetInteger("conduction_analytic", "nx");
  const int ny = pin->GetInteger("conduction_analytic", "ny");
  const int nz = pin->GetInteger("conduction_analytic", "nz");
  const auto &ionization_options = pmesh->packages.Get("ionization");
  // Which species' conduction is being verified: the numerical temperature and the
  // conductivity compared against the analytic Fourier-mode decay.
  const std::string species =
      pin->GetOrAddString("conduction_analytic", "species", "electron");
  PARTHENON_REQUIRE(species == "electron" || species == "ion",
                    "conduction_analytic/species must be electron or ion");
  const bool ion_species = (species == "ion");
  const Real conductivity =
      ion_species ? ionization_options->Param<Real>("ion_conductivity")
                  : ionization_options->Param<Real>("electron_conductivity");
  const bool fully_ionized = ionization_options->Param<bool>("fully_ionized");

  const parthenon::RegionSize &mesh_size = pmesh->mesh_size;
  const Real dx1_mesh = (mesh_size.xmax(X1DIR) - mesh_size.xmin(X1DIR));
  const Real dx2_mesh = (mesh_size.xmax(X2DIR) - mesh_size.xmin(X2DIR));
  const Real dx3_mesh = (mesh_size.xmax(X3DIR) - mesh_size.xmin(X3DIR));

  // wavevector
  const Real kx = 2.0 * M_PI * nx / dx1_mesh;
  const Real ky = 2.0 * M_PI * ny / dx2_mesh;
  const Real kz = 2.0 * M_PI * nz / dx3_mesh;

  const int mat_id = 0;

  // indexing
  IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior);

  // Error reductions
  RiotUtils::array_type<Real, nvars> l1_err;
  parthenon::par_reduce(
      parthenon::loop_pattern_mdrange_tag, "conduction_analytic errors", DevExecSpace(),
      0, md->NumBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i,
                    RiotUtils::array_type<Real, nvars> &rsum) {
        // Capture coordinates this Meshblock
        auto coords = v.GetCoordinates(b);
        const Real x = coords.Xc<X1DIR>(i);
        const Real y = coords.Xc<X2DIR>(j);
        const Real z = coords.Xc<X3DIR>(k);
        const Real dx = coords.Dxf<parthenon::X1DIR>(i);
        const Real dy = coords.Dxf<parthenon::X2DIR>(j);
        const Real dz = coords.Dxf<parthenon::X3DIR>(k);
        const Real vol = coords.CellVolume(k, j, i);

        const int eos_id = eos_from_matid(mat_id);
        auto &eose = electron_eos(eos_id);
        auto &eosi = ion_eos(eos_id);
        RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);

        // specific heat of the conducting species - should be constant so just pass any
        // temperature
        const Real cv =
            ion_species
                ? eosi.SpecificHeatFromDensityTemperature(rho0, 1., lambda[mat_id])
                : eose.SpecificHeatFromDensityTemperature(rho0, 1., lambda[mat_id]);
        // diffusion coefficient
        const Real D = conductivity / (rho0 * cv);

        // Analytic solution
        const Real T_true = constant + cell_average_solution(x, y, z, dx, dy, dz, kx, ky,
                                                             kz, beta, D, tm.time);

        // Numerical solution
        const Real T_num = ion_species ? v(b, ccbulk::temperature(), k, j, i)
                                       : v(b, ccbulk::electron_temperature(), k, j, i);
        // The problem starts with Te = Ti = T_initial
        const Real T_initial = constant + cell_average_solution(x, y, z, dx, dy, dz, kx,
                                                                ky, kz, beta, D, 0.0);
        Real zbar_initial;
        Ionization::ComputeIonizationState(eosi.MeanAtomicMass(), eosi.MeanAtomicNumber(),
                                           rho0, T_initial, zbar_initial, fully_ionized);
        RiotEOS::LambdaIndexerSimple initial_lambda(zbar_initial);
        const Real electron_energy_initial =
            rho0 *
            eose.InternalEnergyFromDensityTemperature(rho0, T_initial, initial_lambda);
        const Real ion_energy_initial = rho0 * eosi.InternalEnergyFromDensityTemperature(
                                                   rho0, T_initial, initial_lambda);

        // Compute errors
        rsum.my_array[0] += vol * std::abs(T_true - T_num);
        rsum.my_array[1] += vol * v(b, ccbulk::electron_internal_energy(), k, j, i);
        rsum.my_array[2] += vol * electron_energy_initial;
        rsum.my_array[3] += vol * v(b, ccbulk::total_material_energy(), k, j, i);
        rsum.my_array[4] += vol * (electron_energy_initial + ion_energy_initial +
                                   0.5 * rho0 * velocity * velocity);
        rsum.my_array[5] += vol;
        rsum.my_array[6] += vol * std::abs(T_true - T_initial);
      },
      RiotUtils::GlobalSum<Real, Kokkos::HostSpace, nvars>(l1_err));
  Kokkos::fence();

#ifdef MPI_PARALLEL
  MPI_Allreduce(MPI_IN_PLACE, &(l1_err.my_array[0]), nvars, MPI_PARTHENON_REAL, MPI_SUM,
                MPI_COMM_WORLD);
#endif // MPI_PARALLEL

  l1_err.my_array[0] /= l1_err.my_array[5];
  l1_err.my_array[6] /= l1_err.my_array[5];

  const Real final_err = l1_err.my_array[0];
  const Real decay_l1 = l1_err.my_array[6];
  const Real electron_energy_err =
      std::abs(l1_err.my_array[1] - l1_err.my_array[2]) /
      std::max(std::abs(l1_err.my_array[2]), std::numeric_limits<Real>::min());
  const Real total_energy_err =
      std::abs(l1_err.my_array[3] - l1_err.my_array[4]) /
      std::max(std::abs(l1_err.my_array[4]), std::numeric_limits<Real>::min());

  // root process opens output file and writes out errors
  if (parthenon::Globals::my_rank == 0) {
    std::string fname;
    fname.assign(pin->GetString("parthenon/job", "problem_id"));
    fname.append("-errs.dat");
    FILE *pfile;

    // The file exists -- reopen the file in append mode
    if ((pfile = std::fopen(fname.c_str(), "r")) != nullptr) {
      if ((pfile = std::freopen(fname.c_str(), "a", pfile)) == nullptr) {
        PARTHENON_FAIL("Error output file could not be opened");
      }

      // The file does not exist -- open the file in write mode and add headers
    } else {
      if ((pfile = std::fopen(fname.c_str(), "w")) == nullptr) {
        PARTHENON_FAIL("Error output file could not be opened");
      }
      std::fprintf(pfile, "# Nx1  Nx2  Nx3   Ncycle  T-L1          Electron-Energy  "
                          "Total-Energy  Decay-L1");
      std::fprintf(pfile, "\n");
    }

    // write errors
    std::fprintf(pfile, "%04d", pmesh->mesh_size.nx(X1DIR));
    std::fprintf(pfile, "  %04d", pmesh->mesh_size.nx(X2DIR));
    std::fprintf(pfile, "  %04d", pmesh->mesh_size.nx(X3DIR));
    std::fprintf(pfile, "  %05d  %e  %e  %e  %e", tm.ncycle, final_err,
                 electron_energy_err, total_energy_err, decay_l1);
    std::fprintf(pfile, "\n");
    std::fclose(pfile);
  }

  return;
}

} // namespace conduction_analytic
