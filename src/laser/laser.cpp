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

#include "laser.hpp"
#include "materials/materials.hpp"
#include "microphysics/eos_riot.hpp"
#include "riot_utils/riot_utils.hpp"
#include "variables.hpp"

namespace Laser {

using LaserFacePts_t = std::array<std::array<std::vector<Real>, sample::nvalues>, 6>;

void AddLaser(ParameterInput *pbase, const std::string &laser_name, LaserInfo &laser_info,
              const int laser_id, const int ndim) {
  // allow for a separate file containing info for this laser
  ParameterInput plaser;
  ParameterInput *pin = pbase;
  std::string name = laser_name;
  if (pin->DoesParameterExist(name, "laser_file")) {
    plaser = ParameterInput(pin->GetString(name, "laser_file"));
    if (pin->DoesParameterExist(name, "name")) name = pin->GetString(name, "name");
    pin = &plaser;
  }

  // get power vs time for this laser
  auto time = pin->GetVector<Real>(name, "time_ns");
  auto power = pin->GetVector<Real>(name, "power_watts");
  PARTHENON_REQUIRE_THROWS(time.size() == power.size(),
                           "laser time and power must be same size.");
  PARTHENON_REQUIRE_THROWS(time.size() > 1,
                           "laser time/power must have at least two values.");
  laser_info.energy.emplace_back(LaserEnergy(time, power));

  // get it's wavelength
  auto wavelength = 1.e-7 * pin->GetOrAddReal(name, "wavelength_nm", 351.0);
  laser_info.wavelength.push_back(wavelength);

  // build the local grid to span the laser profile
  LaserGrid lg(pin, name);

  // now get laser pointing
  auto lens_x = pin->GetVector<Real>(name, "lens_x");
  auto target_x = pin->GetVector<Real>(name, "target_x");
  Real target_size_ratio = pin->GetReal(name, "target_size_ratio");
  Real phit = pin->GetReal(name, "phi");
  auto pax = pin->GetString(name, "phi_axis");
  // permute coordinates to enable different reference axes
  int ix, iy, iz;
  std::array<int, 3> inv;
  if (pax == "x" || pax == "X") {
    ix = 1;
    inv[0] = 2;
    iy = 2;
    inv[1] = 0;
    iz = 0;
    inv[2] = 1;
  } else if (pax == "y" || pax == "Y") {
    ix = 2;
    inv[0] = 1;
    iy = 0;
    inv[1] = 2;
    iz = 1;
    inv[2] = 0;
  } else if (pax == "z" || pax == "Z") {
    ix = 0;
    inv[0] = 0;
    iy = 1;
    inv[1] = 1;
    iz = 2;
    inv[2] = 2;
  } else {
    PARTHENON_FAIL(pax + " is an invalid selection for phi_axis in " + name);
  }

  // build local 2d coordinate system orthogonal to the beam centerline
  std::vector<Real> d{lens_x[0] - target_x[0], lens_x[1] - target_x[1],
                      lens_x[2] - target_x[2]};
  Real dmag = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  Real dnorm = std::sqrt(d[ix] * d[ix] + d[iy] * d[iy]);
  PARTHENON_REQUIRE(dmag * dnorm > 0.0,
                    "lens and target are colocated or else their difference vector "
                    "points exactly along phi_axis, so change phi_axis");
  std::array<Real, 3> n1{
      -1.0 / dnorm * (d[ix] * d[iz] / dmag * std::cos(phit) + d[iy] * std::sin(phit)),
      1.0 / dnorm * (d[ix] * std::sin(phit) - d[ix] * d[iz] / dmag * std::cos(phit)),
      dnorm / dmag * std::cos(phit)};
  std::array<Real, 3> n2{
      1.0 / dnorm * (d[ix] * d[iz] / dmag * std::sin(phit) - d[iy] * std::cos(phit)),
      1.0 / dnorm * (d[iy] * d[iz] / dmag * std::sin(phit) + d[ix] * std::cos(phit)),
      -dnorm / dmag * std::sin(phit)};

  // permute lens and target locations to deal with different phi_axis specs
  std::array<Real, 3> lp{lens_x[ix], lens_x[iy], lens_x[iz]};
  std::array<Real, 3> tp{target_x[ix], target_x[iy], target_x[iz]};

  // get domain boundaries so we can initialize the particles there
  std::array<Real, 3> xmin, xmax;
  xmin[0] = pin->GetReal("parthenon/mesh", "x1min");
  xmax[0] = pin->GetReal("parthenon/mesh", "x1max");
  xmin[1] = pin->GetReal("parthenon/mesh", "x2min");
  xmax[1] = pin->GetReal("parthenon/mesh", "x2max");
  xmin[2] = pin->GetReal("parthenon/mesh", "x3min");
  xmax[2] = pin->GetReal("parthenon/mesh", "x3max");

  // semi-major/minor axes of the lens and target
  auto [lens_a, lens_b] = lg.Axes();
  auto target_a = target_size_ratio * lens_a;
  auto target_b = target_size_ratio * lens_b;

  // now actually fill in the laser_info object with initial particle positions and
  // weights
  auto n = lg.NumSamples();
  std::array<Real, 3> xl, xt, nray, lambda, trial;
  for (int i = 0; i < n; i++) {
    auto [r, th, w] = lg.LocationAndWeight(i);
    auto sth = std::sin(th);
    auto cth = std::cos(th);
    for (int j = 0; j < 3; j++) {
      xl[j] = lp[inv[j]] + r * lens_a * n1[inv[j]] * cth + r * lens_b * n2[inv[j]] * sth;
      xt[j] =
          tp[inv[j]] + r * target_a * n1[inv[j]] * cth + r * target_b * n2[inv[j]] * sth;
      nray[j] = xt[j] - xl[j];
    }
    auto nmag = std::sqrt(nray[0] * nray[0] + nray[1] * nray[1] + nray[2] * nray[2]);
    for (auto &nr : nray)
      nr /= nmag;

    // find step size lambda along nray that puts ray at entry point into [xmin, xmax]
    int face_dir;
    Real lambda_use = 1.e300;
    if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
      for (int j = 0; j < ndim; j++) {
        if (nray[j] > 0.0) {
          // coming in from the left/bottom
          lambda[j] = (xmin[j] - xl[j]) / nray[j];
        } else if (nray[j] < 0.0) {
          // coming in from the right/top
          lambda[j] = (xmax[j] - xl[j]) / nray[j];
        } else {
          // orthogonal so never crosses
          lambda[j] = std::numeric_limits<Real>::max();
        }
      }
      // figure out which lambda puts the ray on the multi-d domain boundary
      for (int j = 0; j < ndim; j++) {
        bool works = true;
        for (int k = 0; k < ndim; k++) {
          trial[k] = xl[k] + lambda[j] * nray[k];
          if (trial[k] < xmin[k] - 1.e-12 || trial[k] > xmax[k] + 1.e-12) {
            works = false;
            break;
          }
        }
        if (works) {
          face_dir = j;
          lambda_use = lambda[j];
        }
      }
    } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      auto r_l = std::sqrt(xl[0] * xl[0] + xl[1] * xl[1]);
      auto a = nray[0] * nray[0] + nray[1] * nray[1];
      auto b = 2 * (xl[0] * nray[0] + xl[1] * nray[1]);
      auto c = xl[0] * xl[0] + xl[1] * xl[1] - xmax[0] * xmax[0];
      auto det = b * b - 4.0 * a * c;
      if (det > 0.0) {
        det = std::sqrt(det);
        auto lam1 = (-b - det) / (2.0 * a);
        auto lam2 = (-b + det) / (2.0 * a);
        // which one is entry?
        for (int j = 0; j < 2; j++) {
          trial[j] = xl[j] + lam1 * nray[j];
        }
        auto vr = trial[0] * nray[0] + trial[1] * nray[1];
        if (vr < 0) {
          // at this lambda, the ray is entering since \hat{r}\cdot\hat{n} < 0
          lambda[0] = lam1;
        } else {
          lambda[0] = lam2;
        }
        if (nray[2] > 0.0) {
          lambda[1] = (xmin[1] - xl[2]) / nray[2];
        } else if (nray[2] < 0.0) {
          lambda[1] = (xmax[1] - xl[2]) / nray[2];
        } else {
          lambda[1] = std::numeric_limits<Real>::max();
        }

        for (int j = 0; j < 2; j++) {
          for (int k = 0; k < 3; k++) {
            trial[k] = xl[k] + lambda[j] * nray[k];
          }
          auto rt = std::sqrt(trial[0] * trial[0] + trial[1] * trial[1]);
          if (rt < xmax[0] + 1.e-12 &&
              (trial[2] > xmin[1] - 1e-12 && trial[2] < xmax[1] + 1.e-12)) {
            face_dir = j;
            lambda_use = lambda[j];
          }
        }
      } else {
        lambda_use = std::numeric_limits<Real>::max();
      }
    } else {
      PARTHENON_THROW("Unsupported coordinate system in laser.");
    }
    if (lambda_use > 0.5 * std::numeric_limits<Real>::max()) {
      PARTHENON_WARN("Laser ray does not intersect domain, skipping.");
      continue;
    }
    // set coordinates = ndim and up
    for (int j = ndim; j < 3; j++)
      trial[j] = xl[j] + lambda_use * nray[j];
    int face_id = 0;
    // reset position so it falls *exactly* on boundary
    if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
      trial[face_dir] = (nray[face_dir] > 0.0 ? xmin[face_dir] : xmax[face_dir]);
      face_id = 2 * face_dir + (nray[face_dir] < 0);
    } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      if (face_dir == 1 && nray[2] > 0) {
        trial[2] = xmin[1];
        face_id = 2;
      } else if (face_dir == 1) {
        trial[2] = xmax[1];
        face_id = 3;
      } else {
        auto r = std::sqrt(trial[0] * trial[0] + trial[1] * trial[1]);
        trial[0] *= xmax[0] / r;
        trial[1] *= xmax[0] / r;
        face_id = 1;
      }
    }
    laser_info.face_pts[face_id][sample::x].push_back(trial[0]);
    laser_info.face_pts[face_id][sample::y].push_back(trial[1]);
    laser_info.face_pts[face_id][sample::z].push_back(trial[2]);
    laser_info.face_pts[face_id][sample::nx].push_back(nray[0]);
    laser_info.face_pts[face_id][sample::ny].push_back(nray[1]);
    laser_info.face_pts[face_id][sample::nz].push_back(nray[2]);
    laser_info.face_pts[face_id][sample::wgt].push_back(w);
    laser_info.id[face_id].push_back(laser_id);
  }
}

// History output: the most passes of the ray-trace loop that any laser sweep needed since
// the last history output. A healthy sweep needs tens to a few hundred passes; a ray that
// cannot make progress shows up as a count approaching the limit of the iterative
// sublist in LaserUpdateTasks. The count is reset on read, so a single bad sweep between
// outputs is not missed.
Real LaserMaxSweepPasses(MeshData<Real> *md) {
  auto laser = md->GetMeshPointer()->packages.Get("laser");
  int *max_passes = laser->MutableParam<int>("max_sweep_passes");
  const Real passes = *max_passes;
  *max_passes = 0;
  return passes;
}

std::shared_ptr<StateDescriptor> Initialize(ParameterInput *pin) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace nv = node_variables;
  namespace pl = particles::laser;
  auto laser = std::make_shared<StateDescriptor>("laser");
  Params &params = laser->AllParams();

  int ndim = 1 + (pin->GetInteger("parthenon/mesh", "nx2") > 1) +
             (pin->GetInteger("parthenon/mesh", "nx3") > 1);

  std::string base_name("laser");
  int numlaser = 0;
  LaserFacePts_t pts;
  LaserInfo laser_info;
  for (;;) {
    std::string name = base_name + std::to_string(numlaser);
    if (!pin->DoesBlockExist(name)) {
      break;
    }

    AddLaser(pin, name, laser_info, numlaser, ndim);

    numlaser++;
  }

  params.Add("coulomb_log", 7.0);
  params.Add("node_interp_order", pin->GetOrAddInteger("laser", "node_interp_order", 2));
  params.Add("enable_laser_deposition",
             static_cast<Real>(pin->GetOrAddBoolean("laser", "enable_deposition", true)));
  params.Add("laser_dt_safety", pin->GetOrAddReal("laser", "dt_safety", 0.95));
  params.Add("laser_dt_edot_floor", pin->GetOrAddReal("laser", "dt_edot_floor", 0.2));
  params.Add("laser_dt_tau_cutoff", pin->GetOrAddReal("laser", "dt_tau_cutoff", 0.2));
  params.Add("refraction_temperature_cutoff",
             pin->GetOrAddReal("laser", "refraction_temperature_cutoff", 3000.0));
  const Real refraction_density_fraction =
      pin->GetOrAddReal("laser", "refraction_density_fraction", 0.1);
  PARTHENON_REQUIRE_THROWS(refraction_density_fraction >= 0.0 &&
                               refraction_density_fraction < 1.0,
                           "laser/refraction_density_fraction must be in [0, 1).");
  params.Add("refraction_density_fraction", refraction_density_fraction);
  const Real min_energy_fraction = pin->GetOrAddReal("laser", "min_energy_fraction", 0.0);
  PARTHENON_REQUIRE_THROWS(min_energy_fraction >= 0.0 && min_energy_fraction < 1.0,
                           "laser/min_energy_fraction must be in [0, 1).");
  params.Add("min_energy_fraction", min_energy_fraction);
  const Real min_energy = pin->GetOrAddReal("laser", "min_energy", 0.0);
  PARTHENON_REQUIRE_THROWS(min_energy >= 0.0, "laser/min_energy must not be negative.");
  params.Add("min_energy", min_energy);

  params.Add("laser_info", laser_info);

  auto lambda_d =
      parthenon::ParArray1D<Real>("laser wavelength", laser_info.wavelength.size());
  auto lambda_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), lambda_d);
  for (int i = 0; i < laser_info.wavelength.size(); i++) {
    lambda_h(i) = laser_info.wavelength[i];
  }
  Kokkos::deep_copy(lambda_d, lambda_h);
  params.Add("laser_wavelength", lambda_d);

  params.Add("num_active", AllReduce<int>(), true);
  params.Add("laser_dt", 1.e300, true);
  // Passes of the ray-trace loop taken so far in the current sweep, and the most in any
  // sweep since the history output last read it. See LaserMaxSweepPasses.
  params.Add("sweep_passes", 0, true);
  params.Add("max_sweep_passes", 0, true);

  parthenon::HstVar_list hst_vars = {};
  hst_vars.emplace_back(parthenon::HistoryOutputVar(parthenon::UserHistoryOperation::max,
                                                    LaserMaxSweepPasses,
                                                    "laser_max_sweep_passes"));
  params.Add(parthenon::hist_param_key, hst_vars);

  Metadata m({Metadata::Cell, Metadata::OneCopy});
  laser->AddField<ccbulk::laser_deposition>(m);
  laser->AddField<ccbulk::laser_energy_density>(m);
  laser->AddField<ccbulk::laser_tau_max>(m);
  laser->AddField<ccbulk::laser_electron_heat_capacity>(m);
  laser->AddField<ccbulk::ionization_zbar>(m);
  m = Metadata(
      {Metadata::Node, Metadata::Derived, Metadata::OneCopy, Metadata::FillGhost});
  m.RegisterRefinementOps<parthenon::refinement_ops::ProlongateSharedMinMod,
                          parthenon::refinement_ops::RestrictAverage,
                          parthenon::refinement_ops::ProlongateInternalAverage>();
  laser->AddField<nv::electron_number_density>(m);

  Metadata mswarm({Metadata::Provides, Metadata::None});
  laser->AddSwarm(pl::particles::name(), mswarm);
  Metadata m_real({Metadata::Real});
  laser->AddSwarmValue<pl::t, pl::particles>(m_real);
  laser->AddSwarmValue<pl::energy, pl::particles>(m_real);
  laser->AddSwarmValue<pl::initial_energy, pl::particles>(m_real);
  laser->AddSwarmValue<particles::ray_tracer::vx, pl::particles>(m_real);
  laser->AddSwarmValue<particles::ray_tracer::vy, pl::particles>(m_real);
  laser->AddSwarmValue<particles::ray_tracer::vz, pl::particles>(m_real);
  laser->AddSwarmValue<pl::wavelength, pl::particles>(m_real);
  laser->AddSwarmValue<pl::deposit_next_cell, pl::particles>(m_real);
  laser->AddSwarmValue<pl::refraction_enabled, pl::particles>(m_real);

  laser->EstimateTimestepMesh = EstimateTimestepMesh;

  laser->RegisterMeshDataSubset("dudt", RiotUtils::MakePackageDudtRequirements(
                                            {ccbulk::total_material_energy::name(),
                                             ccbulk::electron_internal_energy::name()}));
  parthenon::MeshDataDescriptor nodal_electron_density;
  nodal_electron_density.RegisterVariables<nv::electron_number_density>();
  laser->RegisterMeshDataSubset("nodal_electron_density", nodal_electron_density);

  return laser;
}

Real EstimateTimestepMesh(MeshData<Real> *md) {
  auto *pm = md->GetMeshPointer();
  return *pm->packages.Get("laser")->MutableParam<Real>("laser_dt");
}

bool CheckDt(Mesh *pm, Real *dt) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  auto md = pm->mesh_data.Get("base").get();
  auto v = riot::MakePack<ccbulk::electron_internal_energy, ccbulk::laser_deposition,
                          ccbulk::laser_tau_max, ccbulk::velocity, ccbulk::bulk_modulus,
                          ccbulk::rho, ccbulk::electron_number_density>(md);

  IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  IndexRange kb = md->GetBoundsK(IndexDomain::interior);

  auto fixed_fluid = pm->packages.Get("riot")->Param<bool>("fixed_fluid");
  const int ndim = pm->ndim;
  const Real dt0 = *dt;

  Real min_dt;
  parthenon::par_reduce(
      parthenon::loop_pattern_flatrange_tag, PARTHENON_AUTO_LABEL, DevExecSpace(), 0,
      v.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &dtmin) {
        Real u_e = v(b, ccbulk::electron_internal_energy(), k, j, i);
        // time step necessary to avoid cfl violations in the subsequent hydro step
        Real cmax = 0.0;
        Real dt_acoustic = std::numeric_limits<Real>::max();
        auto &coord = v.GetCoordinates(b);
        const Real c0sq =
            v(b, ccbulk::bulk_modulus(), k, j, i) / v(b, ccbulk::rho(), k, j, i);
        const Real c0 = std::sqrt(std::max(c0sq, 0.0));
        for (int d = 0; d < ndim; d++) {
          const Real velocity = std::abs(v(b, ccbulk::velocity(d), k, j, i));
          cmax = std::max(cmax, coord.Dx(d + 1) / dt0 - velocity);
          dt_acoustic = std::min(dt_acoustic, coord.Dx(d + 1) / (velocity + c0));
        }
        Real dt_cfl =
            fixed_fluid ? 1.e300
                        : (cmax * cmax / c0sq - 1.0) * u_e /
                              (v(b, ccbulk::laser_deposition(), k, j, i) + 1.e-12 * u_e);
        if (!(dt_cfl > 0.0)) dt_cfl = dt_acoustic;
        dtmin = std::min(dtmin, dt_cfl);
      },
      Kokkos::Min<Real>(min_dt));

  auto *laser_dt = pm->packages.Get("laser")->MutableParam<Real>("laser_dt");
  MPI_Allreduce(&min_dt, laser_dt, 1, MPI_PARTHENON_REAL, MPI_MIN, MPI_COMM_WORLD);

  auto laser_dt_safety = pm->packages.Get("laser")->Param<Real>("laser_dt_safety");
  if (*laser_dt < (*dt)) {
    *dt = laser_dt_safety * *laser_dt;
    return true;
  }
  return false;
}

void RescaleSources(Mesh *pm, const Real t0, const Real dt_trial, const Real dt_used) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  const auto &laser_info = pm->packages.Get("laser")->Param<LaserInfo>("laser_info");
  const Real scale = SourceRescaleFactor(laser_info.energy, t0, dt_trial, dt_used);
  if (scale == 1.0) return;

  auto md = pm->mesh_data.Get("base").get();
  auto md_dudt =
      pm->mesh_data.Get(pm->packages.Get("laser")->GetMeshDataSubsetFullname("dudt"))
          .get();
  auto variables =
      riot::MakePack<ccbulk::laser_deposition, ccbulk::laser_energy_density>(md);
  auto dudt =
      riot::MakePack<ccbulk::total_material_energy, ccbulk::electron_internal_energy>(
          md_dudt);

  const IndexRange ib = md->GetBoundsI(IndexDomain::interior);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::interior);
  const IndexRange kb = md->GetBoundsK(IndexDomain::interior);
  parthenon::par_for(
      parthenon::loop_pattern_flatrange_tag, PARTHENON_AUTO_LABEL, DevExecSpace(), 0,
      variables.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        variables(b, ccbulk::laser_deposition(), k, j, i) *= scale;
        variables(b, ccbulk::laser_energy_density(), k, j, i) *= scale;
        dudt(b, ccbulk::total_material_energy(), k, j, i) *= scale;
        dudt(b, ccbulk::electron_internal_energy(), k, j, i) *= scale;
      });
}

TaskCollection LaserUpdateTasks(Mesh *pm, const Real t0, const Real dt) {
  namespace PL = particles::laser;
  using namespace ::parthenon::Update;
  using TQ = TaskQualifier;
  TaskCollection tc;
  TaskID none;

  auto fixed_fluid = pm->packages.Get("riot")->Param<bool>("fixed_fluid");
  auto laser = pm->packages.Get("laser").get();
  auto num_active = laser->MutableParam<AllReduce<int>>("num_active");
  num_active->val = 0;

  // this must be 1 for now until pack_size != -1 is supported for swarms in parthenon
  constexpr int num_partitions = 1;
  auto &reg = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = reg[i];
    auto md_sp = pm->mesh_data.Get();
    auto md = md_sp.get();
    auto md_dudt = pm->mesh_data.Get(laser->GetMeshDataSubsetFullname("dudt")).get();
    auto md_ne_sp =
        pm->mesh_data.Get(laser->GetMeshDataSubsetFullname("nodal_electron_density"));

    auto set_ne = tl.AddTask(none, SetElectrons, md);
    auto exchange_ne =
        parthenon::AddBoundaryExchangeTasks(set_ne, tl, md_ne_sp, pm->multilevel);
    auto electron_heat_capacity = tl.AddTask(none, SetElectronHeatCapacity, md);
    auto init_particles = tl.AddTask(exchange_ne | electron_heat_capacity,
                                     InitializeLaserSweep, md, md_dudt, t0, dt);

    // keep pushing particles until there are none left
    auto [itl, push] = tl.AddSublist(init_particles, {1, 100000});
    auto reset_comms = itl.AddTask(none, parthenon::ResetSwarmsCommunicationMesh, md_sp);
    auto send = itl.AddTask(reset_comms, parthenon::SendSwarmsMesh, md_sp);
    auto recv = itl.AddTask(send | reset_comms, parthenon::ReceiveSwarmsMesh, md_sp);
    auto defrag = itl.AddTask(recv, parthenon::DefragSwarmsMesh, md_sp, 0.25);
    auto transport = itl.AddTask(TQ::completion | TQ::global_sync, defrag, Update, md,
                                 md_dudt, t0, dt);
  }
  return tc;
}

TaskCollection LaserDepositionTasks(Mesh *pm, const Real dt) {
  using namespace ::parthenon::Update;
  TaskID none;
  const int num_partitions = pm->DefaultNumPartitions();
  TaskCollection tc;
  auto &reg = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; i++) {
    auto &tl = reg[i];
    auto &md_sp = pm->mesh_data.GetOrAdd("base", i);
    auto md = md_sp.get();
    auto update_mat_energies = tl.AddTask(none, UpdateMatEnergy, md, dt);
    auto int_derived =
        tl.AddTask(update_mat_energies, PreCommFillDerived<MeshData<Real>>, md);
    // probably don't need to send/recv _everything_
    auto comms =
        parthenon::AddBoundaryExchangeTasks(int_derived, tl, md_sp, pm->multilevel);
    auto derive = tl.AddTask(comms, FillDerived<MeshData<Real>>, md);
  }
  return tc;
}

TaskStatus SetElectrons(MeshData<Real> *md) {
  auto node_interp_order =
      md->GetMeshPointer()->packages.Get("laser")->Param<int>("node_interp_order");
  if (node_interp_order == 2) {
    return SetElectronsImpl<2>(md);
  } else if (node_interp_order == 4) {
    return SetElectronsImpl<4>(md);
  } else {
    PARTHENON_FAIL("Specified laser/node_interp_order not supported.");
  }
}

TaskStatus SetElectronHeatCapacity(MeshData<Real> *md) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  namespace ccmat = cell_variables::cell_averaged::mat;
  namespace cm = cell_variables::material_averaged;

  auto pm = md->GetMeshPointer();
  auto &materials = pm->packages.Get("materials");
  const auto &electron_eos = materials->Param<RiotEOS::EOS_Array_t>("d.d.electron_EOS");
  const auto &eos_from_matid =
      materials->Param<parthenon::ParArray1D<int>>("d.EOS_from_matid");
  const auto &nphase = materials->Param<parthenon::ParArray1D<int>>("d.nphase");

  auto v =
      riot::MakePack<cm::lT_cache, cm::lr_cache, cm::ionization_zbar, cm::rho, ccmat::rho,
                     ccmat::volume_fraction, ccbulk::electron_temperature,
                     ccbulk::laser_electron_heat_capacity>(md);
  using lt = RiotUtils::LoopType<>;
  auto idx_space = lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md,
                                     parthenon::TopologicalElement::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        const int nmat = v.GetSize(b, ccmat::rho());
        std::array<int, RiotLimits::MAX_MATERIALS> eos_map;
        RiotEOS::FillEosMap<ccmat::rho>(v, b, nmat, eos_from_matid, nphase, eos_map);
        RiotLoop::inner(idx_range, [&](const int k, const int j, const int i) {
          const Real electron_temperature = v(b, ccbulk::electron_temperature(), k, j, i);
          Real heat_capacity = 0.0;
          RiotEOS::LambdaIndexerMulti<decltype(v)> lambda(v, b, k, j, i);
          for (int m = 0; m < nmat; ++m) {
            const Real material_density = v(b, cm::rho(m), k, j, i);
            const Real volume_fraction = v(b, ccmat::volume_fraction(m), k, j, i);
            const Real specific_heat =
                electron_eos(eos_map[m])
                    .SpecificHeatFromDensityTemperature(material_density,
                                                        electron_temperature, lambda[m]);
            heat_capacity += volume_fraction * material_density * specific_heat;
          }
          v(b, ccbulk::laser_electron_heat_capacity(), k, j, i) = heat_capacity;
        });
      });

  return TaskStatus::complete;
}

TaskStatus UpdateMatEnergy(MeshData<Real> *md, const Real dt) {
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using TE = parthenon::TopologicalElement;
  auto pm = md->GetMeshPointer();
  auto v = riot::MakePack<ccbulk::total_material_energy, ccbulk::electron_internal_energy,
                          ccbulk::laser_deposition>(md);
  if (v.GetNBlocks() == 0) return TaskStatus::complete;

  using lt = RiotUtils::LoopType<>;
  auto idx_space =
      lt::GetIndexSpace(IndexDomain::interior, 0, v.GetNBlocks(), md, TE::CC);
  RiotLoop::outer(
      idx_space, KOKKOS_LAMBDA(const lt::idx_range_t &idx_range, const int b) {
        auto ue =
            RiotLoop::make_var_view(idx_range, v, ccbulk::electron_internal_energy());
        auto Etot =
            RiotLoop::make_var_view(idx_range, v, ccbulk::total_material_energy());
        auto laser_de = RiotLoop::make_var_view(idx_range, v, ccbulk::laser_deposition());
        RiotLoop::inner(idx_range, [&](auto kji) {
          ue(kji) += dt * laser_de(kji);
          Etot(kji) += dt * laser_de(kji);
        });
      });

  return TaskStatus::complete;
}

TaskStatus InitializeLaserSweep(MeshData<Real> *md, MeshData<Real> *md_dudt,
                                const Real t0, const Real dt) {
  namespace PL = particles::laser;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using ne_t = ccbulk::electron_number_density;
  using nen_t = node_variables::electron_number_density;

  auto &laser = md->GetMeshPointer()->packages.Get("laser");
  *laser->MutableParam<int>("sweep_passes") = 0;
  const auto &li = laser->Param<LaserInfo>("laser_info");
  auto &lenergy = li.energy;
  parthenon::ParArray1D<Real> laser_energy("laser energy", lenergy.size());
  auto leng_host = Kokkos::create_mirror_view(Kokkos::HostSpace(), laser_energy);
  bool adding_laser_energy = false;
  for (int i = 0; i < lenergy.size(); i++) {
    leng_host(i) = lenergy[i].GetEnergy(t0, t0 + dt);
    if (leng_host(i) > 0.0) adding_laser_energy = true;
  }
  if (adding_laser_energy) {
    Kokkos::deep_copy(laser_energy, leng_host);
  }

  auto laser_wavelength = laser->Param<parthenon::ParArray1D<Real>>("laser_wavelength");

  const int ndim = md->GetMeshPointer()->ndim;
  int dj = ndim > 1 ? 1 : 0;
  int dk = ndim > 2 ? 1 : 0;

  auto v = riot::MakePack<ne_t, nen_t, ccbulk::electron_temperature>(md);
  const Real refraction_temperature_cutoff =
      laser->Param<Real>("refraction_temperature_cutoff");
  const Real refraction_density_fraction =
      laser->Param<Real>("refraction_density_fraction");

  for (int b = 0; b < md->NumBlocks(); b++) {
    auto &mbd = md->GetBlockData(b);
    auto &mbd_dudt = md_dudt->GetBlockData(b);
    auto *pmb = mbd->GetBlockPointer();

    const IndexRange &ib = pmb->cellbounds.GetBoundsI(IndexDomain::interior);
    const IndexRange &jb = pmb->cellbounds.GetBoundsJ(IndexDomain::interior);
    const IndexRange &kb = pmb->cellbounds.GetBoundsK(IndexDomain::interior);
    auto ldep_tot = mbd_dudt->Get(ccbulk::total_material_energy::name()).data;
    auto ldep_ue = mbd_dudt->Get(ccbulk::electron_internal_energy::name()).data;

    auto edens = mbd->Get(ccbulk::laser_energy_density::name()).data;
    auto ldep_src = mbd->Get(ccbulk::laser_deposition::name()).data;
    auto tau_max = mbd->Get(ccbulk::laser_tau_max::name()).data;
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, PARTHENON_AUTO_LABEL, DevExecSpace(), kb.s, kb.e, jb.s,
        jb.e, ib.s, ib.e, KOKKOS_LAMBDA(const int k, const int j, const int i) {
          ldep_tot(k, j, i) = 0.0;
          ldep_ue(k, j, i) = 0.0;
          edens(k, j, i) = 0.0;
          ldep_src(k, j, i) = 0.0;
          tau_max(k, j, i) = 0.0;
        });

    if (!adding_laser_energy) continue;

    // skip if not a boundary block
    bool is_boundary = false;
    std::array<bool, 6> bound_flag;
    for (int i = 0; i < 6; i++) {
      if (pmb->boundary_flag[i] != parthenon::BoundaryFlag::block) {
        is_boundary = true;
        bound_flag[i] = true;
      } else {
        bound_flag[i] = false;
      }
    }
    if (!is_boundary) continue;

    auto &coords = pmb->coords;
    const std::array<Real, 3> block_xmin(
        {coords.Xf<X1DIR>(ib.s), coords.Xf<X2DIR>(jb.s), coords.Xf<X3DIR>(kb.s)});
    // assume Dxf is constant
    const std::array<Real, 3> dx(
        {coords.Dxf<X1DIR>(0), coords.Dxf<X2DIR>(0), coords.Dxf<X3DIR>(0)});
    const std::array<int, 3> Ni({ib.e - ib.s + 1, jb.e - jb.s + 1, kb.e - kb.s + 1});
    std::array<Real, 3> block_xmax;
    for (int i = 0; i < 3; i++)
      block_xmax[i] = block_xmin[i] + Ni[i] * dx[i];

    // figure out which points are on this block boundary
    std::array<std::vector<int>, 6> ind;
    int total_number = 0;
    for (int i = 0; i < 2 * ndim; i++) {
      if (!bound_flag[i]) continue;
      for (int j = 0; j < li.face_pts[i][sample::x].size(); j++) {
        bool on_block = false;
        if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
          bool inside_x = (li.face_pts[i][sample::x][j] >= block_xmin[0] &&
                           li.face_pts[i][sample::x][j] <= block_xmax[0]);
          bool inside_y = ndim < 2 || (li.face_pts[i][sample::y][j] >= block_xmin[1] &&
                                       li.face_pts[i][sample::y][j] <= block_xmax[1]);
          bool inside_z = ndim < 3 || (li.face_pts[i][sample::z][j] >= block_xmin[2] &&
                                       li.face_pts[i][sample::z][j] <= block_xmax[2]);
          if (i < 2) {
            // x-boundary, check y and z
            on_block = inside_y && inside_z;
          } else if (i < 4) {
            // y-boundary, check x and z
            on_block = inside_x && inside_z;
          } else {
            on_block = inside_x && inside_y;
          }
        } else if (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
          auto x = li.face_pts[i][sample::x][j];
          auto y = li.face_pts[i][sample::y][j];
          auto z = li.face_pts[i][sample::z][j];
          auto r = std::sqrt(x * x + y * y);
          bool inside_r = (r >= block_xmin[0] && r <= block_xmax[0]);
          bool inside_z = (li.face_pts[i][sample::z][j] >= block_xmin[1] &&
                           li.face_pts[i][sample::z][j] <= block_xmax[1]);
          if (i < 2) {
            on_block = inside_z;
          } else if (i < 4) {
            on_block = inside_r;
          } else {
            PARTHENON_FAIL("Cylindrical does not support 3D");
          }
        }
        if (on_block) {
          ind[i].push_back(j);
        }
      }
      total_number += ind[i].size();
    }

    // now make a device side array that lists the included laser points
    parthenon::ParArray2D<Real> laser_pts("laser points", total_number,
                                          static_cast<int>(sample::nvalues));
    auto lhost = Kokkos::create_mirror_view(Kokkos::HostSpace(), laser_pts);
    parthenon::ParArray1D<int> laser_id("laser_id", total_number);
    auto lid_host = Kokkos::create_mirror_view(Kokkos::HostSpace(), laser_id);
    int idx = 0;
    for (int i = 0; i < 2 * ndim; i++) {
      if (!bound_flag[i]) continue;
      for (int j = 0; j < ind[i].size(); j++) {
        int k = ind[i][j];
        for (int n = 0; n < sample::nvalues; n++) {
          lhost(idx, n) = li.face_pts[i][n][k];
        }
        lid_host(idx) = li.id[i][k];
        idx++;
      }
    }
    Kokkos::deep_copy(laser_pts, lhost);
    Kokkos::deep_copy(laser_id, lid_host);

    // make space for the particles
    auto *swarm = md->GetSwarmData(b)->Get(PL::particles::name()).get();
    parthenon::ParArray1D<parthenon::NewParticlesContext> new_context("New context", 1);
    auto new_context_h = new_context.GetHostMirror();
    new_context_h(0) = swarm->AddEmptyParticles(total_number);
    new_context.DeepCopy(new_context_h);
    Kokkos::fence();

    auto &t = swarm->Get<Real>(PL::t::name()).Get();
    auto &x = swarm->Get<Real>(swarm_position::x::name()).Get();
    auto &y = swarm->Get<Real>(swarm_position::y::name()).Get();
    auto &z = swarm->Get<Real>(swarm_position::z::name()).Get();
    auto &vx = swarm->Get<Real>(particles::ray_tracer::vx::name()).Get();
    auto &vy = swarm->Get<Real>(particles::ray_tracer::vy::name()).Get();
    auto &vz = swarm->Get<Real>(particles::ray_tracer::vz::name()).Get();
    auto &energy = swarm->Get<Real>(PL::energy::name()).Get();
    auto &initial_energy = swarm->Get<Real>(PL::initial_energy::name()).Get();
    auto &lambda = swarm->Get<Real>(PL::wavelength::name()).Get();
    auto &deposit_next_cell = swarm->Get<Real>(PL::deposit_next_cell::name()).Get();
    auto &refraction_enabled = swarm->Get<Real>(PL::refraction_enabled::name()).Get();
    // set the particle properties
    parthenon::par_for(
        DEFAULT_LOOP_PATTERN, PARTHENON_AUTO_LABEL, DevExecSpace(), 0, total_number - 1,
        KOKKOS_LAMBDA(const int n) {
          const int pidx = new_context(0).GetNewParticleIndex(n);
          t(pidx) = t0;
          x(pidx) = laser_pts(n, sample::x);
          y(pidx) = laser_pts(n, sample::y);
          z(pidx) = laser_pts(n, sample::z);
          vx(pidx) = laser_pts(n, sample::nx);
          vy(pidx) = laser_pts(n, sample::ny);
          vz(pidx) = laser_pts(n, sample::nz);
          lambda(pidx) = laser_wavelength(laser_id(n));

          CellInfo ci(v, b, x(pidx), y(pidx), z(pidx), dj, dk);

          // Initialize with the local plasma speed. In a suppressed cell this speed is
          // subsequently held fixed while the trajectory remains ballistic.
          const Real ne = ci.ne(x(pidx), y(pidx), z(pidx));

          // compute the critical density
          Real ncrit = ne_crit(lambda(pidx));

          // don't allow NaNs when ne > ne_crit.  this particle will just immediately get
          // absorbed when transported
          const Real electron_temperature =
              v(b, ccbulk::electron_temperature(), ci.k, ci.j, ci.i);
          const bool refract = ci.ne() >= refraction_density_fraction * ncrit &&
                               electron_temperature >= refraction_temperature_cutoff;
          refraction_enabled(pidx) = refract;
          const Real speed = ne < ncrit ? pc::c * std::sqrt(1.0 - ne / ncrit) : 1.0;
          vx(pidx) *= speed;
          vy(pidx) *= speed;
          vz(pidx) *= speed;

          energy(pidx) = laser_pts(n, sample::wgt) * laser_energy(laser_id(n));
          initial_energy(pidx) = energy(pidx);
          deposit_next_cell(pidx) = 0;

          if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
            const Real xcart = x(pidx);
            const Real ycart = y(pidx);
            const Real zcart = z(pidx);
            Real phi = std::atan2(ycart, xcart);
            phi += (phi < 0.0) * 2.0 * M_PI;
            x(pidx) = std::sqrt(xcart * xcart + ycart * ycart);
            y(pidx) = zcart;
            z(pidx) = phi;
          }
        });

  } // loop over blocks in MeshData
  return TaskStatus::complete;
}

template <typename VariablePack, typename DudtPack>
struct LaserPacks {
  KOKKOS_INLINE_FUNCTION
  const auto &GetCoordinates(const int b) const { return variables.GetCoordinates(b); }

  VariablePack variables;
  DudtPack dudt;
};

template <typename Pack>
class LaserIntegrator : public RayTrace::IntegratorBase<Pack> {
 public:
  using Base = RayTrace::IntegratorBase<Pack>;
  using Base::context;
  using Base::on_mesh;
  using Base::pidx;
  using Base::snap_to_face;
  using Base::sync_cart_to_coord;
  using Base::v;
  using Base::x;

  template <typename SwarmPack>
  KOKKOS_FUNCTION
  LaserIntegrator(Pack &packs, SwarmPack &swarm, const int block, const int particle,
                  const int ndim, const parthenon::SwarmDeviceContext &context,
                  const Real dt, const Real tstop, const Real enable_deposition,
                  const Real collision_coeff, const Real refraction_temperature_cutoff,
                  const Real refraction_density_fraction, const Real min_energy_fraction,
                  const Real min_energy)
      : Base(packs, swarm, block, particle, ndim, context), packs(packs), block(block),
        ndim(ndim), dt(dt), tstop(tstop), enable_deposition(enable_deposition),
        collision_coeff(collision_coeff),
        refraction_temperature_cutoff(refraction_temperature_cutoff),
        refraction_density_fraction(refraction_density_fraction),
        min_energy_fraction(min_energy_fraction), min_energy(min_energy),
        initial_energy(swarm(block, particles::laser::initial_energy(), particle)),
        time(swarm(block, particles::laser::t(), particle)),
        energy(swarm(block, particles::laser::energy(), particle)),
        wavelength(swarm(block, particles::laser::wavelength(), particle)),
        deposit_next_cell(swarm(block, particles::laser::deposit_next_cell(), particle) !=
                          0),
        refraction_enabled(
            swarm(block, particles::laser::refraction_enabled(), particle) != 0) {}

  KOKKOS_FORCEINLINE_FUNCTION
  bool stop() const { return done || Base::stop(); }

  KOKKOS_FORCEINLINE_FUNCTION
  bool is_active() const {
    return Base::is_active() && !done && energy > 0.0 && time < tstop;
  }

  KOKKOS_FUNCTION
  void advance() {
    namespace ccbulk = cell_variables::cell_averaged::bulk;
    const int dj = ndim > 1;
    const int dk = ndim > 2;
    CellInfo ci(packs.variables, block, x[0], x[1], x[2], dj, dk);
    const Real ncrit = ne_crit(wavelength);

    if (ci.ne() >= ncrit) {
      deposit_energy(ci, enable_deposition * energy);
      energy = 0.0;
      deposit_next_cell = false;
      done = true;
      return;
    }

    const Real electron_temperature =
        packs.variables(block, ccbulk::electron_temperature(), ci.k, ci.j, ci.i);
    const bool enable_refraction = ci.ne() >= refraction_density_fraction * ncrit &&
                                   electron_temperature >= refraction_temperature_cutoff;
    if (enable_refraction != refraction_enabled) {
      if (!cross_refraction_interface(ci, enable_refraction, ncrit)) return;
    }
    LaserParticle particle;
    particle.t = time;
    particle.x = x;
    particle.v = v;
    particle.energy = energy;
    particle.lambda = wavelength;
    ParticlePusher pusher(particle, ci, enable_refraction);
    if (deposit_next_cell) {
      deposit_next_cell = pusher.move_to_next_cell();
      x = particle.x;
      v = particle.v;
      sync_cart_to_coord();
      if (deposit_next_cell) snap_to_face();
      if (!deposit_next_cell || !on_mesh()) {
        energy = 0.0;
        deposit_next_cell = false;
        done = true;
      }
      return;
    }

    auto [path_length, speed] = pusher.step_to_boundary(tstop);
    const bool reached_critical_surface = pusher.reached_critical_surface();

    time = particle.t;
    x = particle.x;
    v = particle.v;
    sync_cart_to_coord();
    if (!reached_critical_surface) snap_to_face();

    // T^(-3/2) without pow
    const Real temperature = std::max(electron_temperature, 1.0);
    Real kappa = ci.ne() * (ci.ne() / ncrit) *
                 packs.variables(block, ccbulk::ionization_zbar(), ci.k, ci.j, ci.i) *
                 collision_coeff / (temperature * std::sqrt(temperature)) /
                 std::sqrt(1.0 - ci.ne() / ncrit);
    const Real tau = kappa * path_length;
    Kokkos::atomic_max(&packs.variables(block, ccbulk::laser_tau_max(), ci.k, ci.j, ci.i),
                       tau);
    const Real electron_heat_capacity =
        packs.variables(block, ccbulk::laser_electron_heat_capacity(), ci.k, ci.j, ci.i);
    const Real delta_energy =
        enable_deposition * ImplicitAbsorbedEnergy(energy, tau, electron_temperature,
                                                   electron_heat_capacity, ci.volume());
    energy -= delta_energy;
    deposit_energy(ci, delta_energy);
    Kokkos::atomic_add(
        &packs.variables(block, ccbulk::laser_energy_density(), ci.k, ci.j, ci.i),
        (energy + 0.5 * delta_energy) / (speed * dt) * path_length / ci.volume());

    if (reached_critical_surface) {
      deposit_next_cell = pusher.move_to_higher_density_cell();
      if (deposit_next_cell) {
        x = particle.x;
        v = particle.v;
        sync_cart_to_coord();
        snap_to_face();
      }
      if (!deposit_next_cell || !on_mesh()) {
        deposit_energy(ci, enable_deposition * energy);
        energy = 0.0;
        deposit_next_cell = false;
        done = true;
      }
      return;
    }

    // a ray whose energy has fallen below the requested fraction of its initial energy,
    // or below the requested absolute energy, is dropped like one that has none left
    done = energy <= 0.0 || energy < min_energy_fraction * initial_energy ||
           energy < min_energy || time >= tstop || !on_mesh();
  }

  template <typename SwarmPack>
  KOKKOS_FORCEINLINE_FUNCTION void commit(SwarmPack &swarm, const int block) {
    swarm(block, particles::laser::t(), pidx) = time;
    swarm(block, particles::laser::energy(), pidx) = energy;
    swarm(block, particles::laser::wavelength(), pidx) = wavelength;
    swarm(block, particles::laser::deposit_next_cell(), pidx) = deposit_next_cell;
    swarm(block, particles::laser::refraction_enabled(), pidx) = refraction_enabled;
    if (done) {
      context.MarkParticleForRemoval(pidx);
    } else {
      Base::commit(swarm, block);
    }
  }

 private:
  template <typename CellInfo_t>
  KOKKOS_INLINE_FUNCTION bool cross_refraction_interface(const CellInfo_t &ci,
                                                         const bool new_mode,
                                                         const Real ncrit) {
    std::array<Real, 3> face = x;
    std::array<Real, 3> normal{0.0, 0.0, 0.0};
    Real nearest = std::numeric_limits<Real>::max();
    auto consider_face = [&](const Real distance, const std::array<Real, 3> &candidate,
                             const std::array<Real, 3> &candidate_normal) {
      Real inward_velocity = 0.0;
      for (int d = 0; d < 3; ++d)
        inward_velocity += v[d] * candidate_normal[d];
      if (!(inward_velocity > 0.0)) return;
      if (distance < nearest) {
        nearest = distance;
        face = candidate;
        normal = candidate_normal;
      }
    };

    if constexpr (parthenon::IsCoord<parthenon::UniformCartesian>()) {
      for (int d = 0; d < ndim; ++d) {
        auto candidate = x;
        candidate[d] = ci.xb[2 * d];
        std::array<Real, 3> candidate_normal{0.0, 0.0, 0.0};
        candidate_normal[d] = 1.0;
        consider_face(std::abs(x[d] - candidate[d]), candidate, candidate_normal);
        candidate[d] = ci.xb[2 * d + 1];
        candidate_normal[d] = -1.0;
        consider_face(std::abs(x[d] - candidate[d]), candidate, candidate_normal);
      }
    } else if constexpr (parthenon::IsCoord<parthenon::UniformCylindrical>()) {
      const Real radius = std::sqrt(x[0] * x[0] + x[1] * x[1]);
      if (radius > 0.0) {
        for (int side = 0; side < 2; ++side) {
          const Real face_radius = ci.xb[side];
          if (face_radius <= 0.0) continue;
          auto candidate = x;
          candidate[0] *= face_radius / radius;
          candidate[1] *= face_radius / radius;
          const Real sign = side == 0 ? 1.0 : -1.0;
          std::array<Real, 3> candidate_normal{sign * x[0] / radius, sign * x[1] / radius,
                                               0.0};
          consider_face(std::abs(radius - face_radius), candidate, candidate_normal);
        }
      }
      for (int side = 0; side < 2; ++side) {
        auto candidate = x;
        candidate[2] = ci.xb[2 + side];
        std::array<Real, 3> candidate_normal{0.0, 0.0, side == 0 ? 1.0 : -1.0};
        consider_face(std::abs(x[2] - candidate[2]), candidate, candidate_normal);
      }
    }

    const auto face_normal = normal;

    // Use the local density-gradient direction as the optical-interface normal. Snell's
    // law requires the normal to point from the incident medium into the destination
    // medium, so reverse the gradient-derived axis when the ray crosses down-gradient.
    // Retain the geometric face normal only where the nodal interpolation is locally
    // flat or invalid.
    const auto density_gradient = ci.grad_ne(face[0], face[1], face[2]);
    Real gradient2 = 0.0;
    Real gradient_velocity = 0.0;
    for (int d = 0; d < 3; ++d) {
      gradient2 += density_gradient[d] * density_gradient[d];
      gradient_velocity += density_gradient[d] * v[d];
    }
    if (gradient2 > 0.0 && std::isfinite(gradient2)) {
      const Real orientation = gradient_velocity >= 0.0 ? 1.0 : -1.0;
      const Real inverse_gradient = orientation / std::sqrt(gradient2);
      for (int d = 0; d < 3; ++d)
        normal[d] = density_gradient[d] * inverse_gradient;
    }

    const Real face_density = ci.ne(face[0], face[1], face[2]);
    const Real plasma_index = std::sqrt(std::max(0.0, 1.0 - face_density / ncrit));
    Real speed2 = 0.0;
    for (int d = 0; d < 3; ++d)
      speed2 += v[d] * v[d];
    const Real old_index = std::sqrt(speed2) / pc::c;
    const Real new_index = plasma_index;
    const auto incident_velocity = v;
    const Real speed = std::sqrt(speed2);
    x = face;
    auto face_component = [&](const std::array<Real, 3> &w) {
      Real sum = 0.0;
      for (int d = 0; d < 3; ++d)
        sum += w[d] * face_normal[d];
      return sum;
    };
    auto enter = [&]() {
      refraction_enabled = new_mode;
      sync_cart_to_coord();
      snap_to_face();
      return true;
    };

    // Refract about the optical normal first. It is only usable if the refracted ray
    // actually enters the destination cell: relative to an oblique density gradient it
    // can formally point back through the face.
    if (ApplySnellsLaw(v, normal, old_index, new_index) &&
        face_component(v) > 1.e-12 * speed) {
      return enter();
    }

    // The optical normal can be nearly tangent to the cell face, and then it reports a
    // reflection for a ray that crosses the face nearly head on. The face is where the
    // transport regime changes, so refract the incident ray about the face normal before
    // giving up on it.
    v = incident_velocity;
    if (ApplySnellsLaw(v, face_normal, old_index, new_index) &&
        face_component(v) > 1.e-12 * speed) {
      return enter();
    }

    // The ray does not enter the destination cell. Reflect the incident ray about the
    // optical normal, which is kept if it sends the ray back into its source cell.
    Real normal_velocity = 0.0;
    for (int d = 0; d < 3; ++d)
      normal_velocity += incident_velocity[d] * normal[d];
    for (int d = 0; d < 3; ++d)
      v[d] = incident_velocity[d] - 2.0 * normal_velocity * normal[d];

    if (face_component(v) >= 0.0) {
      // Otherwise mirror it about the face, which retraces the incident ray's normal
      // component so that the ray is placed unambiguously in its source cell with its
      // old transport state.
      const Real incident_face_velocity = face_component(incident_velocity);
      for (int d = 0; d < 3; ++d)
        v[d] = incident_velocity[d] - 2.0 * incident_face_velocity * face_normal[d];
    }

    // A reflected ray remains in the old transport regime and is nudged back into the
    // cell it came from. The next integration pass will reconstruct that source cell.
    sync_cart_to_coord();
    snap_to_face();
    return false;
  }

  template <typename CellInfo_t>
  KOKKOS_FORCEINLINE_FUNCTION void deposit_energy(const CellInfo_t &ci,
                                                  const Real delta_energy) {
    namespace ccbulk = cell_variables::cell_averaged::bulk;
    const Real deposition_rate = delta_energy / (ci.volume() * dt);
    Kokkos::atomic_add(
        &packs.dudt(block, ccbulk::total_material_energy(), ci.k, ci.j, ci.i),
        deposition_rate);
    Kokkos::atomic_add(
        &packs.dudt(block, ccbulk::electron_internal_energy(), ci.k, ci.j, ci.i),
        deposition_rate);
    Kokkos::atomic_add(
        &packs.variables(block, ccbulk::laser_deposition(), ci.k, ci.j, ci.i),
        deposition_rate);
  }

  Pack &packs;
  const int block, ndim;
  const Real dt, tstop, enable_deposition, collision_coeff, refraction_temperature_cutoff,
      refraction_density_fraction, min_energy_fraction, min_energy, initial_energy;
  Real time, energy, wavelength;
  bool deposit_next_cell, refraction_enabled;
  bool done = false;
};

TaskStatus Update(MeshData<Real> *md, MeshData<Real> *md_dudt, const Real t0,
                  const Real dt) {
  namespace PL = particles::laser;
  namespace ccbulk = cell_variables::cell_averaged::bulk;
  using ne_t = ccbulk::electron_number_density;
  using nen_t = node_variables::electron_number_density;
  auto pm = md->GetMeshPointer();
  auto v =
      riot::MakePack<ne_t, nen_t, ccbulk::electron_temperature, ccbulk::ionization_zbar,
                     ccbulk::laser_energy_density, ccbulk::total_material_energy,
                     ccbulk::laser_deposition, ccbulk::laser_tau_max,
                     ccbulk::laser_electron_heat_capacity>(md);

  auto dudt =
      riot::MakePack<ccbulk::total_material_energy, ccbulk::electron_internal_energy>(
          md_dudt);

  static auto desc_ps = parthenon::MakeSwarmPackDescriptor<
      swarm_position::x, swarm_position::y, swarm_position::z, PL::t,
      particles::ray_tracer::vx, particles::ray_tracer::vy, particles::ray_tracer::vz,
      PL::energy, PL::initial_energy, PL::wavelength, PL::deposit_next_cell,
      PL::refraction_enabled>(PL::particles::name());
  auto ps = desc_ps.GetPack(md);

  const auto enable_laser_deposition =
      pm->packages.Get("laser")->Param<Real>("enable_laser_deposition");
  const auto refraction_temperature_cutoff =
      pm->packages.Get("laser")->Param<Real>("refraction_temperature_cutoff");
  const auto refraction_density_fraction =
      pm->packages.Get("laser")->Param<Real>("refraction_density_fraction");
  const auto min_energy_fraction =
      pm->packages.Get("laser")->Param<Real>("min_energy_fraction");
  const auto min_energy = pm->packages.Get("laser")->Param<Real>("min_energy");

  auto clog = pm->packages.Get("laser")->Param<Real>("coulomb_log");
  Real ei_coll_coeff = (4.0 / 3.0) * std::sqrt(2.0 * M_PI / pc::me) *
                       std::pow(pc::qe, 4) * clog * std::pow(pc::kb, -1.5) / pc::c;

  // For now, we'll make the fast light approximation so lasers propagate across the whole
  // mesh every cycle setting tstop to a huge number ensures this
  Real tstop = 1.e300; // t0 + dt;

  LaserPacks packs{v, dudt};
  const auto status = RayTrace::Trace<LaserIntegrator>(
      ps, packs, pm, dt, tstop, enable_laser_deposition, ei_coll_coeff,
      refraction_temperature_cutoff, refraction_density_fraction, min_energy_fraction,
      min_energy);

  for (int b = 0; b < md->NumBlocks(); b++) {
    md->GetSwarmData(b)->Get(PL::particles::name())->RemoveMarkedParticles();
  }

  auto laser = pm->packages.Get("laser");
  const int passes = ++*laser->MutableParam<int>("sweep_passes");
  int *max_passes = laser->MutableParam<int>("max_sweep_passes");
  *max_passes = std::max(*max_passes, passes);

  return status;
}

} // namespace Laser
