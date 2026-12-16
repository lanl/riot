//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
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

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <spiner/databox.hpp>

#include <bvals/comms/bvals_in_one.hpp>
#include <interface/metadata.hpp>
#include <interface/update.hpp>
#include <parthenon/driver.hpp>
#include <parthenon/package.hpp>

#include "closure/closure.hpp"
#include "riot_utils.hpp"
#include "variables.hpp"

using namespace parthenon::package::prelude;
using parthenon::MakeVarLabel;
using parthenon::MetadataFlag;

namespace RiotUtils {

namespace {
parthenon::TaskID AddDerivedTasks(parthenon::TaskList &tl, parthenon::TaskID dependency,
                                  std::shared_ptr<MeshData<Real>> &md_derived,
                                  std::shared_ptr<MeshData<Real>> &md_comm) {
  using parthenon::Update::FillDerived;
  using parthenon::Update::PreCommFillDerived;
  auto *pmesh = md_derived->GetMeshPointer();
  auto int_derived =
      tl.AddTask(dependency, PreCommFillDerived<MeshData<Real>>, md_derived.get());
  auto set_bc = parthenon::AddBoundaryExchangeTasks<parthenon::BoundaryType::any>(
      int_derived, tl, md_comm, pmesh->multilevel);
  return tl.AddTask(set_bc, FillDerived<MeshData<Real>>, md_derived.get());
}
} // namespace

parthenon::TaskCollection FixedFluidTasks(Mesh *pm, const std::string &state, Real dt,
                                          FixedFluidTask update,
                                          std::initializer_list<FixedFluidTask> sources) {
  parthenon::TaskCollection tc;
  const int num_partitions = pm->DefaultNumPartitions();
  auto &region = tc.AddRegion(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    auto &tl = region[i];
    auto &md = GetOrAddPartition(pm, state, i);
    parthenon::TaskID ready(0);
    for (auto source : sources) {
      ready = tl.AddTask(ready, source, md.get(), dt);
    }
    auto updated = tl.AddTask(ready, update, md.get(), dt);
    // The fixed-fluid stage has already applied its closure.
    AddDerivedTasks(tl, updated, md, md);
  }
  return tc;
}

//----------------------------------------------------------------------------------------
//! \fn  void RiotUtils::ToUpper
//! \brief
void ToUpper(std::string &s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::toupper(c); });
}

//----------------------------------------------------------------------------------------
//! \fn  void RiotUtils::ToLower
//! \brief
void ToLower(std::string &s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
}

// For a flag collection, generate the list of vars associated with each other.
// Returns a std::pair<std::vector<std::string>, std::vector<std::string>>
// The vars in the second vector are associated with the vars in the first.
// This is used in a few key places in the code:
//
// 1. The associated machinery is used to tie primitive vars to
//    conserved for anonymous advection
//----------------------------------------------------------------------------------------
//! \fn  VarNamePairList RiotUtils::GetAssociatedVars
//! \brief
VarNamePairList GetAssociatedVars(MeshData<Real> *md,
                                  const Metadata::FlagCollection &flags) {
  // make the assumption that all vars exist on all blocks, even if they aren't alloc'd
  MeshBlockData<Real> *pbd = (md->GetBlockData(0)).get();
  return GetAssociatedVars(pbd, flags);
}

//----------------------------------------------------------------------------------------
//! \fn  VarNamePairList RiotUtils::GetAssociatedVars
//! \brief
VarNamePairList GetAssociatedVars(MeshBlockData<Real> *bd,
                                  const Metadata::FlagCollection &flags) {
  std::vector<std::string> flagged_vars, assoc_vars;
  auto vars = bd->GetVariablesByFlag(flags).vars();
  for (auto &var : vars) {
    auto &var_name = var->label();
    auto assoc_name = var->getAssociated();
    if (assoc_name != var_name && var->IsSparse()) {
      assoc_name = MakeVarLabel(assoc_name, var->GetSparseID());
    }
    auto &assoc_var = bd->Get(assoc_name);
    flagged_vars.push_back(var->label());
    assoc_vars.push_back(assoc_var.label());
  }
  return std::make_pair(flagged_vars, assoc_vars);
}

//----------------------------------------------------------------------------------------
//! \fn  VarNamePairList RiotUtils::GetPrimitiveAssociatedVars
//! \brief
VarNamePairList GetPrimitiveAssociatedVars(MeshData<Real> *md,
                                           const Metadata::FlagCollection &flags) {
  auto [flagged_vars, assoc_vars] = GetAssociatedVars(md, flags);
  std::vector<std::string> conserved_vars, prims_vars;
  for (int n = 0; n < flagged_vars.size(); n++) {
    if (flagged_vars[n] != assoc_vars[n]) {
      conserved_vars.push_back(flagged_vars[n]);
      prims_vars.push_back(assoc_vars[n]);
    }
  }
  return std::make_pair(conserved_vars, prims_vars);
}

//----------------------------------------------------------------------------------------
//! \fn  std::vector<std::string> RiotUtils::GetUnsplitVarNames
//! \brief
std::vector<std::string> GetUnsplitVarNames(Mesh *pmesh) {
  static const parthenon::MetadataFlag OperatorSplit =
      Metadata::GetOrAddFlag(riot::metadata::OperatorSplit);
  parthenon::Metadata::FlagCollection flags;
  flags.Exclude(OperatorSplit);
  auto varnames = pmesh->GetVariableNames(flags);
  if (std::find(varnames.begin(), varnames.end(), block_active_flag) == varnames.end()) {
    varnames.push_back(block_active_flag);
  }
  return varnames;
}

void AddMultigridSolverContainers(Mesh *pmesh, const int i, const std::string &label,
                                  const std::vector<std::string> &fields) {
  for (int level = pmesh->GetGMGMinLevel(); level <= pmesh->GetGMGMaxLevel(); ++level) {
    auto partitions = pmesh->GetMultigridBlockPartitions(level);
    if (i >= partitions.size()) continue;
    auto &md_base_mg = pmesh->mesh_data.Add("base", partitions[i]);
    pmesh->mesh_data.Add(label, md_base_mg, fields);
  }
}

parthenon::TaskID
AddOperatorSplitFinalizeTasks(parthenon::TaskList &tl, parthenon::TaskID dependency,
                              std::shared_ptr<MeshData<Real>> &md_derived,
                              std::shared_ptr<MeshData<Real>> &md_comm) {
  auto ready = Closure::AddPostSplitTask(tl, dependency, md_derived.get());
  return AddDerivedTasks(tl, ready, md_derived, md_comm);
}

parthenon::TaskID
AddOperatorSplitFinalizeTasks(parthenon::TaskList &tl, parthenon::TaskID dependency,
                              std::shared_ptr<MeshData<Real>> &md_base) {
  namespace mdname = riot::container_names;
  auto *pmesh = md_base->GetMeshPointer();
  auto &mu0 = pmesh->mesh_data.AddShallow(mdname::u0, md_base,
                                          pmesh->mesh_data.GetCreationFields(mdname::u0));
  return AddOperatorSplitFinalizeTasks(tl, dependency, md_base, mu0);
}

auto UniformlyResampleTimeSeries(const parthenon::HostArray2D<Real> &table,
                                 const std::string &new_name) {
  const int nrows = table.extent(0);
  PARTHENON_REQUIRE(nrows >= 2, "Time series must have at least 2 rows");
  PARTHENON_REQUIRE(table.extent(1) == 2, "Table must have exactly 2 columns");

  Real min_dt = std::numeric_limits<Real>::max();
  for (int i = 0; i < nrows - 1; ++i) {
    Real dt = table(i + 1, 0) - table(i, 0);
    PARTHENON_REQUIRE(dt > 0, "Time series must be monotonically increasing");
    min_dt = std::min(min_dt, dt);
  }

  const Real t_start = table(0, 0);
  const Real t_end = table(nrows - 1, 0);
  const int new_nrows = static_cast<int>((t_end - t_start) / min_dt) + 1;

  parthenon::HostArray2D<Real> result(new_name, new_nrows, 2);

  int j = 0;
  for (int i = 0; i < new_nrows; ++i) {
    const Real t = t_start + i * min_dt;
    result(i, 0) = t;

    while (j < nrows - 1 && table(j + 1, 0) < t) {
      ++j;
    }

    if (j >= nrows - 1) {
      result(i, 1) = table(nrows - 1, 1);
    } else if (table(j, 0) == t) {
      result(i, 1) = table(j, 1);
    } else {
      const Real t0 = table(j, 0);
      const Real t1 = table(j + 1, 0);
      const Real v0 = table(j, 1);
      const Real v1 = table(j + 1, 1);
      const Real alpha = (t - t0) / (t1 - t0);
      result(i, 1) = v0 + alpha * (v1 - v0);
    }
  }

  return result;
}

} // namespace RiotUtils
