//========================================================================================
// (C) (or copyright) 2023-2026. Triad National Security, LLC. All rights reserved.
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

#include "riot_pgen/regions.hpp"

#include <memory>

namespace region_pgen {

namespace {
// Built on the first ProblemGenerator call, so restarts (which never call it) never read
// region geometry, and freed by ReleaseBlockInitData once the mesh is initialized.
std::unique_ptr<BlockInitData> &block_init_data() {
  static std::unique_ptr<BlockInitData> data;
  return data;
}
} // namespace

BlockInitData &GetBlockInitData(ParameterInput *pin) {
  auto &data = block_init_data();
  // construction is collective (CAD regions broadcast their surfaces), and every rank
  // has at least one block, so every rank gets here
  if (!data) data = std::make_unique<BlockInitData>(pin);
  return *data;
}

void ReleaseBlockInitData() { block_init_data().reset(); }

//----------------------------------------------------------------------------------------
//! \fn  void region_pgen::ProblemGenerator
//! \brief
void ProblemGenerator(MeshBlock *pmb, ParameterInput *pin) {
  GetBlockInitData(pin).InitBlock(pmb, pin);
}

} // namespace region_pgen
