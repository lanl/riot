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

#ifndef RIOT_TST_UNIT_TEST_CAD_STEP_CHECKS_HPP_
#define RIOT_TST_UNIT_TEST_CAD_STEP_CHECKS_HPP_

// Checks shared by the two STEP readers (test_cad_step_occt.cpp,
// test_cad_step_python.cpp).
//
// Each test writes the same STEP file: an assembly, in millimeters, holding
//   * "ball":  a sphere of radius 10 placed at (20, 0, 0)
//   * "block": a 10 x 20 x 30 box, used by two instances,
//       "block_a" in place, and
//       "block_b" rotated 90 degrees about z, then moved by (0, 50, 0).
// Reading it back checks part selection by product and by instance name, that each
// instance keeps its placement in the assembly, unit conversion, and the tessellation.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

#include "riot_pgen/cad/mesh_solid.hpp"
#include "riot_pgen/cad/step_reader.hpp"
#include "riot_pgen/cad/tri_mesh.hpp"

namespace riot_cad_test {

using namespace riot_cad;
using Catch::Approx;
using StepReader = std::function<TriMesh(const std::string &, const StepOptions &)>;

inline const std::string kStepFile = "riot_test_cad_assembly.step";

// run inside a TEST_CASE, after writing kStepFile
inline void check_step_reader(const StepReader &reader) {
  auto load = [&](const std::string &part, const std::string &unit = "cm",
                  double deflection = 0.01, double angular = 0.1) {
    StepOptions opts;
    opts.part = part;
    opts.length_unit = unit;
    opts.linear_deflection = deflection;
    opts.angular_deflection = angular;
    auto mesh = reader(kStepFile, opts);
    weld(mesh, 1.e-8 * mesh.bbox_diagonal());
    return MeshSolid(std::move(mesh));
  };

  SECTION("a product used once, with its instance placement") {
    auto ball = load("ball");
    REQUIRE(ball.report().closure == Closure::balanced);
    // radius 1 cm sphere at (2, 0, 0) cm, tessellated to within 0.01 cm
    REQUIRE(ball.report().signed_volume == Approx(4.0 / 3.0 * M_PI).epsilon(0.03));
    REQUIRE(ball.contains({2.0, 0.0, 0.0}));
    REQUIRE(ball.contains({2.9, 0.0, 0.0}));
    REQUIRE_FALSE(ball.contains({0.5, 0.0, 0.0}));
    REQUIRE_FALSE(ball.contains({3.1, 0.0, 0.0}));
  }

  SECTION("a product used twice gives both instances") {
    auto blocks = load("block");
    REQUIRE(blocks.report().closure == Closure::balanced);
    REQUIRE(blocks.report().signed_volume == Approx(2 * 6.0).epsilon(1e-6));
    REQUIRE(blocks.contains({0.5, 1.0, 1.5}));  // block_a: [0,1]x[0,2]x[0,3]
    REQUIRE(blocks.contains({-1.0, 5.5, 1.5})); // block_b: [-2,0]x[5,6]x[0,3]
  }

  SECTION("an instance by name, rotated and moved") {
    auto b = load("block_b");
    REQUIRE(b.report().signed_volume == Approx(6.0).epsilon(1e-6));
    REQUIRE(b.contains({-1.0, 5.5, 1.5}));
    REQUIRE_FALSE(b.contains({0.5, 5.5, 1.5})); // where it would be without the rotation
    REQUIRE_FALSE(b.contains({0.5, 1.0, 1.5})); // block_a is not included
  }

  SECTION("everything, and the whole assembly by name") {
    for (const std::string part : {"*", "assembly"}) {
      auto all = load(part);
      REQUIRE(all.report().signed_volume ==
              Approx(12.0 + 4.0 / 3.0 * M_PI).epsilon(0.01));
    }
  }

  SECTION("units") {
    auto mm = load("ball", "mm", 0.1);
    REQUIRE(mm.contains({20.0, 0.0, 0.0}));
    REQUIRE(mm.bounds()[1][0] == Approx(30.0).epsilon(1e-3));
    auto m = load("block_a", "m", 1.e-4);
    REQUIRE(m.report().signed_volume == Approx(6.e-6).epsilon(1e-6));
  }

  SECTION("a finer deflection gives a more accurate surface") {
    // with a loose angle limit, so the distance limit is the one that binds
    const double exact = 4.0 / 3.0 * M_PI;
    const double coarse = load("ball", "cm", 0.05, 1.0).report().signed_volume;
    const double fine = load("ball", "cm", 0.002, 1.0).report().signed_volume;
    REQUIRE(std::abs(fine - exact) < std::abs(coarse - exact));
    REQUIRE(fine == Approx(exact).epsilon(5e-3));
  }

  SECTION("a missing part names the labels that exist") {
    StepOptions opts;
    opts.part = "nonexistent";
    try {
      reader(kStepFile, opts);
      FAIL("expected an exception");
    } catch (const std::runtime_error &e) {
      const std::string msg = e.what();
      REQUIRE(msg.find("\"ball\"") != std::string::npos);
      REQUIRE(msg.find("\"block_b\"") != std::string::npos);
    }
  }
}

} // namespace riot_cad_test

#endif // RIOT_TST_UNIT_TEST_CAD_STEP_CHECKS_HPP_
