//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC. The Government is granted
// for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable
// worldwide license in this material to reproduce, prepare derivative works, distribute
// copies to the public, perform publicly and display publicly, and to permit others to do
// so.
//========================================================================================
#ifndef RIOT_UTILS_BACKTRACKING_LINE_SEARCH_HPP_
#define RIOT_UTILS_BACKTRACKING_LINE_SEARCH_HPP_

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace RiotUtils {

template <typename T>
struct BacktrackingLineSearchOptions {
  T contraction = 0.5;
  T sufficient_decrease = 1.e-4;
  T minimum_step = 0.125;
  int max_backtracks = 3;
};

template <typename T>
class BacktrackingLineSearch {
 public:
  static constexpr int max_nonfinite_backtracks = 24;

  explicit BacktrackingLineSearch(const BacktrackingLineSearchOptions<T> &options)
      : options_(options) {}

  void Reset(const T baseline) {
    baseline_ = baseline;
    trial_ = baseline;
    step_ = 1.0;
    evaluated_step_ = 1.0;
    backtracks_ = 0;
    nonfinite_backtracks_ = 0;
    retry_ = false;
    accepted_at_limit_ = false;
  }

  void Evaluate(const T trial) {
    trial_ = trial;
    evaluated_step_ = step_;
    if (!std::isfinite(trial_)) {
      if (nonfinite_backtracks_ >= max_nonfinite_backtracks) {
        throw std::runtime_error(
            "Line search failed to find a finite trial residual");
      }
      step_ *= options_.contraction;
      ++backtracks_;
      ++nonfinite_backtracks_;
      retry_ = true;
      return;
    }
    const T target = (1.0 - options_.sufficient_decrease * step_) * baseline_;
    if (trial_ <= target) {
      retry_ = false;
      return;
    }

    if (backtracks_ >= options_.max_backtracks || step_ <= options_.minimum_step) {
      accepted_at_limit_ = true;
      retry_ = false;
      return;
    }

    step_ = std::max(options_.minimum_step, options_.contraction * step_);
    ++backtracks_;
    retry_ = true;
  }

  T Step() const { return step_; }
  T EvaluatedStep() const { return evaluated_step_; }
  T Baseline() const { return baseline_; }
  T Trial() const { return trial_; }
  int Backtracks() const { return backtracks_; }
  int MaximumEvaluations() const {
    return options_.max_backtracks + max_nonfinite_backtracks + 1;
  }
  bool Retry() const { return retry_; }
  bool AcceptedAtLimit() const { return accepted_at_limit_; }

 private:
  BacktrackingLineSearchOptions<T> options_;
  T baseline_ = 0.0;
  T trial_ = 0.0;
  T step_ = 1.0;
  T evaluated_step_ = 1.0;
  int backtracks_ = 0;
  int nonfinite_backtracks_ = 0;
  bool retry_ = false;
  bool accepted_at_limit_ = false;
};

} // namespace RiotUtils

#endif // RIOT_UTILS_BACKTRACKING_LINE_SEARCH_HPP_
