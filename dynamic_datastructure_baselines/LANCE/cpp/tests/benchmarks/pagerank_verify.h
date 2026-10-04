/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * THE CHECK, shared by every baseline.
 *
 * The scan study could check a count, because a scan's output is a set of
 * edges and getting the size right is already most of getting it right.
 * PageRank's output is a vector of floats, so a count proves nothing: an
 * iteration that converges to the wrong answer returns exactly as many
 * numbers as one that does not. The rank vector itself has to be compared,
 * against a reference computed on the host from the same edges.
 *
 * THE REFERENCE IS THE BASELINE'S OWN RECURRENCE, NOT A TEXTBOOK ONE. These
 * implementations do not agree on when they stop, on whether the teleport
 * term is divided by the vertex count, or on what they hold in the rank array
 * between iterations, and a reference that ignores those differences would
 * report every baseline as wrong. So the reference below takes the scheme as
 * parameters and reproduces it step for step, which is exactly what a port
 * needs checked: does it still compute what the original computed.
 *
 * DOUBLE ON THE HOST, FLOAT ON THE DEVICE, so an exact match is not the bar.
 * A push iteration accumulates one atomicAdd per edge into a float, and an
 * R-MAT hub absorbs millions of them, so the rounding is real and grows with
 * degree. `max_rel_err` is therefore always reported, and the pass threshold
 * is loose enough not to fail on float accumulation alone. Reading the error
 * is the point; the verdict is a convenience.
 *
 * UNTIMED, ALWAYS. Everything here runs after the timer has stopped.
 */

#ifndef IPDPS_PAGERANK_VERIFY_H
#define IPDPS_PAGERANK_VERIFY_H

#include <thrust/count.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pagerank {

// What `ranked_V` counts. Every formulation here gives every vertex a
// positive teleport term, isolated ones included, so a vertex without a
// finite positive rank was not computed at all.
struct is_ranked_t {
  template <typename T>
  __host__ __device__ bool operator()(T r) const
  {
    return isfinite(static_cast<double>(r)) && static_cast<double>(r) > 0.0;
  }
};

template <typename it_t>
int64_t ranked(it_t ranks, size_t n)
{
  return static_cast<int64_t>(
    thrust::count_if(thrust::device, ranks, ranks + n, is_ranked_t{}));
}

struct Params {
  double delta{0.85};      // damping
  double threshold{0.01};  // relative change below which a vertex is settled
  int max_iter{50};
  // Loose on purpose; see the header note on float accumulation.
  double tolerance{1e-2};
};

/// Gunrock's push PageRank, on the host, in double.
///
/// Step for step from pr_problem.cuh::Reset and pr_enactor.cuh::Core, with
/// the defaults Gunrock ships: normalize on, scale off, delta 0.85,
/// threshold 0.01, max-iter 50. Three details are easy to get wrong and are
/// reproduced deliberately:
///
///  - the rank array holds PR(v)/deg(v) THROUGHOUT the loop, not PR(v). The
///    division is folded into the update so the per-edge operator can be a
///    bare atomicAdd, and it is undone once at the end;
///  - the loop is `while (!stop) { if (it != 0) filter; advance; ++it; }`, so
///    the FIRST iteration has no filter and the LAST advance's result is
///    never read. Both follow from the stop condition being tested before
///    each iteration rather than after;
///  - a vertex counts as updated when |new - old| > threshold * old, which is
///    relative to the old value, so the settling test tightens as ranks
///    shrink.
///
/// `edges` are packed (src << 32) | dst, the same packing scan_verify.h uses.
/// Returns the rank vector and writes the iteration count to `iters_out`.
inline std::vector<double> reference_push(std::vector<uint64_t> const& edges,
                                          int64_t v_count,
                                          Params const& p,
                                          int* iters_out)
{
  auto const n = static_cast<size_t>(v_count);
  std::vector<int64_t> deg(n, 0);
  for (auto const e : edges) { ++deg[static_cast<size_t>(e >> 32)]; }

  auto const init  = 1.0 / static_cast<double>(v_count);
  auto const reset = (1.0 - p.delta) / static_cast<double>(v_count);

  std::vector<double> curr(n), next(n, 0.0);
  for (size_t v = 0; v < n; ++v) {
    curr[v] = deg[v] != 0 ? init / static_cast<double>(deg[v]) : init;
  }

  int64_t updated = 1;
  int it          = 0;
  /* NOTE: updated == 0 is not the exit. ORIGINAL:
   *   while (updated != 0 && it < p.max_iter) {
   */
  while (it < p.max_iter) {
    if (it != 0) {
      updated = 0;
      for (size_t v = 0; v < n; ++v) {
        auto const old = curr[v];
        auto nv        = reset + p.delta * next[v];
        if (deg[v] != 0) { nv /= static_cast<double>(deg[v]); }
        if (!std::isfinite(nv)) { nv = 0.0; }
        curr[v] = nv;
        if (std::fabs(nv - old) > p.threshold * old) { ++updated; }
      }
      std::fill(next.begin(), next.end(), 0.0);
    }
    for (auto const e : edges) {
      next[static_cast<size_t>(e & 0xFFFFFFFFull)] +=
        curr[static_cast<size_t>(e >> 32)];
    }
    ++it;
  }

  for (size_t v = 0; v < n; ++v) {
    if (deg[v] != 0) { curr[v] *= static_cast<double>(deg[v]); }
  }

  if (iters_out != nullptr) { *iters_out = it; }
  return curr;
}

/// cuGraph's PageRank, on the host, in double. LANCE's is written against
/// this recurrence, so this is its reference.
///
/// The two differences from reference_push above are the whole reason a
/// separate function exists. The rank array holds PR(v) itself rather than
/// PR(v)/deg(v), and the rank of a dangling vertex is redistributed instead
/// of being dropped, so the vector sums to one at every iteration where
/// Gunrock's leaks. `epsilon` is an absolute L1 change over the whole vector.
///
/// This is `oracle_pagerank` from tests/link_analysis/molt_pagerank_test.cu,
/// reading a packed edge list instead of two vectors.
inline std::vector<double> reference_cugraph(std::vector<uint64_t> const& edges,
                                             int64_t v_count,
                                             double alpha,
                                             double epsilon,
                                             int max_iter,
                                             int* iters_out)
{
  auto const n = static_cast<size_t>(v_count);
  std::vector<double> outdeg(n, 0.0);
  for (auto const e : edges) { outdeg[static_cast<size_t>(e >> 32)] += 1.0; }

  std::vector<double> pr(n, 1.0 / static_cast<double>(n));
  std::vector<double> next(n, 0.0);

  int it = 0;
  for (; it < max_iter;) {
    double dangling = 0.0;
    for (size_t v = 0; v < n; ++v) {
      if (outdeg[v] == 0.0) { dangling += pr[v]; }
    }
    auto const base = (dangling * alpha + (1.0 - alpha)) / static_cast<double>(n);
    std::fill(next.begin(), next.end(), base);

    for (auto const e : edges) {
      auto const s = static_cast<size_t>(e >> 32);
      next[static_cast<size_t>(e & 0xFFFFFFFFull)] += alpha * pr[s] / outdeg[s];
    }

    double diff = 0.0;
    for (size_t v = 0; v < n; ++v) { diff += std::fabs(next[v] - pr[v]); }
    pr.swap(next);
    ++it;
    /* NOTE: same rule as the benches. The reference runs max_iter and does
     * not return early. ORIGINAL:
     *   if (diff < epsilon) { break; }
     */
  }

  if (iters_out != nullptr) { *iters_out = it; }
  return pr;
}

/// Hornet's and cuSTINGER's PageRank, on the host, in double. The two are the
/// same design by the same author, so one function serves both.
///
/// The rank array holds PR(v), the teleport term is (1 - damp)/n added to
/// every vertex, a dangling vertex contributes nothing and its rank is not
/// redistributed, and the loop stops when the L1 change over the whole vector
/// falls to or below `threshold`. The test is at the TOP of the loop against
/// the previous iteration's change, seeded above the threshold, so the first
/// iteration always runs.
///
/// `pull` is the one difference between the two. Hornet's AddContribuitionsPush
/// sends contri[src] to curr_pr[dst]; cuSTINGER's shipped call is the other
/// operator, which adds contri[dst] to curr_pr[src]. On a graph stored as
/// out-neighbours those are different computations, not two routes to one
/// answer, so the flag picks which one is being checked.
inline std::vector<double> reference_damped_l1(std::vector<uint64_t> const& edges,
                                               int64_t v_count,
                                               double damp,
                                               double threshold,
                                               int max_iter,
                                               bool pull,
                                               int* iters_out)
{
  auto const n = static_cast<size_t>(v_count);
  std::vector<double> deg(n, 0.0);
  for (auto const e : edges) { deg[static_cast<size_t>(e >> 32)] += 1.0; }

  auto const teleport = (1.0 - damp) / static_cast<double>(n);

  std::vector<double> pr(n, 1.0 / static_cast<double>(n));
  std::vector<double> curr(n, 0.0), contri(n, 0.0);

  int it       = 0;
  double moved = threshold + 1.0;
  /* NOTE: the threshold is not the exit. ORIGINAL:
   *   while (it < max_iter && moved > threshold) {
   */
  while (it < max_iter) {
    std::fill(curr.begin(), curr.end(), 0.0);
    for (size_t v = 0; v < n; ++v) {
      contri[v] = deg[v] == 0.0 ? 0.0 : pr[v] / deg[v];
    }
    for (auto const e : edges) {
      auto const s = static_cast<size_t>(e >> 32);
      auto const d = static_cast<size_t>(e & 0xFFFFFFFFull);
      if (pull) {
        curr[s] += contri[d];
      } else {
        curr[d] += contri[s];
      }
    }
    moved = 0.0;
    for (size_t v = 0; v < n; ++v) {
      curr[v] = teleport + damp * curr[v];
      moved += std::fabs(curr[v] - pr[v]);
      pr[v] = curr[v];
    }
    ++it;
  }

  if (iters_out != nullptr) { *iters_out = it; }
  return pr;
}

/// cuSTINGER's PageRank, on the host, in double. It is Hornet's recurrence for
/// most vertices and something else entirely for the rest, so it cannot share
/// reference_damped_l1.
///
/// THE LOAD BALANCER IS THE ALGORITHM HERE, NOT A SCHEDULE. StaticPageRank::Init
/// builds cusLoadBalance with queueZeros = false, so a DEGREE-ZERO VERTEX IS
/// NOT IN THE QUEUE, and three of the five per-vertex passes run over the queue
/// rather than over the graph: resetCurr, computeContribuitionPerVertex and
/// dampAndDiffAndCopy. Only init and sum run over every vertex. For a vertex
/// with no out-edges that means:
///
///  - the damping pass never touches it, so it never receives the teleport
///    term (1 - damp)/n, and it is never multiplied by damp;
///  - resetCurr never clears its accumulator, so what other vertices push into
///    it ACCUMULATES ACROSS EVERY ITERATION instead of being replaced;
///  - prevPR stays at the 1/n that init wrote, forever, which is harmless only
///    because a vertex with no out-edges sends nothing.
///
/// So an isolated vertex ends at exactly 0, and a vertex with in-edges but no
/// out-edges ends holding the raw undamped sum of every contribution that ever
/// arrived. Measured at scale 18: 88,034 of 262,144 vertices affected, and a
/// worst relative error against Hornet's formulation of 17.5.
///
/// The convergence test is unaffected, because absDiff for an unqueued vertex
/// is the 0 that init wrote and sum only ever adds that 0.
inline std::vector<double> reference_custinger(std::vector<uint64_t> const& edges,
                                               int64_t v_count,
                                               double damp,
                                               double threshold,
                                               int max_iter,
                                               int* iters_out)
{
  auto const n = static_cast<size_t>(v_count);
  std::vector<double> deg(n, 0.0);
  for (auto const e : edges) { deg[static_cast<size_t>(e >> 32)] += 1.0; }

  auto const teleport = (1.0 - damp) / static_cast<double>(n);

  std::vector<double> prev(n, 1.0 / static_cast<double>(n));
  std::vector<double> curr(n, 0.0), contri(n, 0.0);

  int it       = 0;
  double moved = threshold + 1.0;
  /* NOTE: the threshold is not the exit. ORIGINAL:
   *   while (it < max_iter && moved > threshold) {
   */
  while (it < max_iter) {
    // resetCurr and computeContribuitionPerVertex, over the queue only.
    for (size_t v = 0; v < n; ++v) {
      if (deg[v] == 0.0) { continue; }
      curr[v]   = 0.0;
      contri[v] = prev[v] / deg[v];
    }
    // addContribuitions, over the queue's edges, which is every edge since a
    // vertex with an out-edge is queued.
    for (auto const e : edges) {
      auto const s = static_cast<size_t>(e >> 32);
      curr[static_cast<size_t>(e & 0xFFFFFFFFull)] += contri[s];
    }
    // dampAndDiffAndCopy, over the queue only. moved is the sum of absDiff
    // over ALL vertices, but an unqueued vertex's absDiff is still the 0 that
    // init wrote, so only the queue contributes.
    moved = 0.0;
    for (size_t v = 0; v < n; ++v) {
      if (deg[v] == 0.0) { continue; }
      curr[v] = teleport + damp * curr[v];
      moved += std::fabs(curr[v] - prev[v]);
      prev[v] = curr[v];
    }
    ++it;
  }

  if (iters_out != nullptr) { *iters_out = it; }
  return curr;
}

/// faimGraph's PageRank, on the host, in double.
///
/// The recurrence is Hornet's, so the only differences are the two written up
/// in faimgraph_pagerank_bench.cu and reproduced here rather than corrected:
/// the seed is 0.0, because initializePageRankVector hands a float to
/// cudaMemset and 0.25f converts to the byte 0; and there is no stop rule, so
/// the loop runs exactly `rounds` times whatever the ranks are doing.
///
/// A dangling vertex needs no guard. d_algPageRankNaive divides by
/// `neighbours` without checking it, but a vertex with no neighbours runs the
/// scatter loop zero times, so the value is never stored.
inline std::vector<double> reference_faimgraph(std::vector<uint64_t> const& edges,
                                               int64_t v_count,
                                               double damp,
                                               int rounds)
{
  auto const n = static_cast<size_t>(v_count);
  std::vector<double> deg(n, 0.0);
  for (auto const e : edges) { deg[static_cast<size_t>(e >> 32)] += 1.0; }

  auto const teleport = (1.0 - damp) / static_cast<double>(n);

  std::vector<double> pr(n, 0.0), next(n, 0.0);
  for (int it = 0; it < rounds; ++it) {
    std::fill(next.begin(), next.end(), 0.0);
    for (auto const e : edges) {
      auto const s = static_cast<size_t>(e >> 32);
      next[static_cast<size_t>(e & 0xFFFFFFFFull)] += pr[s] / deg[s];
    }
    for (size_t v = 0; v < n; ++v) { pr[v] = teleport + damp * next[v]; }
  }
  return pr;
}

/// GPMA's PageRank, on the host, in double, and it is not the recurrence any
/// other baseline here runs.
///
/// gpma_pr is an SpMV eigenvector iteration over the structure as stored:
/// y[row] = q * sum over j in row of x[dst_j]/indeg(dst_j) + (1 - q). So it
/// pulls over OUT-neighbours while dividing by the IN-degree, which is
/// PageRank on the reversed graph, and the additive term is (1 - q) flat
/// rather than (1 - q)/n. The seed is 1.0 at every vertex, not 1/n.
///
/// The stop rule is its own too: both buffers are L2-normalised and the loop
/// ends when the L2 distance between them falls to or below `thres`. That
/// compares the CURRENT and PREVIOUS vectors, which is why both are seeded to
/// 1.0 and why the first iteration can already satisfy it.
inline std::vector<double> reference_gpma(std::vector<uint64_t> const& edges,
                                          int64_t v_count,
                                          double q,
                                          double thres,
                                          int max_iter,
                                          int* iters_out)
{
  auto const n = static_cast<size_t>(v_count);
  std::vector<double> indeg(n, 0.0);
  for (auto const e : edges) { indeg[static_cast<size_t>(e & 0xFFFFFFFFull)] += 1.0; }

  std::vector<std::vector<double>> pr(2, std::vector<double>(n, 1.0));
  std::vector<double> norm0(n), norm1(n);

  int cnt       = 0;
  double dist_l2 = thres + 1.0;
  do {
    auto const& x = pr[cnt % 2];
    auto& y       = pr[(cnt + 1) % 2];
    std::fill(y.begin(), y.end(), 0.0);
    for (auto const e : edges) {
      auto const s = static_cast<size_t>(e >> 32);
      auto const d = static_cast<size_t>(e & 0xFFFFFFFFull);
      y[s] += x[d] / indeg[d];
    }
    for (size_t v = 0; v < n; ++v) { y[v] = q * y[v] + (1.0 - q); }
    ++cnt;

    auto const l2 = [](std::vector<double> const& a) {
      double s = 0.0;
      for (auto const v : a) { s += v * v; }
      return std::sqrt(s);
    };
    auto const m0 = l2(pr[0]);
    auto const m1 = l2(pr[1]);
    double acc    = 0.0;
    for (size_t v = 0; v < n; ++v) {
      auto const d = pr[0][v] / m0 - pr[1][v] / m1;
      acc += d * d;
    }
    dist_l2 = std::sqrt(acc);
  /* NOTE: dist_l2 is not the exit. ORIGINAL:
   *   } while (dist_l2 > thres && cnt < max_iter);
   */
  } while (cnt < max_iter);

  if (iters_out != nullptr) { *iters_out = cnt; }
  return pr[cnt % 2];
}

/// The verdict: do the ranks agree, and did both sides take the same number of
/// iterations to get there.
///
/// ONE ITERATION OF SLACK, AND IT IS NOT LAZINESS. Every baseline here except
/// faimGraph stops by comparing a residual against a constant, and the device
/// computes that residual in float where the reference computes it in double.
/// A float residual can therefore cross the constant one iteration earlier or
/// later than the double one. Measured: LANCE's warp walk stopped at 38 where
/// the reference stopped at 39, with every rank still agreeing to 1.9e-05.
/// Two or more iterations apart is not rounding and does not pass.
///
/// BOTH CONDITIONS ARE NEEDED, because neither catches the other's failure. A
/// run that stops an iteration early is within tolerance of the reference on
/// every high-rank vertex, so the error alone lets it through; and a run that
/// takes the right number of iterations while computing the wrong thing has
/// the right count, so the count alone lets it through.
inline int verdict(int iters, int ref_iters, double rel_err, double tol)
{
  auto const apart = iters > ref_iters ? iters - ref_iters : ref_iters - iters;
  return (apart <= 1 && rel_err >= 0.0 && rel_err <= tol) ? 1 : 0;
}

/// Worst relative error between a computed vector and the reference. The
/// denominator is floored so a reference rank of zero cannot divide.
template <typename T>
double max_rel_err(std::vector<T> const& got, std::vector<double> const& ref)
{
  if (got.size() != ref.size()) { return -1.0; }
  double worst = 0.0;
  for (size_t v = 0; v < got.size(); ++v) {
    auto const den = std::fabs(ref[v]) > 1e-300 ? std::fabs(ref[v]) : 1e-300;
    auto const err = std::fabs(static_cast<double>(got[v]) - ref[v]) / den;
    if (err > worst) { worst = err; }
  }
  return worst;
}

}  // namespace pagerank

#endif  // IPDPS_PAGERANK_VERIFY_H
