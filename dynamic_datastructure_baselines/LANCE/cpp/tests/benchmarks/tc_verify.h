/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The host triangle count the GPU answer is checked against, from the same
 * edges the structure was given.
 *
 * DELIBERATELY NOT THE SAME ALGORITHM, which is the only thing that makes it
 * worth running. The GPU walk orders vertices by DEGREE, breaking ties by id,
 * and the whole correctness argument for it is that a triangle is found once
 * under ANY total order, degree order being a performance heuristic and
 * nothing more. So this orders by ID alone. If the argument is wrong, the two
 * disagree; if the check reused the degree order it could not tell.
 *
 * It also reaches the answer by a merge over sorted adjacency rather than by
 * hashing, so a bug in the probe cannot be reproduced here.
 *
 * O(sum over edges of the smaller endpoint's degree), on one core. That is
 * affordable at R-MAT scale 16 and not at scale 22, which is why the
 * benchmark only asks for it under --verify and says so in the row.
 *
 * SELF-LOOPS AND REPEATED EDGES ARE REMOVED FIRST, matching what the
 * structure is required to hold: a self-loop fails the strict orientation
 * test on the device and a repeated edge would be counted twice on both
 * sides, so neither belongs in either count.
 */

#ifndef IPDPS_TC_VERIFY_H
#define IPDPS_TC_VERIFY_H

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace tc {

/// The simple symmetric graph the count above is taken over, as a deduplicated
/// DIRECTED edge list: every (src, dst) the structure is required to hold, and
/// nothing else. Separated out so that a disagreement can be attributed to the
/// edge sets, or to the lookup, before it is attributed to the walk.
template <typename vertex_t>
inline std::vector<std::pair<vertex_t, vertex_t>> reference_directed_edge_list(
  std::vector<std::pair<vertex_t, vertex_t>> const& edges, int64_t n)
{
  std::vector<std::pair<vertex_t, vertex_t>> out;
  if (n <= 0) { return out; }

  std::vector<std::vector<vertex_t>> adj(static_cast<size_t>(n));
  for (auto const& e : edges) {
    auto const s = e.first;
    auto const d = e.second;
    if (s == d) { continue; }
    if (s < 0 || d < 0 || s >= n || d >= n) { continue; }
    adj[static_cast<size_t>(s)].push_back(d);
    adj[static_cast<size_t>(d)].push_back(s);
  }
  for (int64_t v = 0; v < n; ++v) {
    auto& a = adj[static_cast<size_t>(v)];
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
    for (auto const d : a) { out.emplace_back(static_cast<vertex_t>(v), d); }
  }
  return out;
}

template <typename vertex_t>
inline uint64_t reference_directed_edges(
  std::vector<std::pair<vertex_t, vertex_t>> const& edges, int64_t n)
{
  return reference_directed_edge_list<vertex_t>(edges, n).size();
}

/**
 * @brief The triangle count of the undirected simple graph on @p edges.
 *
 * @param edges  (src, dst) pairs, in either or both directions; the graph is
 *               treated as undirected and symmetrised here.
 * @param n       vertex count, so isolated vertices are accounted for.
 */
template <typename vertex_t>
inline uint64_t reference_host(std::vector<std::pair<vertex_t, vertex_t>> const& edges,
                               int64_t n)
{
  if (n <= 0) { return 0; }

  // Symmetric adjacency, sorted and deduplicated, self-loops dropped.
  std::vector<std::vector<vertex_t>> adj(static_cast<size_t>(n));
  for (auto const& e : edges) {
    auto const s = e.first;
    auto const d = e.second;
    if (s == d) { continue; }
    if (s < 0 || d < 0 || s >= n || d >= n) { continue; }
    adj[static_cast<size_t>(s)].push_back(d);
    adj[static_cast<size_t>(d)].push_back(s);
  }
  for (auto& a : adj) {
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
  }

  // The two gates, by id. Gate 1 keeps each undirected edge once, as u < v;
  // gate 2 keeps only the common neighbours above v, so each triangle is
  // discovered from its lowest edge only.
  uint64_t total = 0;
  for (int64_t u = 0; u < n; ++u) {
    auto const& au = adj[static_cast<size_t>(u)];
    for (auto const v : au) {
      if (!(static_cast<int64_t>(v) > u)) { continue; }  // gate 1
      auto const& av = adj[static_cast<size_t>(v)];

      // |{w in N(u) ∩ N(v) : w > v}|, by merge.
      auto i = au.begin();
      auto j = av.begin();
      while (i != au.end() && j != av.end()) {
        if (*i < *j) {
          ++i;
        } else if (*j < *i) {
          ++j;
        } else {
          if (*i > v) { ++total; }  // gate 2
          ++i;
          ++j;
        }
      }
    }
  }

  return total;
}

}  // namespace tc

#endif  // IPDPS_TC_VERIFY_H
