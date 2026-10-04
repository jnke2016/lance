/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * REAL-WORLD GRAPH FILES, WITHOUT KNOWING WHICH FORMAT THEY ARE.
 *
 * The datasets for this study are not on this machine yet, so the reader
 * cannot be written against a known layout. It detects instead. The four
 * shapes that cover SNAP, Network Repository, Koblenz, DIMACS, SuiteSparse and
 * the temporal collections are:
 *
 *   Matrix Market   "%%MatrixMarket ..." banner, "%" comments, then a
 *                   "rows cols nnz" line, then 1-BASED entries. The banner's
 *                   "symmetric" / "hermitian" / "skew-symmetric" qualifier
 *                   means only one triangle is stored, so the mirror is
 *                   emitted here; that is decompressing the storage format,
 *                   not a decision about the graph.
 *   Edge list       no banner, "#" / "%" / "//" comment lines, then
 *                   "src dst" per line. 0-based or 1-based is decided from the
 *                   data: a file whose minimum id is 1 and which mentions no 0
 *                   is shifted down.
 *   Weighted        a third column that parses as a float. Ignored.
 *   Temporal        a third (or fourth) column that is a unix timestamp.
 *                   Ignored here; the insertion benchmark will want it and can
 *                   ask for it with want_extra.
 *
 * and any of them gzipped, detected by the 1f 8b magic and piped through
 * gzip -dc rather than linking zlib, which keeps this header standalone.
 *
 * The parser is hand-rolled over a single fread of the whole file. strtol per
 * token on a 3 GB edge list costs minutes; this costs seconds, and the loader
 * is not the thing being measured.
 */

#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace graph_src {
namespace file {

struct EdgeArrays {
  std::vector<int32_t> srcs{};
  std::vector<int32_t> dsts{};
  std::vector<int64_t> extra{};  // timestamp column, empty unless want_extra
  int32_t num_vertices{0};
  bool mirrored{false};  // the file stored one triangle and both were emitted
  std::string format{};
};

namespace detail {

// Whole file into memory. gzip goes through a pipe, so the size is not known
// up front and the buffer grows; plain files are one fread at the exact size.
inline std::vector<char> slurp(std::string const& path)
{
  auto* probe = std::fopen(path.c_str(), "rb");
  if (probe == nullptr) { throw std::runtime_error("cannot open " + path); }
  unsigned char magic[2] = {0, 0};
  auto const got         = std::fread(magic, 1, 2, probe);
  std::fclose(probe);

  bool const gzipped = (got == 2) && (magic[0] == 0x1f) && (magic[1] == 0x8b);

  std::vector<char> buf;
  if (gzipped) {
    if (path.find('\'') != std::string::npos) {
      throw std::runtime_error("refusing to shell out for a path containing a quote: " + path);
    }
    auto* pipe = ::popen(("gzip -dc '" + path + "'").c_str(), "r");
    if (pipe == nullptr) { throw std::runtime_error("cannot start gzip for " + path); }
    size_t constexpr chunk = size_t{1} << 24;
    size_t at              = 0;
    for (;;) {
      buf.resize(at + chunk);
      auto const n = std::fread(buf.data() + at, 1, chunk, pipe);
      at += n;
      if (n < chunk) { break; }
    }
    buf.resize(at);
    ::pclose(pipe);
  } else {
    auto* f = std::fopen(path.c_str(), "rb");
    std::fseek(f, 0, SEEK_END);
    auto const n = static_cast<size_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    buf.resize(n);
    if (std::fread(buf.data(), 1, n, f) != n) {
      std::fclose(f);
      throw std::runtime_error("short read on " + path);
    }
    std::fclose(f);
  }
  buf.push_back('\n');  // so the last line needs no special case
  return buf;
}

// A comma separates columns too: it-2004_edges_symmetric.csv is "src,dst".
inline bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == ','; }

// Signed integer at *p, advancing p past it. Returns false at end of line.
inline bool next_int(char const*& p, char const* end, int64_t& out)
{
  while (p < end && is_space(*p)) { ++p; }
  if (p >= end || *p == '\n') { return false; }
  bool neg = false;
  if (*p == '-' || *p == '+') {
    neg = (*p == '-');
    ++p;
  }
  if (p >= end || *p < '0' || *p > '9') {  // a float column: skip the token
    while (p < end && !is_space(*p) && *p != '\n') { ++p; }
    return false;
  }
  int64_t v = 0;
  while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p++ - '0'); }
  while (p < end && !is_space(*p) && *p != '\n') { ++p; }  // trailing ".5e3" etc
  out = neg ? -v : v;
  return true;
}

inline void skip_line(char const*& p, char const* end)
{
  while (p < end && *p != '\n') { ++p; }
  if (p < end) { ++p; }
}

inline bool is_comment(char c) { return c == '#' || c == '%' || c == '/'; }

}  // namespace detail

/**
 * @brief Read @p path into 0-based source and destination arrays.
 *
 * @param want_extra keep the third integer column (a timestamp, for the
 *        insertion benchmark) instead of discarding it.
 */
inline EdgeArrays read(std::string const& path, bool want_extra = false)
{
  auto const buf   = detail::slurp(path);
  char const* p    = buf.data();
  char const* end  = buf.data() + buf.size();
  EdgeArrays out{};

  bool matrix_market = false;
  bool mirror        = false;
  if (static_cast<size_t>(end - p) > 14 && std::strncmp(p, "%%MatrixMarket", 14) == 0) {
    matrix_market = true;
    char const* line_end = p;
    while (line_end < end && *line_end != '\n') { ++line_end; }
    std::string banner(p, static_cast<size_t>(line_end - p));
    for (auto& c : banner) { c = static_cast<char>(std::tolower(c)); }
    mirror = banner.find("symmetric") != std::string::npos ||
             banner.find("hermitian") != std::string::npos;
    detail::skip_line(p, end);
  }

  // Comments, then for Matrix Market one dimension line that is not an edge.
  for (;;) {
    while (p < end && detail::is_space(*p)) { ++p; }
    if (p < end && (*p == '\n' || detail::is_comment(*p))) {
      detail::skip_line(p, end);
      continue;
    }
    break;
  }

  size_t reserve = static_cast<size_t>(end - buf.data()) / 12;  // ~12 B a line
  if (matrix_market) {
    int64_t rows = 0, cols = 0, nnz = 0;
    detail::next_int(p, end, rows);
    detail::next_int(p, end, cols);
    detail::next_int(p, end, nnz);
    detail::skip_line(p, end);
    out.num_vertices = static_cast<int32_t>(rows > cols ? rows : cols);
    reserve          = static_cast<size_t>(nnz);
  }
  if (mirror) { reserve *= 2; }
  out.srcs.reserve(reserve);
  out.dsts.reserve(reserve);
  if (want_extra) { out.extra.reserve(reserve); }

  int64_t min_id = INT64_MAX, max_id = -1;
  while (p < end) {
    if (detail::is_comment(*p)) {
      detail::skip_line(p, end);
      continue;
    }
    int64_t s = 0, d = 0, t = 0;
    if (!detail::next_int(p, end, s) || !detail::next_int(p, end, d)) {
      detail::skip_line(p, end);
      continue;
    }
    bool const has_t = want_extra && detail::next_int(p, end, t);
    detail::skip_line(p, end);

    if (s < min_id) { min_id = s; }
    if (d < min_id) { min_id = d; }
    if (s > max_id) { max_id = s; }
    if (d > max_id) { max_id = d; }

    out.srcs.push_back(static_cast<int32_t>(s));
    out.dsts.push_back(static_cast<int32_t>(d));
    if (want_extra) { out.extra.push_back(has_t ? t : 0); }
    if (mirror) {
      out.srcs.push_back(static_cast<int32_t>(d));
      out.dsts.push_back(static_cast<int32_t>(s));
      if (want_extra) { out.extra.push_back(has_t ? t : 0); }
    }
  }

  if (out.srcs.empty()) { throw std::runtime_error("no edges parsed from " + path); }

  // Matrix Market is 1-based by specification. An edge list is whatever it is,
  // so the shift is taken from the data: no vertex 0 anywhere and a minimum of
  // 1 is 1-based. A 0-based file that happens never to use vertex 0 loses
  // nothing by the shift either, since that vertex has no edges.
  if (matrix_market || min_id == 1) {
    for (auto& v : out.srcs) { --v; }
    for (auto& v : out.dsts) { --v; }
    --max_id;
  }
  if (max_id + 1 > out.num_vertices) { out.num_vertices = static_cast<int32_t>(max_id + 1); }

  out.mirrored = mirror;
  out.format   = matrix_market ? (mirror ? "mtx-symmetric" : "mtx") : "edgelist";
  return out;
}

}  // namespace file
}  // namespace graph_src
