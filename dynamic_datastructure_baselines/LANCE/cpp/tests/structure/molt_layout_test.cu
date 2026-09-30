/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * MOLT layout, stages S2-S4 — host only, no GPU, no allocation.
 *
 * The layout section of molt_graph.hpp — everything above its pool and graph
 * classes — is pure arithmetic, so the whole of classification, placement and
 * descriptor packing can be checked without a kernel, an allocation or a device.
 * That is the point of this test: it is the spec in executable form, and it runs
 * in milliseconds. molt_build_test.cu covers what needs a GPU.
 *
 * The golden vector is the five-vertex graph worked out by hand in
 * docs/example/graph_creation and tabulated in section B4 of
 * docs/WT-CSR_blueprint_v1/WT-CSR_implementation. Every unit index below was
 * derived on paper before any code was written, so this test is an oracle for
 * the implementation rather than a restatement of it.
 */

#include <cugraph/molt_graph.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, std::string const& what)
{
  if (!condition) {
    std::printf("    FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

template <typename T>
void check_eq(T got, T want, std::string const& what)
{
  if (got != want) {
    std::printf("    FAIL: %s (got %lld, want %lld)\n",
                what.c_str(),
                static_cast<long long>(got),
                static_cast<long long>(want));
    ++g_failures;
  }
}

using vertex_t = int32_t;
using edge_t   = int32_t;

using geometry   = cugraph::molt_geometry_t<vertex_t, edge_t>;
using geometry64 = cugraph::molt_geometry_t<int64_t, int64_t>;
using descriptor = cugraph::molt_descriptor_t;
using unit_t     = cugraph::molt_unit_t;

// ---------------------------------------------------------------------------
// 1. geometry
// ---------------------------------------------------------------------------

// Compile-time, because these are invariants rather than expectations: if any
// of them changes, every kernel in the build changes with it.
// Capacities are 8/16/32, not 7/15/31: the mask word became a key slot
// (requirement 134). The powers of two are the point rather than a coincidence —
// a degree-16 vertex now fits a 64 B leaf instead of a 128 B one, and a degree-32
// vertex fits ONE leaf at height 1 instead of two leaves under an internal node.
static_assert(geometry::words_per_unit == 8);
static_assert(geometry::class_slots(0) == 8);
static_assert(geometry::class_slots(1) == 16);
static_assert(geometry::class_slots(2) == 32);
static_assert(geometry::class_units(0) == 1);
static_assert(geometry::class_units(1) == 2);
static_assert(geometry::class_units(2) == 4);
static_assert(geometry::fanout == 16);
static_assert(geometry::max_slots == 32);
static_assert(geometry::node_units == 4);

static_assert(geometry64::words_per_unit == 4);
static_assert(geometry64::class_slots(0) == 4);
static_assert(geometry64::class_slots(1) == 8);
static_assert(geometry64::class_slots(2) == 16);
static_assert(geometry64::fanout == 8);

// A leaf must not exceed a warp, so that one lane per slot still works. 32 is the
// boundary and the largest class now sits exactly on it.
static_assert(geometry::max_slots <= 32);
static_assert(geometry64::max_slots <= 32);

// Every class is a whole number of the four keys in a 16 B chunk, which is what
// lets the vectorized probe drop its tail mask: the last chunk ends exactly on
// the last slot, so there is no over-read to exclude (requirement 134).
static_assert(geometry::class_slots(0) % 4 == 0);
static_assert(geometry::class_slots(1) % 4 == 0);
static_assert(geometry::class_slots(2) % 4 == 0);
static_assert(geometry64::class_slots(0) % 2 == 0);
static_assert(geometry64::class_slots(2) % 2 == 0);

// An internal-node child is a UNIT INDEX, bounded by E rather than by V. With
// matched types it is the same width as a key anyway, which is the whole reason
// the mixed instantiation was dropped (decision A5).
static_assert(sizeof(geometry::child_t) == 4);
static_assert(sizeof(geometry64::child_t) == 8);

// An entry is 2*W, so a node is 128 B with nothing left over, both ways
static_assert(geometry::entry_bytes == 8 && geometry::fanout * 8 == 128);
static_assert(geometry64::entry_bytes == 16 && geometry64::fanout * 16 == 128);

// The THREE MOLT sentinels are DIFFERENT values and must stay that way: a dead
// leaf slot has to lose an equality test, an unused separator has to lose the
// descent's `sep <= key` test, which -1 would win, and a slot a delete erased has
// to be distinguishable from one no key ever occupied, since only the second ends
// a bucket scan. molt_slot_dead is spelled out in molt_graph.hpp because that
// header cannot include graph.hpp, so this is the assert that keeps the two
// spellings in agreement (requirement 134).
static_assert(cugraph::molt_slot_dead<vertex_t> == static_cast<vertex_t>(-1));
static_assert(cugraph::molt_slot_dead<int64_t> == static_cast<int64_t>(-1));
static_assert(cugraph::molt_slot_dead<vertex_t> != cugraph::molt_key_pad<vertex_t>);
static_assert(cugraph::molt_slot_erased<vertex_t> == static_cast<vertex_t>(-2));
static_assert(cugraph::molt_slot_erased<int64_t> == static_cast<int64_t>(-2));
static_assert(cugraph::molt_slot_erased<vertex_t> != cugraph::molt_slot_dead<vertex_t>);
static_assert(cugraph::molt_slot_erased<vertex_t> != cugraph::molt_key_pad<vertex_t>);
// The one test that knows there are two empty values, and both have to fail it.
static_assert(!cugraph::molt_slot_live(cugraph::molt_slot_dead<vertex_t>));
static_assert(!cugraph::molt_slot_live(cugraph::molt_slot_erased<vertex_t>));
static_assert(cugraph::molt_slot_live(vertex_t{0}));
// and the agreement with invalid_vertex_id is asserted in molt_build_test.cu,
// which already includes graph.hpp

// every class is keys and NOTHING else: no mask word, no header
static_assert(geometry::class_slots(0) * sizeof(vertex_t) == geometry::class_bytes(0));
static_assert(geometry::class_slots(1) * sizeof(vertex_t) == geometry::class_bytes(1));
static_assert(geometry::class_slots(2) * sizeof(vertex_t) == geometry::class_bytes(2));
static_assert(geometry64::class_slots(2) * sizeof(int64_t) == geometry64::class_bytes(2));

// ---------------------------------------------------------------------------
// 2. shape_of — classification (S2)
// ---------------------------------------------------------------------------

void test_shape()
{
  std::printf("  shape_of\n");

  struct row {
    edge_t degree;
    unit_t leaves;
    unit_t internal;
    uint32_t height;
    uint32_t size_class;
    char const* why;
  };

  // Boundaries first: every one of these is a place an off-by-one hides. The
  // boundaries MOVED with requirement 134 — capacities are 8/16/32, not 7/15/31 —
  // and the three rows that used to sit one key above a class now sit exactly on
  // one. That is the point of the change rather than a side effect: d=8 keeps a
  // 32 B leaf instead of taking a 64 B one, d=16 keeps 64 B instead of 128 B, and
  // d=32 is ONE leaf at height 1 instead of two leaves under an internal node.
  row const rows[] = {
    {0, 0, 0, 0, 0, "empty vertex allocates nothing"},
    {1, 1, 0, 1, 0, "smallest class that fits"},
    {8, 1, 0, 1, 0, "class 0 full"},
    {9, 1, 0, 1, 1, "class 0 overflows to class 1"},
    {16, 1, 0, 1, 1, "class 1 full"},
    {17, 1, 0, 1, 2, "class 1 overflows to class 2"},
    {32, 1, 0, 1, 2, "class 2 full, STILL HEIGHT 1 -- this is the d=32 win"},
    {33, 2, 1, 2, 2, "one key past a leaf: two leaves need a parent"},
    {512, 16, 1, 2, 2, "32*16, the largest height-2 vertex"},
    {513, 17, 3, 3, 2, "17 leaves need 2 nodes, and 2 nodes need a root"},
    {8192, 256, 17, 3, 2, "32*256, the largest height-3 vertex"},
    {8193, 257, 20, 4, 2, "257 leaves -> 17 -> 2 -> 1"},
  };

  for (auto const& r : rows) {
    auto const s = cugraph::molt_shape_of<vertex_t, edge_t>(r.degree);
    check_eq<unit_t>(s.num_leaves, r.leaves, std::string("leaves, d=") + std::to_string(r.degree) +
                                               " (" + r.why + ")");
    check_eq<unit_t>(s.num_internal, r.internal, "internal, d=" + std::to_string(r.degree));
    check_eq<uint32_t>(s.height, r.height, "height, d=" + std::to_string(r.degree));
    check_eq<uint32_t>(s.size_class, r.size_class, "class, d=" + std::to_string(r.degree));
  }

  // Properties that must hold for every degree, checked by exhaustion over the
  // range where the shape actually changes.
  for (edge_t d = 1; d <= 20000; ++d) {
    auto const s = cugraph::molt_shape_of<vertex_t, edge_t>(d);

    check(s.num_leaves >= 1 && s.height >= 1, "a non-empty vertex owns at least one leaf");

    // capacity covers the degree, and one fewer leaf would not
    auto const slots = (s.num_leaves == 1) ? geometry::class_slots(s.size_class) : geometry::max_slots;
    check(static_cast<uint64_t>(s.num_leaves) * slots >= static_cast<uint64_t>(d),
          "leaves must hold the degree, d=" + std::to_string(d));
    check(static_cast<uint64_t>(s.num_leaves - 1) * slots < static_cast<uint64_t>(d),
          "no leaf may be wholly empty at build, d=" + std::to_string(d));

    // the index must reach every leaf: fanout^(height-1) covers num_leaves, and
    // one level fewer must not
    uint64_t reach = 1;
    for (uint32_t i = 1; i < s.height; ++i) { reach *= geometry::fanout; }
    check(reach >= s.num_leaves, "height must reach every leaf, d=" + std::to_string(d));
    if (s.height > 1) {
      check(reach / geometry::fanout < s.num_leaves,
            "height must not be one level too tall, d=" + std::to_string(d));
    }

    check(s.height <= descriptor::max_height, "height must fit the height field");

    // multi-leaf vertices are class 2 throughout, so the tree code never sees a
    // class (item 33)
    if (s.num_leaves > 1) {
      check_eq<uint32_t>(s.size_class, geometry::multi_leaf_class,
                         "multi-leaf vertex must be class 2, d=" + std::to_string(d));
    }
    // and a single-leaf vertex owns no index
    if (s.height == 1) { check_eq<unit_t>(s.num_internal, 0u, "height 1 owns no internal node"); }
  }

  // Inlining is a runtime switch on the same shape function. Off (above) is
  // today's layout. On stores degree 1, and degree 2 at int32, in lane 1.
  {
    auto const i32_1 = cugraph::molt_shape_of<vertex_t, edge_t>(1, true);
    auto const i32_2 = cugraph::molt_shape_of<vertex_t, edge_t>(2, true);
    auto const i32_3 = cugraph::molt_shape_of<vertex_t, edge_t>(3, true);
    check_eq<unit_t>(i32_1.num_leaves, 0u, "int32 inline: d=1 allocates no leaf");
    check_eq<uint32_t>(i32_1.height, 0u, "int32 inline: d=1 has no height");
    check_eq<unit_t>(i32_2.num_leaves, 0u, "int32 inline: d=2 allocates no leaf");
    check_eq<uint32_t>(i32_2.height, 0u, "int32 inline: d=2 has no height");
    check_eq<unit_t>(i32_3.num_leaves, 1u, "int32 inline: d=3 still owns a class-0 leaf");
    check_eq<uint32_t>(i32_3.size_class, 0u, "int32 inline: d=3 is class 0");

    auto const i64_1 = cugraph::molt_shape_of<int64_t, int64_t>(1, true);
    auto const i64_2 = cugraph::molt_shape_of<int64_t, int64_t>(2, true);
    check_eq<unit_t>(i64_1.num_leaves, 0u, "int64 inline: d=1 allocates no leaf");
    check_eq<unit_t>(i64_2.num_leaves, 1u, "int64 inline: d=2 still owns a class-0 leaf");

    check_eq<uint32_t>(cugraph::molt_inline_cap<int32_t>(), 2u, "int32 packs two keys");
    check_eq<uint32_t>(cugraph::molt_inline_cap<int64_t>(), 1u, "int64 packs one key");

    auto const packed32 = cugraph::molt_pack_inline<int32_t>(7, 9);
    check_eq<int32_t>(cugraph::molt_inline_key<int32_t>(packed32, 0), 7, "int32 inline key 0");
    check_eq<int32_t>(cugraph::molt_inline_key<int32_t>(packed32, 1), 9, "int32 inline key 1");
    auto const packed64 = cugraph::molt_pack_inline<int64_t>(int64_t{1} << 40);
    check_eq<int64_t>(
      cugraph::molt_inline_key<int64_t>(packed64, 0), int64_t{1} << 40, "int64 inline key");
  }

  // int64 keys halve every capacity, so the boundaries move: 4/8/16 slots
  auto const s64_4  = cugraph::molt_shape_of<int64_t, int64_t>(4);
  auto const s64_5  = cugraph::molt_shape_of<int64_t, int64_t>(5);
  auto const s64_16 = cugraph::molt_shape_of<int64_t, int64_t>(16);
  auto const s64_17 = cugraph::molt_shape_of<int64_t, int64_t>(17);
  check_eq<uint32_t>(s64_4.size_class, 0u, "int64: d=4 fills class 0");
  check_eq<uint32_t>(s64_5.size_class, 1u, "int64: d=5 overflows to class 1");
  check_eq<unit_t>(s64_16.num_leaves, 1u, "int64: d=16 is one 16-slot leaf");
  check_eq<uint32_t>(s64_16.height, 1u, "int64: d=16 stays height 1");
  check_eq<unit_t>(s64_17.num_leaves, 2u, "int64: d=17 needs a second leaf");
  check_eq<uint32_t>(s64_17.height, 2u, "int64: two leaves need a parent");

  // NO CAP: the shape of a hub with a trillion edges must be representable, and
  // the height field must hold it. This is the case every 8 B descriptor and
  // every 3-bit height silently got wrong (decision A3).
  {
    auto const trillion = cugraph::molt_shape_of<int64_t, int64_t>(int64_t{1000000000000});
    check_eq<unit_t>(trillion.num_leaves, (unit_t{1000000000000} + 15) / 16,
                     "a trillion-edge vertex needs 62.5 G leaves, which is not a 32-bit count");
    check(trillion.num_leaves > 0xFFFFFFFFull, "and that count must not have been truncated");
    check(trillion.height <= descriptor::max_height,
          "a trillion-edge vertex's height must fit the field");
    check_eq<uint32_t>(trillion.height, 13u, "12 levels of fanout 8 above the leaves, plus the leaf");
  }
}

// ---------------------------------------------------------------------------
// 3. the descriptor, and the two-lane property (S4, decision A4)
// ---------------------------------------------------------------------------

void test_descriptor()
{
  std::printf("  descriptor\n");

  static_assert(sizeof(descriptor) == 16, "the descriptor is two 8 B lanes (decision A3)");
  static_assert(descriptor::root_bits == 32 && descriptor::nb0_bits == 25 &&
                  descriptor::height_bits == 5 && descriptor::size_class_bits == 2,
                "lane 1 is root | nb0 | height | size_class and fills 64 bits exactly");
  static_assert(descriptor::root_shift + descriptor::root_bits == descriptor::nb0_shift);
  static_assert(descriptor::nb0_shift + descriptor::nb0_bits == descriptor::height_shift);
  static_assert(descriptor::max_units == (1ull << 32) - 1);
  static_assert(descriptor::empty_root == (1ull << 32) - 1);
  static_assert(descriptor::max_height == 31);

  // THE ROOT FIELD WAS HALVED ON PURPOSE. It was 57 bits, of which only 32 were
  // reachable: molt_level_t stores a base in 32 bits and both insert and
  // reclaim assert `base + n_blocks * units <= uint32 max`, so bits 32 and up
  // were allocated and never written. They now carry level 0's bucket count,
  // which is what removed the growth row and the dense index array that existed
  // only to remember that one number (molt_partition_range).
  //
  // The pool ceiling therefore drops from a notional 4 EiB to 137 GB. That is
  // not a new limit: molt_level_t already imposed it and the two asserts above
  // already enforced it. The descriptor has merely stopped pretending otherwise.
  static_assert(descriptor::max_pool_bytes == ((1ull << 32) - 1) * 32, "137 GB, the real ceiling");
  static_assert(descriptor::max_pool_bytes / (80ull * 1000 * 1000 * 1000) >= 1,
                "the pool ceiling must still exceed one GPU's memory");

  // nb0 round-trips, and the sentinel is the only value that does not mean
  // itself.
  static_assert(cugraph::molt_nb0_of(cugraph::molt_pack_locator(123, 31, 2, 4567)) == 4567);
  static_assert(cugraph::molt_root(cugraph::molt_pack_locator(123, 31, 2, 4567)) == 123);
  static_assert(cugraph::molt_height(cugraph::molt_pack_locator(123, 31, 2, 4567)) == 31);
  static_assert(cugraph::molt_size_class(cugraph::molt_pack_locator(123, 31, 2, 4567)) == 2);
  static_assert(cugraph::molt_nb0_field(descriptor::max_inline_nb0) ==
                descriptor::max_inline_nb0);
  static_assert(cugraph::molt_nb0_field(descriptor::max_inline_nb0 + 1) ==
                descriptor::nb0_elsewhere);

  // The degree keeps 63 of lane 0's bits, which is every count a SIGNED edge_t
  // can express, and gives bit 63 to the inline tag. A store is still unmasked;
  // the masking is molt_degree_of's, on the read.
  {
    auto const d = cugraph::molt_pack_descriptor(0, 1, 2, 0xFFFFFFFFFFFFFFFFull);
    check_eq<uint64_t>(d.degree, 0xFFFFFFFFFFFFFFFFull, "a store of lane 0 must not mask");
    check_eq<uint64_t>(cugraph::molt_root(d.locator), 0u, "a maximal degree must not touch root");
    check_eq<uint32_t>(cugraph::molt_height(d.locator), 1u, "nor height");
    check_eq<uint32_t>(cugraph::molt_size_class(d.locator), 2u, "nor the class");
  }

  // The inline tag: lane 0's top bit, and the only thing that tells a reader
  // lane 1 holds keys. See the note above molt_degree_of.
  {
    auto const plain = cugraph::molt_pack_descriptor(7, 1, 2, 530);
    check(!cugraph::molt_is_inline_desc(plain), "a block vertex carries no tag");
    check_eq<uint64_t>(cugraph::molt_degree_of(plain), 530u, "and reads its degree back");

    auto tagged   = plain;
    tagged.degree = cugraph::molt_inline_degree(530);
    check(cugraph::molt_is_inline_desc(tagged), "an inline vertex carries the tag");
    check_eq<uint64_t>(cugraph::molt_degree_of(tagged), 530u, "and still reads 530");

    // What delete does: subtract through the tag and it must survive, because
    // the borrow cannot leave bit 62 unless the count underflows.
    cugraph::molt_add_degree(tagged, ~uint64_t{0} + 1ull - 528ull);
    check(cugraph::molt_is_inline_desc(tagged), "a decrement must not clear the tag");
    check_eq<uint64_t>(cugraph::molt_degree_of(tagged), 2u, "and must reach 2");

    cugraph::molt_clear_inline(tagged);
    check(!cugraph::molt_is_inline_desc(tagged), "taking a block clears the tag");
    check_eq<uint64_t>(cugraph::molt_degree_of(tagged), 2u, "without touching the count");
  }

  // round trip, including the extremes of every field
  struct row {
    unit_t root;
    uint32_t height;
    uint32_t size_class;
    uint64_t degree;
  };
  row const rows[] = {
    {0, 0, 0, 0},
    {104, 1, 0, 3},
    {84, 2, 2, 70},
    {100, 3, 2, 530},
    {descriptor::max_units - 1, descriptor::max_height, 3, 0xFFFFFFFFFFFFFFFFull},
    // A trillion-edge hub at a plausible unit index, which is the case that
    // motivated 16 B in the first place. The unit index is now 32 bits, since
    // the top 25 of the old 57 carry level 0's bucket count and were never
    // reachable anyway (molt_level_t stores a base in 32 bits); the degree is
    // untouched and still has a whole lane.
    {1ull << 30, 13, 2, 1000000000000ull},
  };

  for (auto const& r : rows) {
    auto const d = cugraph::molt_pack_descriptor(r.root, r.height, r.size_class, r.degree);
    check_eq<unit_t>(cugraph::molt_root(d.locator), r.root, "root round trip");
    check_eq<uint32_t>(cugraph::molt_height(d.locator), r.height, "height round trip");
    check_eq<uint32_t>(cugraph::molt_size_class(d.locator), r.size_class, "size_class round trip");
    check_eq<uint64_t>(d.degree, r.degree, "degree round trip");
  }

  // No field may bleed into another: set one to all ones and the rest must stay
  // zero. This is what catches a wrong shift far more reliably than a round trip.
  {
    auto const only_root = cugraph::molt_pack_locator(descriptor::max_units, 0, 0);
    check_eq<uint32_t>(cugraph::molt_height(only_root), 0u, "a full root must not touch height");
    check_eq<uint32_t>(cugraph::molt_size_class(only_root), 0u, "nor the class");

    auto const only_height = cugraph::molt_pack_locator(0, descriptor::max_height, 0);
    check_eq<unit_t>(cugraph::molt_root(only_height), 0u, "a full height must not touch root");
    check_eq<uint32_t>(cugraph::molt_size_class(only_height), 0u, "nor the class");

    auto const only_class = cugraph::molt_pack_locator(0, 0, 3);
    check_eq<unit_t>(cugraph::molt_root(only_class), 0u, "a full class must not touch root");
    check_eq<uint32_t>(cugraph::molt_height(only_class), 0u, "nor height");
  }

  // The two-lane property (decision A4). At 16 B it is the two STRUCT MEMBERS
  // rather than two halves of a word, so it needs no reinterpret_cast and no
  // endianness assumption: an inserter's atomicAdd lands on d.degree, a split's
  // store lands on d.locator, and the compiler guarantees they are disjoint.
  {
    auto d            = cugraph::molt_pack_descriptor(100, 3, 2, 530);
    auto const locator = d.locator;

    d.degree += 1;  // what a warp-aggregated atomicAdd does (item 12)
    check_eq<uint64_t>(d.degree, 531u, "a degree add must increment the degree");
    check_eq<uint64_t>(d.locator, locator, "and must leave the locator bit-identical");

    // the converse: a split rewrites the locator, moving root, height and class
    // together in ONE store, and the degree survives untouched
    d.locator = cugraph::molt_pack_locator(200, 4, 2);
    check_eq<uint64_t>(d.degree, 531u, "a split must leave the degree intact");
    check_eq<unit_t>(cugraph::molt_root(d.locator), 200u, "the new root must land");
    check_eq<uint32_t>(cugraph::molt_height(d.locator), 4u, "and the new height with it");

    // the lanes must be independently addressable as 64-bit atomic targets
    check(reinterpret_cast<char*>(&d.locator) - reinterpret_cast<char*>(&d.degree) == 8,
          "the two lanes must be adjacent and 8 B apart");
    check(reinterpret_cast<uintptr_t>(&d) % 8 == 0, "each lane must be 8 B aligned");
  }
}

// ---------------------------------------------------------------------------
// 4. the whole of S2-S4 on the host, against the hand-derived golden vector
// ---------------------------------------------------------------------------

// Host reference for stages S2, S3 and S4. The GPU stages must reproduce this
// exactly; keeping it here in scalar form means a build mismatch can be bisected
// against something readable.
struct molt_host_build_t {
  cugraph::molt_class_layout_t layout{};
  std::vector<cugraph::molt_shape_t> shape{};
  std::vector<unit_t> leaf_unit{};      // class-relative, so comparable only within a class
  std::vector<unit_t> internal_unit{};  // always in the 128 B class
  std::vector<cugraph::molt_descriptor_t> descriptors{};
};

molt_host_build_t host_build(std::vector<edge_t> const& degrees)
{
  molt_host_build_t out;
  auto const num_vertices = degrees.size();

  // S2 — classification, one independent transform per vertex
  out.shape.resize(num_vertices);
  for (size_t v = 0; v < num_vertices; ++v) {
    out.shape[v] = cugraph::molt_shape_of<vertex_t, edge_t>(degrees[v]);
  }

  // S3 — totals, then the per-class unit and chunk counts
  unit_t n128 = 0, nint = 0, n64 = 0, n32 = 0;
  for (auto const& s : out.shape) {
    nint += s.num_internal;
    if (s.height == 0) { continue; }
    if (s.size_class == 2) {
      n128 += s.num_leaves;
    } else if (s.size_class == 1) {
      n64 += 1;
    } else {
      n32 += 1;
    }
  }
  out.layout = cugraph::molt_class_layout<vertex_t, edge_t>(n128, nint, n64, n32);

  // S3 — per-vertex placement, which is four independent exclusive scans. One
  // scan per class plus one for the internal nodes, and no scan feeds another:
  // that is what separate chunk lists buy (decision B2).
  out.leaf_unit.resize(num_vertices);
  out.internal_unit.resize(num_vertices);
  unit_t rank[3] = {0, 0, 0}, rint = 0;
  for (size_t v = 0; v < num_vertices; ++v) {
    auto const& s = out.shape[v];

    out.internal_unit[v] = cugraph::molt_internal_unit<vertex_t, edge_t>(out.layout, rint);
    out.leaf_unit[v]     = (s.height == 0)
                             ? cugraph::molt_descriptor_t::invalid_unit
                             : cugraph::molt_leaf_unit<vertex_t, edge_t>(s.size_class,
                                                                     rank[s.size_class]);

    rint += s.num_internal;
    if (s.height == 0) { continue; }
    rank[s.size_class] += (s.size_class == 2) ? s.num_leaves : 1;
  }

  // S4 — descriptors
  out.descriptors.resize(num_vertices);
  for (size_t v = 0; v < num_vertices; ++v) {
    auto const& s   = out.shape[v];
    auto const root = cugraph::molt_root_unit<vertex_t, edge_t>(
      s.height, out.leaf_unit[v], out.internal_unit[v], s.num_internal);
    out.descriptors[v] = cugraph::molt_pack_descriptor(root, s.height, s.size_class, degrees[v]);
  }

  return out;
}

void test_golden_vector()
{
  std::printf("  golden vector (docs/example/graph_creation)\n");

  //   v0 -> {5, 9, 12}                degree   3
  //   v1 -> {}                        degree   0
  //   v2 -> 70 odd numbers            degree  70
  //   v3 -> 20 even numbers           degree  20
  //   v4 -> 1000..1529                degree 530
  std::vector<edge_t> const degrees{3, 0, 70, 20, 530};
  auto const b = host_build(degrees);

  // shape, from graph_creation step 2
  struct shape_row {
    unit_t leaves, internal;
    uint32_t height, size_class;
  };
  shape_row const want_shape[] = {
    {1, 0, 1, 0},   // v0  leaf only, 3 keys in 8 slots
    {0, 0, 0, 0},   // v1  nothing allocated
    {3, 1, 2, 2},   // v2  3 leaves fit one internal node
    {1, 0, 1, 2},   // v3  leaf only
    {17, 3, 3, 2},  // v4  17 leaves -> 2 internal -> 1 root (was 18 at 31 slots)
  };
  for (size_t v = 0; v < degrees.size(); ++v) {
    auto const name = "v" + std::to_string(v);
    check_eq<unit_t>(b.shape[v].num_leaves, want_shape[v].leaves, name + " leaves");
    check_eq<unit_t>(b.shape[v].num_internal, want_shape[v].internal, name + " internal");
    check_eq<uint32_t>(b.shape[v].height, want_shape[v].height, name + " height");
    check_eq<uint32_t>(b.shape[v].size_class, want_shape[v].size_class, name + " class");
  }

  // node demand, from graph_creation step 3: 21 leaves of 128 B and 4 internal
  // nodes in the 128 B class, nothing in the 64 B class, one block in the 32 B
  // class. Counted in UNITS, since that is what the class layout carries.
  //
  // One leaf fewer than at 31 slots, and 128 B less pool, because v4's 530 keys
  // need ceil(530/32) = 17 leaves rather than ceil(530/31) = 18 (requirement 134).
  check_eq<unit_t>(b.layout.internal_base, 84u, "internal nodes follow 21 leaves: 21*4");
  check_eq<unit_t>(b.layout.units[2], 100u, "128 B class: 84 leaf units + 4 nodes * 4");
  check_eq<unit_t>(b.layout.units[1], 0u, "no vertex has degree 9..16");
  check_eq<unit_t>(b.layout.units[0], 1u, "v0 alone is class 0, one unit");
  check_eq<unit_t>((b.layout.units[2] + b.layout.units[1] + b.layout.units[0]) * 32,
                   3232u,
                   "3232 B of blocks, zero padding");

  // Every class fits in its first chunk, and an empty class allocates none —
  // there is no reserve to inflate this (decision A8).
  check_eq<unit_t>(b.layout.chunks[2], 1u, "100 units is well under one 2 MB chunk");
  check_eq<unit_t>(b.layout.chunks[1], 0u, "an unused class must cost nothing");
  check_eq<unit_t>(b.layout.chunks[0], 1u, "one block still needs one chunk");

  // placement, unit by unit
  check_eq<unit_t>(b.leaf_unit[2], 0u, "v2 leaves at units 0, 4, 8");
  check_eq<unit_t>(b.leaf_unit[3], 12u, "v3 leaf at unit 12");
  check_eq<unit_t>(b.leaf_unit[4], 16u, "v4 leaves at 16..83, leaf k at 16+4k");
  check_eq<unit_t>(b.internal_unit[2], 84u, "v2's internal node");
  check_eq<unit_t>(b.internal_unit[4], 88u, "v4's internal nodes at 88 and 92, root at 96");

  // v0 is the visible consequence of per-class numbering (B2): its 32 B leaf is
  // unit 0 OF THE 32 B CLASS, colliding in value with v2's first 128 B leaf.
  // Unit indices are only comparable within one class, and the class is always
  // known — here from v0's own size_class field.
  check_eq<unit_t>(b.leaf_unit[0], 0u, "v0's 32 B leaf opens its own class at 0");

  // descriptors, from graph_creation step 3. Every 128 B unit index here is
  // unchanged from the 8 B layout: widening the descriptor moved no block,
  // because the pool geometry never depended on the descriptor's field widths.
  struct desc_row {
    unit_t root;
    uint32_t height, size_class;
    uint64_t degree;
  };
  desc_row const want_desc[] = {
    {0, 1, 0, 3},
    {descriptor::empty_root, 0, 0, 0},
    {84, 2, 2, 70},
    {12, 1, 2, 20},
    {96, 3, 2, 530},
  };
  for (size_t v = 0; v < degrees.size(); ++v) {
    auto const d    = b.descriptors[v];
    auto const name = "v" + std::to_string(v);
    check_eq<unit_t>(cugraph::molt_root(d.locator), want_desc[v].root, name + " root");
    check_eq<uint32_t>(cugraph::molt_height(d.locator), want_desc[v].height, name + " height");
    check_eq<uint32_t>(cugraph::molt_size_class(d.locator), want_desc[v].size_class,
                       name + " size_class");
    check_eq<uint64_t>(d.degree, want_desc[v].degree, name + " degree");
  }

  // v4's root is the LAST node it owns, above both of its level-1 nodes. S6
  // depends on this and S8 asserts it, so it is worth stating here too.
  check(cugraph::molt_root(b.descriptors[4].locator) > b.internal_unit[4],
        "the root must sit above the level it was built from");
}

// ---------------------------------------------------------------------------
// 5. layout invariants that must hold for any graph, not just the golden one
// ---------------------------------------------------------------------------

void test_layout_invariants()
{
  std::printf("  layout invariants\n");

  // Alignment is the invariant (item 28): a block's unit index must be a
  // multiple of its own size in units. Separate chunk lists are supposed to
  // deliver that for free — a chunk base is allocator-aligned and a run of equal
  // blocks starting aligned stays aligned — so check it over a spread of shapes
  // rather than trusting the argument (decision B2).
  for (unit_t n128 = 0; n128 < 40; n128 += 7) {
    for (unit_t nint = 0; nint < 40; nint += 5) {
      for (unit_t n64 = 0; n64 < 40; n64 += 3) {
        auto const l = cugraph::molt_class_layout<vertex_t, edge_t>(n128, nint, n64, 11);

        check(l.internal_base % geometry::node_units == 0,
              "every internal node must be 128 B aligned");
        for (uint32_t c = 0; c < geometry::num_size_classes; ++c) {
          check(l.units[c] % geometry::class_units(c) == 0,
                "a class must hold a whole number of its own blocks");
        }

        // no reserve, so each class is exactly the blocks it holds (A8)
        check_eq<unit_t>(l.units[2], 4 * (n128 + nint), "128 B class: leaves then nodes");
        check_eq<unit_t>(l.units[1], 2 * n64, "64 B class");
        check_eq<unit_t>(l.units[0], 11u, "32 B class");
      }
    }
  }

  // The classes are INDEPENDENT, which is the whole reason for three chunk
  // lists (item 31): growing one must move nothing in the others. Under the old
  // single-allocation layout every base below the growing region shifted, and
  // every descriptor pointing into them had to be rewritten — the O(V) update
  // the design exists to avoid (decision A8).
  {
    auto const a = cugraph::molt_class_layout<vertex_t, edge_t>(100, 10, 20, 30);
    auto const b = cugraph::molt_class_layout<vertex_t, edge_t>(100, 10, 9999, 30);

    check_eq<unit_t>(a.units[2], b.units[2], "the 64 B class must not move the 128 B class");
    check_eq<unit_t>(a.units[0], b.units[0], "nor the 32 B class");
    check_eq<unit_t>(a.internal_base, b.internal_base, "nor where the internal nodes start");
  }

  // Chunking: the count is a tight ceiling, an empty class costs nothing, and a
  // block never straddles a chunk boundary (decision A7). The last one is the
  // invariant the shift-and-mask accessor depends on, and it holds by
  // arithmetic — units_per_chunk is a multiple of every class's block size — so
  // it is checked here rather than at run time.
  {
    auto constexpr per_chunk = static_cast<unit_t>(geometry::units_per_chunk);

    for (unit_t n128 : {unit_t{0}, unit_t{1}, per_chunk / 4 - 1, per_chunk / 4, per_chunk}) {
      auto const l = cugraph::molt_class_layout<vertex_t, edge_t>(n128, 0, 0, 0);
      check_eq<unit_t>(l.chunks[2], (l.units[2] + per_chunk - 1) / per_chunk, "tight ceiling");
      check(l.chunks[2] * per_chunk >= l.units[2], "the chunks must hold the units");
      check_eq<unit_t>(l.chunks[1], 0u, "an unused class must allocate nothing");

      // the last block of the class must live entirely inside one chunk
      if (n128 > 0) {
        auto const last = l.units[2] - geometry::class_units(2);
        check_eq<unit_t>(cugraph::molt_chunk_of<vertex_t, edge_t>(last),
                         cugraph::molt_chunk_of<vertex_t, edge_t>(l.units[2] - 1),
                         "a block must not straddle a chunk boundary");
      }
    }

    // (chunk, offset) must reconstruct the unit exactly, on both sides of a
    // boundary and at a unit no 32-bit index could hold
    for (unit_t u : {unit_t{0}, per_chunk - 1, per_chunk, per_chunk + 4, unit_t{1} << 40}) {
      check_eq<unit_t>(cugraph::molt_chunk_of<vertex_t, edge_t>(u) * per_chunk +
                         cugraph::molt_unit_in_chunk<vertex_t, edge_t>(u),
                       u,
                       "chunk and offset must reconstruct the unit");
    }
  }

  // the empty-vertex sentinel must never collide with a real unit
  check(descriptor::empty_root >= descriptor::max_units,
        "the empty root must lie outside every addressable unit");
}

}  // namespace

int main()
{
  std::printf("molt_layout_test\n");

  test_shape();
  test_descriptor();
  test_golden_vector();
  test_layout_invariants();

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
