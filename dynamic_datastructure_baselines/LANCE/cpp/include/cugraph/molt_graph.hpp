/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * MOLT — Masked, Ordered, Latch-free Tree.
 *
 * A per-vertex B*-tree with unordered nodes, size-classed leaves and deferred
 * underflow handling: in the family, not textbook. Every node is one fixed-size
 * block of at most 128 B, leaves carry a liveness mask, and no operation moves
 * an edge that it did not create.
 *
 * Two sections, and the boundary between them is a rule rather than an
 * accident. Everything up to `molt_root_unit` is the LAYOUT: geometry, the
 * descriptor bit field, the per-vertex shape function and the per-class unit
 * arithmetic. None of it touches memory, allocates or launches, so all of it is
 * __host__ __device__ constexpr and every question it answers is answered by
 * tests/structure/molt_layout_test.cu with no GPU and no kernel. Keep it that
 * way: a pointer in that section would cost the whole file its testability.
 *
 * Everything after it is the POOL and the GRAPH — the device view, the owning
 * chunk lists, meta, the non-owning graph view, the owning graph class — all of
 * which own or borrow memory. This split mirrors wt_csr_graph.hpp, which
 * likewise carries leaf_geometry_t and its graph classes in one public header.
 *
 * The pool types sit here rather than in src/structure/detail/ for one reason:
 * molt_graph_t owns the pool, and a public header may not include from src/.
 * This is the same deviation, for the same reason, that put the layout math in
 * a public header instead of detail/molt_layout.cuh (plan A1).
 *
 * Spec: docs/WT-CSR_blueprint_v1/WT-CSR_v1_requirements (item numbers below).
 * Plan: docs/WT-CSR_blueprint_v1/WT-CSR_implementation (stage and decision ids).
 */
#pragma once

#include <cugraph/graph_view.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/host_span.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace cugraph {

/// Which 32 B piece of the pool — not a byte address and not an edge id. A
/// block spans `class_units(c)` consecutive units and is named by its first.
/// (16 B under MOLT_16B_LEAF; see molt_geometry_t::unit_bytes.)
///
/// 64-bit whatever the graph's types, because **units can outnumber edges.** A
/// unit counts blocks, and a 128 B block may hold as little as one live key, so
/// fill decides the ratio: ~0.16 units per edge when full, but 4 when every
/// leaf holds one key. At `edge_t = int32_t` that worst case is ~9e9 units for
/// 2.1e9 edges, past both `int32_t` and `uint32_t` — so typing this `edge_t`
/// would wrap in the decayed state item 49 explicitly permits (decision A3).
///
/// This is the arithmetic type only. The narrower STORED widths, and the pool
/// ceiling they imply, are `molt_pool_limits_t`.
using molt_unit_t = uint64_t;

/// Three leaf *block sizes*: 32, 64 and 128 B (item 31). At namespace scope
/// rather than only inside the geometry because `molt_class_layout_t` is not
/// templated and needs it as an array bound.
///
/// NOTE 2026-10-02: FOUR under MOLT_16B_LEAF, adding a 16 B class BELOW the
/// three. It is below and not above because `class_bytes(c) = unit_bytes << c`
/// makes the ladder ascend with the index, so a smaller class can only be a
/// smaller index and every class above it shifts up by one. Nothing reads a
/// class by its literal number: every leaf-touching site takes the class out
/// of the locator and asks `class_slots(c)` / `class_units(c)`, and the top
/// class is named `multi_leaf_class` rather than 2. The sites that did
/// enumerate the classes by hand are the allocation ones, and they are now
/// loops; see molt_class_layout, molt_build.cuh and molt_insert_impl.cuh.
/// ORIGINAL: inline constexpr uint32_t molt_num_size_classes = 3;
#ifdef MOLT_16B_LEAF
inline constexpr uint32_t molt_num_size_classes = 4;
#else
inline constexpr uint32_t molt_num_size_classes = 3;
#endif

/// Not a fourth block size. The locator's size_class field is 2 bits, so it
/// can hold 0, 1, 2, or 3. 0 / 1 / 2 are the three leaf sizes above. 3 is a
/// flag on that same field:
///
///   After build, a vertex's leaves sit in one consecutive run (the body).
///   Insert that does not fit the last leaf hangs a second tree (overflow)
///   off root slot 14. Body is not rewritten. Overflow mins are a real
///   partition: lookup that misses the body descends that tree.
///
///   class == 3 means: slots 14/15 of the root are reserved. Leaves are
///   still 128 B (class 2). There is no 256 B class.
///
/// NOTE 2026-10-02: written as `molt_num_size_classes` rather than the literal
/// 3, so it is always the first code the ladder does not use. Under
/// MOLT_16B_LEAF that is 4, which needs the third size_class bit; see
/// molt_descriptor_t::size_class_bits.
/// ORIGINAL: inline constexpr uint32_t molt_overflow_size_class = 3;
inline constexpr uint32_t molt_overflow_size_class = molt_num_size_classes;

/// When the flag above is set, the last two root slots are not body separators.
/// Descent of the body skips both.
///   keys[15] / child[15] = pack(body_n, ov_height) / body leaf base
///   keys[14] / child[14] = overflow min           / overflow root
inline constexpr uint32_t molt_overflow_body_slot_back = 1;
inline constexpr uint32_t molt_overflow_run_slot_back  = 2;

template <typename vertex_t>
__host__ __device__ constexpr vertex_t molt_pack_body_meta(uint32_t body_n, uint32_t ov_height)
{
  return static_cast<vertex_t>(body_n | (ov_height << 24));
}

template <typename vertex_t>
__host__ __device__ constexpr uint32_t molt_unpack_body_n(vertex_t meta)
{
  return static_cast<uint32_t>(meta) & 0x00ffffffu;
}

template <typename vertex_t>
__host__ __device__ constexpr uint32_t molt_unpack_ov_height(vertex_t meta)
{
  return static_cast<uint32_t>(meta) >> 24;
}

/**
 * @brief Block geometry: two node kinds, three size classes, one 32 B unit.
 *
 * A leaf is @p class_slots keys and nothing else, filling a 32, 64 or 128 B
 * block exactly. An internal node is always 128 B whatever its entry count
 * (item 3), because right-sizing it would put a size lookup on the dependent
 * probe path of every operation (item 4).
 *
 * There used to be a mask word at the end of every leaf, one bit per slot, and
 * reclaiming it as a key slot is requirement 134. It bought three things:
 *
 *  - **A key per block.** Capacities go 7/15/31 to 8/16/32, which are the
 *    numbers that matter because a degree lands just above a boundary far more
 *    often than chance suggests: a degree-16 vertex needed a 128 B class-2 leaf
 *    to hold 16 keys and now fits 64 B, and a degree-32 vertex needed TWO leaves
 *    and an internal node above them and now fits one leaf at height 1. The
 *    profile put MOLT's lookup deficit against CSR almost exactly at its excess
 *    sector traffic, so a class that halves is a deficit that halves.
 *
 *  - **A dependent load off the probe.** `leaf_mask` called `at()` separately
 *    from `leaf_keys`, so reading it re-ran the whole `chunk_bases` indirection;
 *    12.1-12.5% of warp stall cycles on the height >= 2 families, and the
 *    live-mask line profiled at 48 stall samples per instruction, the worst
 *    ratio in the kernel.
 *
 *  - **The 32-slot case for free.** 8, 16 and 32 are all multiples of the four
 *    keys in a 16 B chunk, so a vectorized probe never over-reads past the last
 *    slot and needs no tail mask at all. The old 7/15/31 did, which is why the
 *    scan used to AND against `partial_mask(slots)`.
 *
 * Liveness moves to the padding contract in exchange: dead slots hold
 * `molt_key_pad` = numeric_limits<vertex_t>::max(), which is not a vertex id, and
 * the live slots are a dense prefix because erase is swap-with-last
 * (requirement 132). So a leaf's live count is the index of its first pad slot,
 * `molt_leaf_live` computes it, and at height 1 it is simply the degree.
 *
 * Size classes apply to single-leaf vertices only (item 33). Any vertex needing
 * a second leaf uses 128 B leaves throughout, so the stride inside a vertex is
 * uniform and the tree code never sees a class.
 *
 * An internal node entry is a key plus a child, and the two are bounded by
 * different things: a key is a vertex id, bounded by V, while a child is a 32 B
 * unit index, and unit count grows with E. MOLT supports MATCHED types only —
 * (v32,e32) and (v64,e64) — so both are W bytes wide and the distinction costs
 * nothing (decision A5). The mixed (v32,e64) case is the one where it would
 * have: a 4+8 entry divides 128 ten times with 8 B left over, and since a
 * fanout must be a power of two it would drop to 8 and waste 32 B in every
 * internal node. It is dropped, not paid for.
 *
 *                 (v32,e32)          (v64,e64)
 *   class 0        32 B,  8           32 B,  4    slots
 *   class 1        64 B, 16           64 B,  8    slots
 *   class 2       128 B, 32          128 B, 16    slots
 *   entry          4+4 = 8 B          8+8 = 16 B
 *   fanout = 64/W    16                  8
 *   node use       128/128 B          128/128 B   no padding either way
 *
 * NOTE 2026-10-02: under MOLT_16B_LEAF the ladder gains a 16 B class at the
 * bottom and every class above it shifts up one index, so the table reads
 *
 *                 (v32,e32)          (v64,e64)
 *   class 0        16 B,  4           16 B,  2    slots
 *   class 1        32 B,  8           32 B,  4    slots
 *   class 2        64 B, 16           64 B,  8    slots
 *   class 3       128 B, 32          128 B, 16    slots
 *
 * The bottom row is unchanged, which is the whole reason nothing outside the
 * allocation path moves: `max_slots` is still 32 at int32, an internal node is
 * still 128 B, and one lane per slot still fits a warp.
 *
 * WHO MAY TAKE THE 16 B CLASS. Only a run with partitioning on, and that is a
 * runtime condition on a compile-time ladder: see molt_shape_of, which starts
 * its search at class 1 when `partition` is false. With the option on and
 * partitioning off, class 0 exists and is never allocated, which costs one
 * empty entry in each per-class array and nothing else.
 */

template <typename vertex_t, typename edge_t>
struct molt_geometry_t {
  using mask_t = std::make_unsigned_t<vertex_t>;

  /// a child entry as STORED in an internal node: a unit index, W bytes wide
  using child_t = std::make_unsigned_t<edge_t>;

  // NOTE 2026-10-02: 16 under MOLT_16B_LEAF. `class_units(c) = 1 << c` cannot
  // express half a unit, so a 16 B block is simply unaddressable by the pool
  // while the unit is 32 B. Halving the unit instead of special-casing the
  // class keeps both class formulas verbatim and turns the ladder into
  // 16/32/64/128 with class_units 1/2/4/8. The knock-ons are chunk_shift and
  // node_units below, and a 32-bit unit index that now reaches 64 GiB of pool
  // instead of 128 GiB. ORIGINAL: static constexpr size_t unit_bytes = 32;
#ifdef MOLT_16B_LEAF
  static constexpr size_t unit_bytes = 16;   // allocation unit, and the transfer sector
#else
  static constexpr size_t unit_bytes = 32;   // allocation unit, and the transfer sector
#endif
  static constexpr size_t node_bytes = 128;  // an internal node, always (item 3)

  static constexpr size_t words_per_unit   = unit_bytes / sizeof(vertex_t);
  static constexpr size_t num_size_classes = molt_num_size_classes;

  // the class a multi-leaf vertex uses for every one of its leaves (item 33)
  static constexpr uint32_t multi_leaf_class = num_size_classes - 1;

  // __host__ __device__ explicitly: these are called from device code and from
  // constexpr host context alike, and leaving them host-only would make the
  // whole header depend on --expt-relaxed-constexpr
  __host__ __device__ static constexpr size_t class_bytes(uint32_t c) { return unit_bytes << c; }
  __host__ __device__ static constexpr size_t class_units(uint32_t c) { return size_t{1} << c; }

  // The whole block is keys: the mask word is gone (requirement 134).
  __host__ __device__ static constexpr size_t class_slots(uint32_t c)
  {
    return class_bytes(c) / sizeof(vertex_t);
  }

  static constexpr size_t max_slots  = class_slots(multi_leaf_class);
  static constexpr size_t node_units = node_bytes / unit_bytes;

  // No claim bit. It was bit `max_slots` of the mask word, reserved as a split
  // latch for an in-place concurrent split (items 45c, 72, decision A6), and
  // nothing ever set it: insert is bulk plan/place/publish, which emits one
  // record per vertex, and a leaf belongs to exactly one vertex, so no two
  // threads in a batch ever mutate the same block and there is nothing for an
  // atomicOr to arbitrate. Reclaiming it forecloses a concurrent in-place split
  // path; the batch pipeline replaced that design.

  // A chunk is one 2 MB allocation belonging to exactly one class (item 31,
  // decision A7). 2 MB / 32 B is exactly 2^16 units, so a unit index splits into
  // (chunk, offset) by shift and mask rather than by division.
  static constexpr size_t chunk_bytes     = size_t{2} << 20;
  static constexpr size_t units_per_chunk = chunk_bytes / unit_bytes;
  // NOTE 2026-10-02: 17 under MOLT_16B_LEAF, since halving the unit doubles
  // the units in a chunk. The static_assert below is what pins the two
  // together. ORIGINAL: static constexpr int chunk_shift = 16;
#ifdef MOLT_16B_LEAF
  static constexpr int chunk_shift        = 17;
#else
  static constexpr int chunk_shift        = 16;
#endif
  static constexpr molt_unit_t chunk_mask = units_per_chunk - 1;

  static_assert(units_per_chunk == (size_t{1} << chunk_shift),
                "the shift and the chunk size must describe the same number");
  // A block never straddles a chunk boundary, and this is the whole proof: the
  // cursor only ever advances by a whole block, and the largest block is
  // node_units, which divides units_per_chunk. No runtime check needed (A7).
  static_assert(units_per_chunk % node_units == 0,
                "a chunk must be a whole number of largest-class blocks");

  // (min_key, child) entries per internal node, both W bytes, so the node is
  // exactly 128 B for either instantiation with no padding (decision A5)
  static constexpr size_t entry_bytes = sizeof(vertex_t) + sizeof(child_t);
  static constexpr size_t fanout      = node_bytes / entry_bytes;

  // MATCHED types only. This is the assert that stops a stale (v32,e64)
  // instantiation from silently building a node with the wrong fanout.
  static_assert(sizeof(edge_t) == sizeof(vertex_t),
                "MOLT supports matched types only: (int32,int32) or (int64,int64)");

  static_assert(unit_bytes % sizeof(vertex_t) == 0, "a unit must be a whole number of keys");
  // NOTE 2026-10-02: was `node_bytes / unit_bytes == 4`, which is 8 once the
  // unit is 16 B. The four was never the point. What the build and the
  // allocator actually rely on is that an internal node is exactly one block
  // of the largest class, so that `node_units` and `class_units(multi_leaf_class)`
  // can be used interchangeably when carving the top class into leaves then
  // nodes. That is the invariant, and it holds either way: 4 == 4 with a 32 B
  // unit and 8 == 8 with a 16 B one.
  // ORIGINAL: static_assert(node_bytes / unit_bytes == 4, "an internal node must be four units");
  static_assert(node_bytes % unit_bytes == 0, "an internal node must be a whole number of units");
  static_assert(node_units == class_units(multi_leaf_class),
                "an internal node must be exactly one block of the largest class");
  // A leaf is now nothing but keys, so the block must divide exactly.
  static_assert(class_slots(multi_leaf_class) * sizeof(vertex_t) == class_bytes(multi_leaf_class),
                "a leaf must be a whole number of keys with no header (requirement 134)");
  // What lets the vectorized probe over-read nothing: every class is a whole
  // number of 16 B chunks, so the last chunk ends exactly on the last slot and
  // no tail mask is needed (requirement 134).
  static_assert(class_slots(0) % (sizeof(uint4) / sizeof(vertex_t)) == 0,
                "every size class must be a whole number of 16 B chunks");
  static_assert(max_slots <= 32,
                "one lane per slot: a leaf must not exceed a warp (requirement 134)");
  static_assert(fanout >= 2, "fanout below 2 cannot build a tree");
  static_assert((fanout & (fanout - 1)) == 0,
                "fanout must be a power of two: the level math indexes by shift (decision A5)");
  static_assert(fanout * entry_bytes == node_bytes, "an internal node must fill 128 B exactly");
};

/**
 * @brief Fill value for an unused SEPARATOR slot in an internal node.
 *
 * Sibling of invalid_vertex_id<vertex_t>::value (graph.hpp), and deliberately
 * the opposite value. A dead KEY slot in a leaf takes invalid_vertex_id, which
 * is -1 for a signed vertex_t and is correct there. An unused separator slot
 * cannot: the descent selects the largest separator `<= key` (decision A5 (8)),
 * and -1 compares below every key, so a pad slot would win the argmax and send
 * the reader to a child that does not exist.
 *
 * max() makes `k <= key` false for a pad slot on its own, which removes the
 * per-lane sentinel guard from the hottest predicate in the structure rather
 * than merely tidying it. A sentinel should be a value the ordinary comparison
 * already handles, never a special case the reader carries (A5 (7)).
 *
 * Consolidation: none, ever. Both sentinels live in MOLT at once with opposite
 * comparison properties, and changing what invalid_vertex_id means is ruled out
 * unconditionally (implementation_style 0.7, 11.5).
 */
template <typename vertex_t>
inline constexpr vertex_t molt_key_pad = std::numeric_limits<vertex_t>::max();

/**
 * @brief Fill value for a dead KEY slot in a leaf. NOT molt_key_pad.
 *
 * The same value as invalid_vertex_id<vertex_t>::value, spelled out here because
 * molt_graph.hpp cannot include graph.hpp, and named separately because the two
 * MOLT sentinels are easy to confuse and expensive to confuse: this one is -1 for
 * a signed vertex_t while molt_key_pad is max(). That is deliberate, and the
 * comment above molt_key_pad explains why — a separator pad has to lose the
 * descent's `sep <= key` test, so it must be max(), and a leaf slot has no such
 * test to lose.
 *
 * Requirement 134 made this load-bearing rather than defensive. With the mask
 * word gone it is the ONLY thing that marks a slot dead, so every leaf writer
 * stores it and every leaf reader tests for it. The one consequence is that a
 * lookup for this exact value must answer false before reaching a leaf, which
 * molt_lookup and molt_lookup_thread do on entry; it is not a vertex id, so false
 * is also the true answer.
 */
template <typename vertex_t>
inline constexpr vertex_t molt_slot_dead =
  std::is_signed_v<vertex_t> ? static_cast<vertex_t>(-1) : std::numeric_limits<vertex_t>::max();

/**
 * @brief Fill value for a slot a key was ERASED from. NOT molt_slot_dead.
 *
 * THE PARTITIONED PATH ONLY, and it exists for the probe's stop rule alone.
 *
 * A bucket scan concludes "absent" when it reaches a slot no key has ever
 * occupied, because placement claims the lowest free slot, so an untouched slot
 * proves the bucket was never full and therefore that nothing was ever displaced
 * past it. One sentinel made that proof false the moment delete ran: a hole
 * punched in a full bucket read exactly like an untouched slot, and every key
 * displaced past it became unreachable.
 *
 * So the two states are separated. molt_slot_dead still means NEVER OCCUPIED and
 * still ends the scan. This one means OCCUPIED ONCE, NOW EMPTY and does not,
 * because it says nothing about whether the bucket was full when some other key
 * hashed here.
 *
 * BOTH ARE EMPTY TO EVERY OTHER READER. Neither is a live key, so both lose
 * molt_slot_live, and both are claimable by a later insert: molt_claim_in_level
 * takes whichever it finds, so erased capacity comes back without a pass to
 * reclaim it. The difference is the stop rule and nothing else.
 *
 * WHAT THIS REPLACED. molt_overflow_displaced was a sticky per-bucket bit that
 * placement set when it cascaded a key past a full bucket, so the reader could
 * be told "do not conclude here" after a delete had destroyed the fullness
 * argument. A distinct erased value restores the argument itself, which is why
 * the bit is gone: a last slot holding molt_slot_dead still proves the bucket
 * was never full, delete or no delete.
 *
 * The value is -2 for a signed vertex_t, one below molt_slot_dead, and
 * max() - 1 otherwise. Like the other two it is not a vertex id, so a lookup
 * for it must answer false before reaching a bucket, which molt_lookup and
 * molt_lookup_thread do on entry.
 */
template <typename vertex_t>
inline constexpr vertex_t molt_slot_erased =
  std::is_signed_v<vertex_t> ? static_cast<vertex_t>(-2)
                             : static_cast<vertex_t>(std::numeric_limits<vertex_t>::max() - 1);

/// Does slot value @p k hold a real key? Neither empty state does, and this is
/// the one place that knows there are two of them.
template <typename vertex_t>
__host__ __device__ constexpr bool molt_slot_live(vertex_t k)
{
  return (k != molt_slot_dead<vertex_t>) && (k != molt_slot_erased<vertex_t>);
}

/// Can a placement claim slot value @p k? The complement of molt_slot_live over
/// the values a bucket slot can hold, named separately because the claim is a
/// CAS against the value it read and the two callers read differently.
template <typename vertex_t>
__host__ __device__ constexpr bool molt_slot_claimable(vertex_t k)
{
  return !molt_slot_live<vertex_t>(k);
}

/**
 * @brief Mask word for a block holding @p num_live keys packed from slot 0.
 *
 * Sibling of packed_bool_partial_mask() (packed_bool_utils.hpp), which is
 * hardwired to uint32_t. MOLT's mask word is molt_geometry_t::mask_t — uint32_t
 * for a 32-bit vertex_t and uint64_t for a 64-bit one — so the widths differ by
 * instantiation and the packed_bool form cannot be called for the wide case.
 *
 * Consolidation: give the packed_bool helpers a word-type template parameter
 * defaulted to uint32_t, which leaves every existing instantiation identical.
 * Not taken yet — see implementation_style 0.6 and 11.1.
 *
 * @p num_live must be at most the number of bits in mask_t. A shift by the full
 * word width would be undefined, and the 32-slot class reaches exactly that, so
 * callers holding a possibly-full leaf must use molt_mask_all_slots instead.
 */
template <typename mask_t>
__host__ __device__ constexpr mask_t molt_mask_partial_mask(size_t num_live)
{
  return static_cast<mask_t>((mask_t{1} << num_live) - 1);
}

/**
 * @brief molt_mask_partial_mask that is also correct for a FULL word.
 *
 * Requirement 134 made the largest class 32 slots wide for a 32-bit vertex_t,
 * which is exactly the width of mask_t, and `1 << 32` is undefined. Every ballot
 * over a full leaf goes through here.
 */
template <typename mask_t>
__host__ __device__ constexpr mask_t molt_mask_all_slots(size_t num_slots)
{
  return (num_slots >= sizeof(mask_t) * 8) ? static_cast<mask_t>(~mask_t{0})
                                           : molt_mask_partial_mask<mask_t>(num_slots);
}

// molt_live_count, molt_live_span and molt_first_free_slot are GONE with the mask
// word they read (requirement 134). All three answered the same question once the
// live slots became a dense prefix — where does the prefix end — and that answer
// now comes from the keys themselves, as the index of the first slot holding
// molt_key_pad. molt_leaf_live in molt_probe.cuh computes it, and at height 1 the
// caller skips even that because the leaf's live count is the vertex's degree.


/**
 * @brief The 16 B descriptor, one per vertex, two 8 B lanes, and NO CAP ANYWHERE.
 *
 *   lane 0   degree      64 b   an edge count. A whole word to itself: no mask,
 *                               no shift, nothing else in it
 *
 *   lane 1   root        57 b   bits  0-56, a 32 B unit index
 *            height       5 b   bits 57-61, 0 empty, 1 root-is-leaf, max 31
 *            size_class   2 b   bits 62-63, single-leaf vertices only (item 33)
 *
 * Every earlier layout of this descriptor was 8 B and every one of them capped
 * something. It cannot be otherwise: a degree needs edge_t's range because a
 * multigraph vertex's degree is bounded by E and not by V, a unit index needs
 * enough bits to cover the pool, and the two together plus 5 bits of flags do
 * not fit in 64 no matter how they are ordered — 31 + 29 + 5 is already 65 for
 * the SMALLEST instantiation. 8 B was never a layout problem, it was an
 * arithmetic impossibility, and the versions that appeared to fit were paying
 * for it with a silent ceiling (decision A3).
 *
 * At 16 B nothing is capped, and that is a statement about the field widths
 * rather than a hope about graph sizes:
 *
 *   degree     a full 64-bit word, so it holds any count edge_t can express
 *   root       57 bits of unit index, so root * 32 B spans 4 EiB — the 64-bit
 *              address space less the two bits the shape costs
 *   height     5 bits, and the widest tree the 57-bit pool can hold is 20
 *              levels: 2^55 leaves at fanout 8. So the field cannot overflow
 *              before the pool does, which is what makes the pair consistent
 *
 * The 3-bit height of every earlier draft was itself a cap, and a tighter one
 * than the pool: 7 levels at fanout 8 covers 8^6 * 31 = 8.1 M edges on one
 * vertex, so a trillion-edge graph's hubs would have overflowed the field long
 * before the pool filled. Two bits move from root to height to remove it, and
 * 4 EiB against 16 EiB is not a trade worth arguing about.
 *
 * The limits that remain are edge_t's range and the machine's address space —
 * the same two limits CSR has, which is the bar.
 *
 * The two-lane property (decision A4) survives at 64-bit granularity, and it
 * gets strictly better rather than worse:
 *
 *   degree maintenance   atomicAdd on lane 0 (item 12, warp-aggregated). The
 *                        lane holds nothing else, so there is no carry to fear
 *                        and no field to preserve — previously the degree
 *                        shared its 32-bit word with height and size_class
 *   split / promotion    one 64-bit store to lane 1, which moves root, height
 *                        and size_class TOGETHER. They always change together,
 *                        because they all describe where the vertex now lives
 *
 * That last point is why the flags belong with the root and not with the
 * degree: a reader that loads lane 1 sees one atomic, self-consistent answer to
 * "where is this vertex and what shape is it", and a writer changes the shape
 * with a single store rather than a read-modify-write.
 *
 * `pack_tier` (item 71) is gone and is not needed. It existed so that a
 * height-1 vertex could record its packing tier, having no parent to hold it —
 * but item 73's tiers land one-to-one on the three block sizes, so within a
 * packed instantiation (item 79, a template parameter, not a runtime branch)
 * `size_class` already IS the tier.
 */
struct molt_descriptor_t {
  // THE ROOT FIELD IS SPLIT, and the 25 bits above the unit index were dead.
  // A unit index can never exceed 2^32-1: molt_level_t stores a base in 32 bits
  // and both molt_insert_partition.cuh and molt_reclaim.cuh assert
  // `base + n_blocks * units <= numeric_limits<uint32_t>::max()`. So bits 32
  // through 56 of lane 1 were allocated and never written.
  //
  // WHAT THEY NOW HOLD IS LEVEL 0'S BUCKET COUNT, and that removes a whole
  // mechanism. `nb0` was previously recomputed as `ceil(degree / load)` on
  // every read, which is only correct while the degree does not move. Delete
  // lowers it, so a hub built at 3000 keys and erased down to 2000 recomputed
  // 72 buckets where the build had placed keys across 108, and every probe
  // then looked in the wrong bucket. The fix was to write a 32 B growth row for
  // a vertex that had not grown, purely to remember one number, plus a dense
  // 4 B-per-vertex index to find that row. Both are now unnecessary.
  //
  // NOT LANE 0, which is where it would sit more naturally. Delete decrements
  // the degree with a raw 64-bit atomicAdd of a two's-complement negative
  // (molt_delete.cuh), so any field packed above the degree would be corrupted
  // by the borrow. Lane 1 is only ever written whole, through
  // molt_publish_descriptor or a locator repack, so it is safe.
  // NOTE 2026-10-02: under MOLT_16B_LEAF the class field needs a third bit,
  // because the ladder is four codes and molt_overflow_size_class is a fifth.
  // Lane 1 is exactly full — the static_assert below says so — so the bit has
  // to come out of another field, and nb0 is the only one with slack: the
  // comment under nb0_mask puts 25 bits at 33 M buckets, which is 939 M keys
  // in a single vertex at int32, so 24 bits still reaches 470 M and the side
  // table stays empty on any graph anyone will build.
  // ORIGINAL: nb0_bits = 25, size_class_bits = 2.
  static constexpr int root_bits       = 32;
#ifdef MOLT_16B_LEAF
  static constexpr int nb0_bits        = 24;
  static constexpr int height_bits     = 5;
  static constexpr int size_class_bits = 3;
#else
  static constexpr int nb0_bits        = 25;
  static constexpr int height_bits     = 5;
  static constexpr int size_class_bits = 2;
#endif

  static constexpr int root_shift       = 0;
  static constexpr int nb0_shift        = root_shift + root_bits;
  static constexpr int height_shift     = nb0_shift + nb0_bits;
  static constexpr int size_class_shift = height_shift + height_bits;

  static constexpr uint64_t nb0_mask = (uint64_t{1} << nb0_bits) - 1;

  // A COUNT TOO LARGE FOR THE FIELD LIVES ELSEWHERE, and the all-ones value
  // says so. 25 bits reaches 33,554,430 buckets, which is 939,524,040 keys in
  // one vertex at int32 and 469,762,020 at int64, so the side table is empty on
  // any graph anyone will build. Reserving the value rather than widening the
  // field keeps the read to a compare that almost never takes its branch.
  static constexpr molt_unit_t nb0_elsewhere = static_cast<molt_unit_t>(nb0_mask);
  static constexpr molt_unit_t max_inline_nb0 =
    static_cast<molt_unit_t>(nb0_mask - 1);

  static_assert(size_class_shift + size_class_bits == 64,
                "root, height and size_class must fill lane 1 exactly (decision A4)");

  static constexpr uint64_t root_mask       = (uint64_t{1} << root_bits) - 1;
  static constexpr uint64_t height_mask     = (uint64_t{1} << height_bits) - 1;
  static constexpr uint64_t size_class_mask = (uint64_t{1} << size_class_bits) - 1;

  // NOTE 2026-10-02: the field must hold every ladder code AND the overflow
  // flag that sits one past the top of the ladder. This is the assert that
  // fails first if a class is ever added without widening the field.
  static_assert(molt_overflow_size_class <= size_class_mask,
                "the size_class field must hold every class plus the overflow code");

  // The all-ones root is the empty-vertex sentinel (item 18). It is never a real
  // unit, which is why max_units is that value rather than one past it: a pool of
  // max_units blocks uses indices 0 .. max_units-1 and never collides.
  static constexpr molt_unit_t empty_root   = root_mask;
  static constexpr molt_unit_t invalid_unit = root_mask;
  static constexpr molt_unit_t max_units    = root_mask;
  static constexpr uint32_t max_height      = static_cast<uint32_t>(height_mask);

  // 4 EiB. This is not a budget, it is the address space less the two bits the
  // shape costs; there is nothing to check at build time (decision A3).
  //
  // NOTE 2026-10-02: the unit halves under MOLT_16B_LEAF and so does this, to
  // 64 GiB. Written as a literal rather than as geometry::unit_bytes because
  // molt_descriptor_t is not templated and cannot reach the geometry; the
  // static_assert in molt_pool_limits_t is the one that holds the two
  // together for real. ORIGINAL: max_units * 32.
#ifdef MOLT_16B_LEAF
  static constexpr uint64_t max_pool_bytes = max_units * 16;
#else
  static constexpr uint64_t max_pool_bytes = max_units * 32;
#endif

  // The tallest tree the pool above can hold, at the smallest fanout any
  // instantiation uses (8). height_bits must exceed this or the field, not the
  // pool, becomes the binding limit — which is what happened at 3 bits.
  static constexpr uint32_t max_height_needed = 20;
  static_assert(max_height_needed < (uint32_t{1} << height_bits),
                "height must not overflow before the pool does (decision A3)");

  // ONE BIT SHARES LANE 0 WITH THE DEGREE, and only one. An earlier draft spent
  // the dead high bits on truncated sector boundaries and it was removed,
  // because every reader of a degree then had to mask-and-select to avoid
  // seeing the payload as a count, which put two instructions on the hottest
  // load in the structure to buy a hint that only reached height 1. Every
  // read-path flag that replaced it is graph-global and lives in the device
  // view, which is passed by value and therefore free (molt_device_view_t).
  //
  // The exception is inline_bit, and it earns its place because NOTHING ELSE
  // CAN HOLD IT. See the note above molt_descriptor_t::inline_bit.
  static constexpr uint64_t inline_bit  = uint64_t{1} << 63;
  static constexpr uint64_t degree_mask = ~inline_bit;

  uint64_t degree;   // lane 0 — the count, plus inline_bit at the top
  uint64_t locator;  // lane 1 — root, height, size_class: where it lives
};

static_assert(sizeof(molt_descriptor_t) == 16, "the descriptor is two 8 B lanes");
static_assert(alignof(molt_descriptor_t) == 8, "each lane must be independently atomic");

/**
 * @brief INLINE VERTICES, AND HOW EVERY READER KNOWS IT IS LOOKING AT ONE.
 *
 * A vertex whose whole neighbour list fits in lane 1 owns no block at all: the
 * keys ARE the locator, two of them at int32 and one at int64. That is the
 * point of `inline_low_degree` — on a real graph most vertices have one or two
 * neighbours, and giving each of them a 32 B block costs more memory than the
 * neighbours do and puts a dependent load in front of every read of them.
 *
 * So lane 1 has two incompatible meanings and a reader must pick the right one
 * BEFORE it decodes a single bit. That is the whole difficulty, because the
 * obvious places to record which meaning applies are all unusable:
 *
 *   - `size_class` cannot say it. All four of its values are taken: 0, 1 and 2
 *     are the block classes and 3 is molt_overflow_size_class. (Under
 *     MOLT_16B_LEAF the field is three bits and 0..3 are the classes with 4
 *     the overflow code, so the argument is unchanged: widening the field for
 *     a class leaves no value spare for a meaning.)
 *   - No field of lane 1 can say it, whatever its width. For an inline vertex
 *     every bit of lane 1 is key data, so writing a marker into `root`, `nb0`,
 *     `height` or `size_class` would corrupt a neighbour id, and reading one
 *     back just returns key bits.
 *   - The DEGREE alone cannot say it, and this was tried. `degree <= cap` is
 *     true at build and false ever after, because delete lowers the degree
 *     without moving keys: a vertex built with a real block and erased down to
 *     two neighbours then reads as inline and its root-unit bits get decoded as
 *     neighbour ids. Measured as the probe missing both survivors of 147 such
 *     vertices in molt_pagerank_test.
 *   - The HEIGHT alone cannot say it either, and this was also tried. `height`
 *     is bits 57-61 of lane 1, which for an inline vertex are bits 25-29 of key
 *     1. Below 2^25 vertices those are always zero and the test looks correct;
 *     at scale 26 a real neighbour id sets them, the genuine inline vertex
 *     reports a height, and the reader takes key 0 for a unit index and reads
 *     outside the pool entirely.
 *
 * WHICH LEAVES LANE 0. The degree is stored in a uint64 but is bounded by
 * `edge_t`, which is signed in every instantiation, so a valid degree never
 * reaches 2^63 and bit 63 is dead in both. It survives delete's decrement
 * because that is an atomicAdd of a two's-complement negative over the whole
 * 64-bit lane, and a subtraction only borrows out of bit 62 if the degree
 * underflows, which is already a bug. And it costs one `and` on a value that is
 * in a register anyway, because every read of a degree already comes through
 * molt_degree_of.
 *
 * THE OBLIGATION THIS CREATES is the only thing to be careful about, and it is
 * symmetric: every path that packs a vertex into lane 1 sets the bit, and every
 * path that gives a vertex a block clears it. Those paths are molt_fill_leaves
 * at build, molt_apply_inline and molt_insert_inline on the way in,
 * molt_delete_run on the way down, and molt_reclaim_small_kernel, which is the
 * one place a vertex moves from a block back to inline.
 */
__host__ __device__ inline uint64_t molt_degree_of(molt_descriptor_t const& d)
{
  return d.degree & molt_descriptor_t::degree_mask;
}

/// Is lane 1 keys rather than a locator? The graph-level `inline_low_degree`
/// flag is NOT consulted here: a graph built without it never sets the bit, so
/// this answers false on its own, and a caller holding only a descriptor can
/// still ask.
__host__ __device__ inline bool molt_is_inline_desc(molt_descriptor_t const& d)
{
  return (d.degree & molt_descriptor_t::inline_bit) != 0;
}

/// Lane 0 for a vertex whose keys live in lane 1.
__host__ __device__ inline uint64_t molt_inline_degree(uint64_t n)
{
  return n | molt_descriptor_t::inline_bit;
}

/// Preserves the tag, which is why delete may subtract through it: the bit sits
/// above every borrow a non-underflowing count can produce.
__host__ __device__ inline void molt_add_degree(molt_descriptor_t& d, uint64_t n)
{
  d.degree += n;
}

/// The vertex now owns a block, so lane 1 is a locator again.
__host__ __device__ inline void molt_clear_inline(molt_descriptor_t& d)
{
  d.degree &= molt_descriptor_t::degree_mask;
}

/**
 * @brief A key as the value the ORDER of a leaf is defined by: unsigned.
 *
 * The one line that lets an ordered leaf need no new storage, no live count and
 * no second sentinel, so it is worth being explicit about why.
 *
 * A leaf's dead slots hold `molt_slot_dead`, which is -1 for a signed vertex_t
 * (see that constant for why it cannot be max()). Sorted by SIGNED compare, -1
 * lands at the front and interleaves with real keys, which destroys both the
 * dense-prefix contract of requirement 132 and any hope of searching the block
 * without first knowing where the live prefix ends. Sorted by UNSIGNED compare,
 * -1 is 0xFFFF...F — above every real id — so the pads park at the tail exactly
 * where the contract already puts them, and the WHOLE class capacity is one
 * non-decreasing run. A probe can then binary search the block with no live
 * count at all, which is what makes this work at height >= 2 where the per-leaf
 * count is not derivable from the degree.
 *
 * Precondition, and it is the same one `molt_key_pad` = max() already relies on
 * for separators: a real vertex id is non-negative. Unsigned and signed order
 * then agree on every live key, so ordering by this changes nothing a caller can
 * observe apart from where the pads sit.
 */
template <typename vertex_t>
__host__ __device__ constexpr std::make_unsigned_t<vertex_t> molt_order_key(vertex_t k)
{
  return static_cast<std::make_unsigned_t<vertex_t>>(k);
}

// FIXME: 16 B per vertex is 4x CSR's offset array and the largest discretionary
// line in the memory column — 512 MiB at scale 25, of which ~384 MiB is excess
// (requirements 65). Revisit if the measured total lands materially above the
// ~1.51x of CSR the design predicts; see profiling_requirements P8 and P22,
// which exist to decide this with a number rather than an argument. Three
// specific reductions, in increasing order of disruption:
//   1) store the two lanes as separate arrays. Same total bytes, but a pass
//      that reads only degrees gets 4 per 32 B sector instead of 2, which is
//      the density complaint of the comparison table's note (a). Costs the
//      single-load "where is it and what shape" read the two-lane layout gives
//   2) inline the adjacency of degree-1 and degree-2 vertices into the lanes
//      and allocate no block at all. Skewed graphs have many; it removes both
//      the block and the dependent fetch. Costs a branch on the read path and
//      a promotion step the first time such a vertex grows
//   3) drop descriptors for isolated vertices behind an indirection. Saves the
//      most on sparse graphs and is the most invasive, because a degree-0
//      vertex may become a hub and the indirection is then on every insert
// None is worth doing before the measurement. Recorded so the 16 B is a
// priced choice rather than an assumption nobody revisited.

/// lane 1: where the vertex lives and what shape it is, in one word
__host__ __device__ constexpr uint64_t molt_pack_locator(molt_unit_t root,
                                                         uint32_t height,
                                                         uint32_t size_class,
                                                         molt_unit_t nb0 = 0)
{
  using d = molt_descriptor_t;
  return ((static_cast<uint64_t>(root) & d::root_mask) << d::root_shift) |
         ((static_cast<uint64_t>(nb0) & d::nb0_mask) << d::nb0_shift) |
         ((static_cast<uint64_t>(height) & d::height_mask) << d::height_shift) |
         ((static_cast<uint64_t>(size_class) & d::size_class_mask) << d::size_class_shift);
}

/**
 * @brief Level 0's bucket count, or nb0_elsewhere when it did not fit.
 *
 * THE ONE NUMBER A PARTITIONED READ CANNOT DERIVE. `ceil(degree / load)` is
 * only equal to it while the degree has not moved, and delete moves it, so it
 * has to be remembered rather than recomputed; see molt_descriptor_t. Zero for
 * a vertex that is not partitioned, which never asks.
 */
__host__ __device__ constexpr molt_unit_t molt_nb0_of(uint64_t locator)
{
  using d = molt_descriptor_t;
  return static_cast<molt_unit_t>((locator >> d::nb0_shift) & d::nb0_mask);
}

/// @p nb0 as it must be stored: itself, or the sentinel when the field is too
/// narrow. Callers pack this, readers compare against nb0_elsewhere.
__host__ __device__ constexpr molt_unit_t molt_nb0_field(molt_unit_t nb0)
{
  using d = molt_descriptor_t;
  return (nb0 > d::max_inline_nb0) ? d::nb0_elsewhere : nb0;
}

/// Replace level 0's bucket count, leaving root, height and size class alone.
__host__ __device__ constexpr uint64_t molt_with_nb0(uint64_t locator, molt_unit_t nb0)
{
  using d = molt_descriptor_t;
  return (locator & ~(d::nb0_mask << d::nb0_shift)) |
         ((static_cast<uint64_t>(molt_nb0_field(nb0)) & d::nb0_mask) << d::nb0_shift);
}

__host__ __device__ constexpr molt_descriptor_t molt_pack_descriptor(molt_unit_t root,
                                                                     uint32_t height,
                                                                     uint32_t size_class,
                                                                     uint64_t degree,
                                                                     molt_unit_t nb0 = 0)
{
  return molt_descriptor_t{degree, molt_pack_locator(root, height, size_class, nb0)};
}

/// both lanes at once (20b). The inline → 32 B flip must not tear.
__host__ __device__ inline void molt_publish_descriptor(molt_descriptor_t& dst,
                                                        molt_descriptor_t src)
{
#if defined(__CUDA_ARCH__)
  *reinterpret_cast<ulonglong2*>(&dst) = *reinterpret_cast<ulonglong2 const*>(&src);
#else
  dst = src;
#endif
}

/// how many neighbours fit in lane 1: two int32 keys, or one int64 key (19-23)
template <typename vertex_t>
__host__ __device__ constexpr uint32_t molt_inline_cap()
{
  return sizeof(vertex_t) == 4 ? 2u : 1u;
}

/// lane 1 as payload, not a locator. Degree is the discriminator (20)
template <typename vertex_t>
__host__ __device__ constexpr uint64_t molt_pack_inline(vertex_t k0, vertex_t k1 = vertex_t{0})
{
  if constexpr (sizeof(vertex_t) == 4) {
    return static_cast<uint64_t>(static_cast<uint32_t>(k0)) |
           (static_cast<uint64_t>(static_cast<uint32_t>(k1)) << 32);
  } else {
    return static_cast<uint64_t>(k0);
  }
}

template <typename vertex_t>
__host__ __device__ constexpr vertex_t molt_inline_key(uint64_t locator, uint32_t i)
{
  if constexpr (sizeof(vertex_t) == 4) {
    return static_cast<vertex_t>(static_cast<uint32_t>(locator >> (32u * i)));
  } else {
    return static_cast<vertex_t>(locator);
  }
}

__host__ __device__ constexpr molt_unit_t molt_root(uint64_t locator)
{
  using d = molt_descriptor_t;
  return (locator >> d::root_shift) & d::root_mask;
}

__host__ __device__ constexpr uint32_t molt_height(uint64_t locator)
{
  using d = molt_descriptor_t;
  return static_cast<uint32_t>((locator >> d::height_shift) & d::height_mask);
}

__host__ __device__ constexpr uint32_t molt_size_class(uint64_t locator)
{
  using d = molt_descriptor_t;
  return static_cast<uint32_t>((locator >> d::size_class_shift) & d::size_class_mask);
}

__host__ __device__ constexpr bool molt_has_overflow(uint64_t locator)
{
  return molt_size_class(locator) == molt_overflow_size_class;
}

/**
 * @brief The pool ceiling for one instantiation, and which field sets it.
 *
 * A unit index is computed in `molt_unit_t`, which is 64-bit so the arithmetic
 * cannot overflow (decision A3), but it is STORED in two narrower places, and
 * the smaller of the two is the real ceiling:
 *
 *   an internal node's child     sizeof(child_t) bytes, so W — 4 B at
 *                               (v32,e32) and 8 B at (v64,e64)
 *   a descriptor's root          molt_descriptor_t::root_bits, a fixed 57,
 *                               because the descriptor is not templated
 *
 * Different fields bind on the two instantiations, which is why both are here:
 *
 *   (v32,e32)   the CHILD binds at 2^32 units  ->  128 GiB of pool
 *   (v64,e64)   the ROOT binds at 2^57 units   ->    4 EiB of pool
 *
 * Both fields matter rather than just the wider one, and the reason is the
 * collapse path: when a vertex's height drops, a former CHILD becomes the new
 * ROOT (requirements 49h). So any unit a child field can name must also be
 * nameable by a root field, and a pool that grew past `max_unit` would be
 * unrepresentable the first time a tree got shorter. The allocator therefore
 * has a runtime obligation this type cannot express: never hand out a unit
 * index above `max_unit`.
 *
 * This is not the same kind of statement as the removed caps of decision A3.
 * Those were fields too narrow for what edge_t already permitted. This is the
 * address space and the stored width agreeing on a number, which is the limit
 * CSR has too.
 *
 * Worth knowing where the (v32,e32) headroom actually goes, because it is not
 * where one would guess. At full fill that instantiation needs about 2.8e8
 * units for its largest possible graph, against the 4.3e9 the child field can
 * name — roughly 15x. But units track BLOCKS, not edges, and a 128 B block may
 * hold as little as one live key, so decayed fill multiplies the unit count by
 * up to 31 and the headroom is not 15x in the limit, it is gone. Fill decay is
 * documented as a bandwidth cost (requirements 42, C3); on this instantiation,
 * carried far enough, it is an addressing wall. That is the third and strongest
 * argument for the empty-reclamation floor of requirements 49n.
 */
template <typename vertex_t, typename edge_t>
struct molt_pool_limits_t {
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;

  // largest unit index an internal node's child field can hold
  static constexpr molt_unit_t max_child_unit =
    sizeof(child_t) >= sizeof(molt_unit_t)
      ? std::numeric_limits<molt_unit_t>::max()
      : (molt_unit_t{1} << (sizeof(child_t) * 8)) - 1;

  // the ceiling: the smaller of what a child can name and what a root can name
  static constexpr molt_unit_t max_unit = max_child_unit < molt_descriptor_t::max_units
                                            ? max_child_unit
                                            : molt_descriptor_t::max_units;

  static constexpr uint64_t max_pool_bytes = max_unit * geometry::unit_bytes;

  // Both stored fields must reach at least one chunk, or the allocator could
  // not hand out its first block. A floor rather than a target: it is here to
  // catch a future narrowing of child_t or root_bits, which would otherwise
  // fail at run time on a large graph instead of at compile time on every one.
  static_assert(max_pool_bytes >= geometry::chunk_bytes,
                "the stored unit index cannot address a single chunk");

  // The multiply above must not wrap, or max_pool_bytes silently understates
  // the ceiling and every check against it passes when it should not.
  static_assert(max_unit <= std::numeric_limits<uint64_t>::max() / geometry::unit_bytes,
                "unit ceiling times unit size overflows");
};

/**
 * @brief What a vertex of this degree needs: leaves, internal nodes, height, class.
 *
 * A pure function of the degree alone — no dependency on any other vertex
 * (item 36). That is the property CSR's prefix sum lacks and the reason a
 * mutation touches one descriptor rather than O(V) of them (item 17).
 *
 * Height is the number of node reads to reach a leaf, so it counts the leaf
 * level: 1 means the root IS the leaf. Levels are added while the current top
 * level holds more than one node (item 24), which is the loop below.
 *
 * The loop runs at most `molt_descriptor_t::max_height_needed` times — 20, not
 * the "six" an earlier version of this comment claimed. Six is wrong in both
 * instantiations: 2.1e9 edges on one vertex at (v32,e32) needs 6.8e7 leaves and
 * so 7 levels, and (v64,e64) has fanout 8 rather than 16, which is where the 20
 * comes from. The bound that actually holds is the descriptor's height field.
 */
struct molt_shape_t {
  // 64-bit counts, for the same reason the descriptor is 16 B: one vertex may
  // hold any number of edges edge_t can count, and ceil(1e12 / 31) leaves does
  // not fit in 32 bits (decision A3)
  molt_unit_t num_leaves{};
  molt_unit_t num_internal{};
  uint8_t height{};
  uint8_t size_class{};
};

// ---------------------------------------------------------------------------
// Requirement 136: addressing a leaf by COMPUTATION instead of by descent.
// ---------------------------------------------------------------------------

/**
 * @brief The `height` value that means "this vertex has no index at all".
 *
 * A partitioned vertex's leaves are a hash table: the leaf holding a key is
 * computed FROM the key, so the index nodes above it are not built and `root`
 * names the first leaf of the run rather than a node.
 *
 * 31 costs NOTHING to encode, which is the whole reason the marker lives in this
 * field rather than in a new one. `height` is 5 bits so it reaches 31, while
 * `max_height_needed` is 20 with a static_assert pinning it — the pool overflows
 * before a real height can reach 21. So 21..31 are eleven values the field can
 * express and the geometry can never produce, and spending one adds no bit
 * anywhere. The alternative was a descriptor bit, and molt_descriptor_t's lane-0
 * comment already refused that trade once, for the routing payload.
 *
 * NOT A HINT. This marker is the only record that a vertex has no index, so it
 * is DATA: a reader that ignored it would walk an index that was never built.
 * Hence the choice is made once, at build, and mutation cannot simply drop it —
 * see molt_graph_t::has_partitioned.
 */
inline constexpr uint32_t molt_partitioned_height = 31;

static_assert(molt_partitioned_height > molt_descriptor_t::max_height_needed,
              "the marker must be a height the geometry can never produce");
static_assert(molt_partitioned_height <= molt_descriptor_t::max_height,
              "the marker must fit the height field");

// levels are encoded in the same spare heights the marker came from, as
// 32 - height, so 31 keeps meaning one level.
//
// FIXME: consolidate this encoding so the level count ASCENDS FROM 0 — 0 means
// one level, 1 means two — instead of descending from 31. The field is the right
// place for it, since a hashed vertex has no height to store, but `32 - height`
// is a discriminator smuggled into a value range rather than a stated one, and
// it is why the cap is 11 rather than 32: the eleven values are what the tree
// heights happened to leave over. Move the discriminator into `size_class`,
// which a partitioned vertex does not use, and this becomes a bit test, the
// levels read directly, and molt_max_levels stops being an artifact.
inline constexpr uint32_t molt_level_codes = 11;

// NOTE 2026-10-02: >11-LEVEL SUPPORT, runtime-gated by molt_graph_t::allow_deep_levels.
// The height field encodes a level count as `32 - height` across the eleven codes at
// heights 21..31, so inline it reaches 11. When a graph ALLOWS deep levels the top
// code (molt_levels_elsewhere, height 21) stops meaning "eleven" and becomes a
// SENTINEL: the real count lives in a uint8 side store keyed by the vertex's head
// row (molt_growth_view_t::deep), and the ten remaining codes at heights 22..31 carry
// counts 1..10 directly. A graph that does NOT allow deep levels never publishes the
// sentinel, so `32 - height` keeps its original meaning, the store is never allocated
// and height 21 still reads as eleven inline levels. ORIGINAL: molt_max_levels =
// molt_level_codes, with no side store.
inline constexpr uint32_t molt_max_inline_levels = molt_level_codes - 1;  // 10 (deep levels on)
inline constexpr uint32_t molt_levels_elsewhere  = molt_level_codes;      // 11, the sentinel code

// ======================= BEGIN g<2 slow-growth ablation ======================
// NON-PAPER, easy to identify and remove. Flip to `true` ONLY for the growth-
// factor ablation at g<2. A slower-than-doubling level growth reaches a hub's
// capacity in MORE than 16 levels, so the overflow word's per-level bitmap
// (molt_probe.cuh) must widen and the level ceiling with it:
//   molt_slow_growth_ablation     -> uint32_t word, 32-level cap  (g=1.5)
//   molt_slow_growth_ablation_64  -> uint64_t word, 64-level cap  (g=1, whose
//                                    constant-size levels need >32 to hold a hub)
// _64 takes precedence when both are set. Every default build (g>=2, the paper)
// leaves BOTH `false`: uint16_t word, 16-level cap, byte-for-byte unchanged. To
// revert this feature entirely: delete this block, the molt_level_mask_t alias,
// the `if constexpr` branches in molt_overflow_mark, and restore uint16_t at
// each molt_overflow_word_t use.
inline constexpr bool molt_slow_growth_ablation    = false;
inline constexpr bool molt_slow_growth_ablation_64 = true;
using molt_overflow_word_t =
  std::conditional_t<molt_slow_growth_ablation_64, uint64_t,
    std::conditional_t<molt_slow_growth_ablation, uint32_t, uint16_t>>;
// ======================== END g<2 slow-growth ablation =======================

// The hard ceiling once deep levels are allowed, and it is 16 rather than the side
// store's 255 because the overflow word's LEVEL SET is one molt_overflow_word_t bit
// per level (molt_probe.cuh) and molt_level_buckets doubles capacity per level, so a
// sixteenth level would take 2^15x the degree. A graph without deep levels is still
// bounded by molt_level_codes; the publish cap picks the right one at runtime. The
// slow-growth ablation above widens both the word and this cap together.
inline constexpr uint32_t molt_max_levels =
  molt_slow_growth_ablation_64 ? 64u : (molt_slow_growth_ablation ? 32u : 16u);

static_assert(molt_max_levels <= 8 * sizeof(molt_overflow_word_t),
              "the overflow word's level set is one bit per level (molt_probe.cuh), "
              "so the level cap cannot exceed the word's bit width");

// The width the level-set bitmap is carried in by readers and the upper-level
// walk (molt_probe.cuh). It is 32 bits for the default and 32-bit-word paths and
// only widens to 64 under the g=1 ablation, so the default build is unchanged.
using molt_level_mask_t = std::conditional_t<molt_slow_growth_ablation_64, uint64_t, uint32_t>;

// The molt_max_levels low bits, all set: the level-set mask (molt_probe.cuh).
// When molt_max_levels equals the mask width, `1 << width` is UB, so the all-ones
// value is taken directly; otherwise the shift is done in 64 bits and narrowed.
inline constexpr molt_level_mask_t molt_level_set_mask =
  (molt_max_levels >= 8u * sizeof(molt_level_mask_t))
    ? static_cast<molt_level_mask_t>(~molt_level_mask_t{0})
    : static_cast<molt_level_mask_t>((uint64_t{1} << molt_max_levels) - uint64_t{1});
static_assert(molt_levels_elsewhere == molt_level_codes && molt_max_inline_levels < molt_level_codes,
              "the sentinel must be the top height code and inline levels must stop below it");

/**
 * @brief Slots in one growth row, the last of which is a continuation.
 *
 * TWO CONSTANTS, NOT ONE, and conflating them is what forced a row as wide as the
 * deepest level any vertex might ever reach. `molt_max_levels` is what the height
 * field can encode and costs nothing; this is what a row costs in bytes, and a
 * row is paid per grown vertex.
 *
 * So a row names `molt_row_levels` levels directly and spends its last slot on
 * the index of another row. A vertex within the first group — every vertex we
 * have measured, where the deepest level at 1% mutation is 2 — reads exactly as
 * it did when the row was flat. Past that, reaching a level costs one dependent
 * load per group, which is the pointer chase this structure exists to avoid and
 * is therefore priced as an escape hatch rather than a path.
 *
 * Four is a starting point, not a conclusion: widening it trades bytes on every
 * grown vertex against chases on the deep ones, and the profile decides. Nothing
 * outside molt_growth_view_t::level and the publish step depends on the value.
 */
inline constexpr uint32_t molt_row_slots  = 4;
inline constexpr uint32_t molt_row_levels = molt_row_slots - 1;

static_assert(molt_row_levels >= 1, "a row must name at least one level");

static_assert(molt_partitioned_height + 1 - molt_level_codes >
                molt_descriptor_t::max_height_needed,
              "the level encoding must not reach a height the geometry can produce");

__host__ __device__ constexpr bool molt_is_partitioned(uint32_t height)
{
  return height >= molt_partitioned_height + 1 - molt_level_codes;
}

/// The level count a partitioned vertex's height encodes. Undefined unless
/// molt_is_partitioned(height).
__host__ __device__ constexpr uint32_t molt_partition_levels(uint32_t height)
{
  return molt_partitioned_height + 1 - height;
}

__host__ __device__ constexpr uint32_t molt_partitioned_height_for(uint32_t levels)
{
  return molt_partitioned_height + 1 - levels;
}

/**
 * @brief Keys a bucket is TARGETED with, against the `class_slots` it can hold.
 *
 * The slack — δ in the open-addressing literature — and the only tuning number
 * this requirement has. Open addressing does not work without it: a bucket
 * targeted with exactly its capacity overflows about half the time, and every
 * overflow costs a probe that the whole change exists to remove.
 *
 * δ = 1/8, so 28 of 32 slots at (v32,e32) and 14 of 16 at (v64,e64). Chosen
 * against the alternative on the two things δ actually trades:
 *
 *   δ = 1/8   pool 0.95-1.12x, P(bucket full) 14-20%, 1.17 buckets per miss
 *   δ = 1/4   pool 1.10-1.29x, P(bucket full)  3-5%,  1.05 buckets per miss
 *
 * 1/8 wins because the numerator is nearly free and the denominator barely
 * moves. The pool stays near 1.0 not by luck but because the index nodes that
 * disappear pay for most of the slack: they are 1/16 of a fanout-16 vertex's
 * leaf bytes and 1/8 of a fanout-8 one's. Buying P(full) from 19% down to 5%
 * with 20% of the pool is the wrong side of that trade.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr uint64_t molt_bucket_load()
{
  auto constexpr cap = static_cast<uint64_t>(molt_geometry_t<vertex_t, edge_t>::max_slots);
  return cap - cap / 8;
}

/**
 * @brief Slots in the 32 B sector a key's hash sends it to inside its bucket.
 *
 * The memory system fetches 32 B, not 128 B, so a bucket is four sectors and a
 * probe that must compare all 32 slots asks for four of them to answer about
 * one key. Measured at s24, a query issues 2.41 bucket reads, which is 9.6
 * sector requests, and the kernel is bound by that request rate rather than by
 * bandwidth: 32.6 GB in 7.90 ms is 4.1 TB/s, above HBM, so the reads are being
 * served from cache and what costs is asking.
 *
 * So placement pins a key to the sector two bits of its product name, and the
 * probe fetches that sector alone. THE BUCKET IS UNCHANGED: 32 slots, the same
 * 128 B, the same δ, and a key still leaves the bucket only when all 32 slots
 * are taken, so bucket-level cascading is exactly what it was. What changes is
 * only which slot inside the bucket a key may occupy, and a key whose sector is
 * full takes the next sector of the same line rather than the next bucket.
 *
 * The cost is intra-sector variance: 28 keys over four sectors is a mean of 7
 * against a capacity of 8, standard deviation 2.3, so about a fifth of sectors
 * overflow into their neighbour. That neighbour is in the line already, which
 * is why the expected fetch is ~1.2 sectors rather than 4.
 *
 * WHAT THIS BREAKS IF THE FLAG IS ON. The live slots are no longer a dense
 * prefix of the BUCKET, only of each sector, so molt_leaf_live, molt_leaf_min_live
 * and molt_emit_leaf_run stop being able to assume "everything before the first
 * pad". Each is written to hold either way; see them.
 */
template <typename vertex_t>
__host__ __device__ constexpr uint32_t molt_sector_slots()
{
  return static_cast<uint32_t>(32 / sizeof(vertex_t));
}

/// Sectors in one bucket, or 1 when the flag is off, which is the whole of the
/// old behaviour: one "sector" spanning the bucket restores the dense prefix.
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr uint32_t molt_bucket_sectors(bool sector)
{
  auto constexpr slots = static_cast<uint32_t>(molt_geometry_t<vertex_t, edge_t>::max_slots);
  auto constexpr n     = slots / molt_sector_slots<vertex_t>();
  return sector ? ((n == 0u) ? 1u : n) : 1u;
}

/// The sector a key starts in. molt_bucket_of_product consumes the HIGH bits of
/// the product to pick the bucket, so this takes the low ones and the two
/// choices are independent.
template <typename vertex_t, typename edge_t>
__host__ __device__ __forceinline__ uint32_t molt_sector_of_product(uint64_t h, uint32_t sectors)
{
  return (sectors <= 1u) ? 0u : static_cast<uint32_t>(h & (sectors - 1u));
}

/**
 * @brief Buckets a degree-@p degree vertex hashes into, which is all it allocates.
 *
 * ONE number, and it used to be two. Placement cascades FORWARD — a key whose
 * bucket is full goes to the next bucket, and the reader follows the same walk —
 * and the walk is CYCLIC, so the last bucket's overflow lands in bucket 0 rather
 * than off the end of the vertex.
 *
 * The wrap is what makes escape impossible, and it is impossible by counting
 * rather than by tail probability: a bucket holds 32 and is targeted with 28, so
 * the run has strictly more slots than the vertex has keys, and a walk that
 * visits every bucket must find one of them. Nothing here rests on how the keys
 * happen to land.
 *
 * That matters because the earlier design — a forward walk into a spill tail of
 * 1/32 of the buckets, minimum one block — was NOT safe, and the drift argument
 * that said it was is wrong. It compared a cascade's average pressure loss
 * against the tail while the failure is a deviation in the SUFFIX: for `nb`
 * between 8 and 63 the tail is a single block, and the keys hashing to the last
 * m buckets exceed the slots left below them at about 5 sigma, so of order 1e-6
 * per vertex. rmat s24 ef64 has ~16.7M vertices at average degree 64, hundreds of
 * thousands of them in exactly that range, and the build's escape counter fired.
 * Widening the tail would have cost two extra blocks on the smallest and most
 * numerous partitioned vertices; the wrap costs one predicated instruction per
 * cascade step and takes the failure mode away entirely.
 *
 * THE TAIL IS THEREFORE GONE. Once the wrap carried correctness the tail was
 * only slack — a block the hash could not reach, allocated to shorten cascades —
 * and it kept a second block count alive in every caller, in the growth row and
 * in the scan, for a benefit no measurement ever isolated. A vertex now allocates
 * exactly the buckets it hashes into, and `blocks` and `nb` are the same number
 * everywhere.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_partition_buckets(uint64_t degree)
{
  auto constexpr load = molt_bucket_load<vertex_t, edge_t>();
  return static_cast<molt_unit_t>((degree + load - 1) / load);
}

/**
 * @brief The bucket a key belongs to. Two multiplies, no branch, no table.
 *
 * On the dependent path of every partitioned lookup, ahead of the only load that
 * lookup makes, so its instruction count is the one thing here that cannot be
 * sloppy. It is one XOR-shift and one multiply to mix, then one multiply-high to
 * reduce into [0, nb).
 *
 * **Multiply-high, not a mask and not a modulo.** A mask would force `nb` to a
 * power of two, and rounding 17 buckets up to 32 is a 1.9x pool footprint on a
 * degree-513 vertex — precisely the cost this change exists to avoid. A modulo is
 * a multi-instruction sequence on a divisor that is not a compile-time constant.
 * `(h * nb) >> 64` maps any h uniformly into [0, nb) for arbitrary nb in one
 * instruction, `mul.hi.u64`, which is what `unsigned __int128` lowers to here.
 *
 * **The high bits, deliberately.** A multiplicative hash's low bits are poor and
 * its high bits are equidistributed, and multiply-high reads the high ones. That
 * is also why one XOR-shift is enough mixing rather than a full finalizer: the
 * reduction is already selecting the good end of the product. Consecutive keys —
 * a hub whose neighbours are a dense id range — come out MORE uniform than
 * random by the three-distance theorem, not less.
 */
template <typename vertex_t>
__host__ __device__ inline uint64_t molt_key_product(vertex_t key)
{
  auto const k = static_cast<uint64_t>(molt_order_key<vertex_t>(key));
  return (k ^ (k >> 33)) * 0x9e3779b97f4a7c15ull;
}

// split from molt_bucket_of so a second consumer can reuse the same product
// without rehashing the key — see molt_alt_product and molt_next_level_product
__host__ __device__ inline molt_unit_t molt_bucket_of_product(uint64_t h,
                                                             molt_unit_t num_buckets)
{
  return static_cast<molt_unit_t>(
    (static_cast<unsigned __int128>(h) * static_cast<unsigned __int128>(num_buckets)) >> 64);
}

template <typename vertex_t>
__host__ __device__ inline molt_unit_t molt_bucket_of(vertex_t key, molt_unit_t num_buckets)
{
  return molt_bucket_of_product(molt_key_product<vertex_t>(key), num_buckets);
}

/**
 * @brief The key's SECOND candidate bucket in the same level. One multiply.
 *
 * The power of two choices (Azar, Broder, Karlin, Upfal, SIAM J. Comput. 29,
 * 1999): a key that finds its home bucket full takes an INDEPENDENT second
 * bucket instead of the next one along. What that buys is a different
 * distribution of the fullest bucket — `mean + log log m` rather than
 * `mean + sqrt(2 * mean * ln m)` — and the second form is what does not fit
 * here, because 28 keys into 31 slots leaves three slots of headroom against a
 * deviation of order fifteen. That gap is what molt_level_slack pays for.
 *
 * A DIFFERENT constant from molt_next_level_product, and not for tidiness. If
 * the two agreed, a key's alternate bucket in level i and its home bucket in
 * level i+1 would come from the same product, so a pair colliding in one would
 * collide in the other — the correlation that function's comment exists to
 * avoid. This is splitmix64's multiplier for that reason and no other.
 *
 * Costs no load and no dependent arithmetic: the caller already holds `h`, so
 * both candidates are known before either block is touched, which is the
 * property the whole partitioned read path rests on.
 */
__host__ __device__ __forceinline__ uint64_t molt_alt_product(uint64_t h)
{
  return h * 0xbf58476d1ce4e5b9ull;
}

/**
 * @brief Next bucket in the walk: the alternate on the first step, else forward.
 *
 * The ONE place the two placement policies differ, and both the claim and the
 * probe route through it so they cannot disagree about where a key went.
 *
 * @p iceberg off is the original cascade, `b+1` cyclically. On, the sequence is
 * `h1, h2, h2+1, h2+2, ...` — biased two-choice, in the shape the Iceberg hash
 * table of Awad et al., *Better GPU Hash Tables*, gives it: the home bucket is
 * preferred, so a key is found in one probe unless its home was full, and only
 * then does the alternate cost a second. Placing in the EMPTIER of the two
 * instead would balance occupancy better and put half the keys in `h2`, which
 * is the wrong trade for a structure whose lookup is the product.
 *
 * The forward walk stays as the tail of the sequence rather than being replaced
 * by it. Two buckets alone have no counting argument that a key fits — at
 * build's load of 28/31 both are full for order 1% of keys — so the walk is
 * what keeps `escaped` an assertion instead of a case needing a handler.
 */
__host__ __device__ __forceinline__ molt_unit_t molt_next_bucket(molt_unit_t b,
                                                                molt_unit_t nb,
                                                                uint64_t h,
                                                                molt_unit_t step,
                                                                bool iceberg)
{
  if (iceberg && (step == 0)) { return molt_bucket_of_product(molt_alt_product(h), nb); }
  auto const next = b + 1;
  return (next == nb) ? molt_unit_t{0} : next;
}

/// Steps a bounded walk may take. Iceberg spends its first step on the
/// alternate bucket rather than on a neighbour, so a full lap of the run needs
/// one more than the run is long: `h1` plus every bucket from `h2` round.
__host__ __device__ __forceinline__ molt_unit_t molt_walk_steps(molt_unit_t window,
                                                                molt_unit_t nb,
                                                                bool iceberg)
{
  auto const lap = iceberg ? static_cast<molt_unit_t>(nb + 1) : nb;
  return (window < lap) ? window : lap;
}

/**
 * @brief One level of a grown vertex: where its buckets start, and how many.
 *
 * 32-bit fields, so a slot is 8 B and a 4-slot row is 32 B rather than 64. The
 * row is paid per grown vertex and read as a unit, so halving it halves both the
 * footprint and the bytes a scan of a deep vertex has to pull in.
 *
 * `base` is a unit index, and 32 bits of it reach 2^32 * 32 B = 128 GiB of pool.
 * At (v32,e32) that costs NOTHING: molt_pool_limits_t::max_child_unit already
 * binds the pool at exactly 2^32 units, so this field is no narrower than the
 * one an internal node's child already uses. At (v64,e64) it is a real ceiling,
 * cutting the addressable pool from the root field's 4 EiB down to 128 GiB — see
 * the static_assert below, which is what will fail if that ever binds.
 *
 * FIXME(assumption): `buckets` at 32 bits caps ONE VERTEX at 2^32 buckets, which
 * is 1.2e11 neighbours — no real graph is close, WDC's largest hub included. It
 * is still an assumption rather than a proof, and the check that would make it a
 * proof is cheap because the degree is known before any placement: build knows
 * the shape it is about to allocate, and insert knows the degree plus the batch's
 * per-vertex demand. Both should refuse the vertex rather than truncate it.
 */
struct molt_level_t {
  uint32_t base{};
  uint32_t buckets{};
};

static_assert(sizeof(molt_level_t) == 8, "a level slot is two 32-bit fields");

// Free at (v32,e32): the child field binds the pool at or below what `base` can
// name, so narrowing it took nothing away. Asserted rather than assumed, because
// a future widening of child_t would make this the binding field silently.
static_assert(molt_pool_limits_t<int32_t, int32_t>::max_unit <=
                std::numeric_limits<uint32_t>::max(),
              "molt_level_t::base must name every unit the (v32,e32) pool can hold");

// NOT asserted at (v64,e64), where the root field reaches 2^57 units and this one
// does not: a graph there may legally allocate past 128 GiB, and only a vertex
// that GROWS A LEVEL past that point is unrepresentable. That is a runtime
// obligation on insert, which checks the base it is about to store; see
// molt_insert_partitioned.

/**
 * @brief Where a grown vertex's levels are. Addressable from `v` alone.
 *
 * The point of the indirection is that it issues ALONGSIDE the level-0 bucket
 * read rather than after it: `index` is dense, so its address comes from v, and
 * `rows` is one multiply-add off that. Storing the level table inside a block
 * would have made it a dependent read and reintroduced the chain the descent was
 * deleted to remove.
 *
 * LEVEL 0 IS IN HERE TOO, at row index 0, and it is not redundant. Its bucket
 * count is derived from the degree while a vertex has one level, and the degree
 * moves under insert — so the moment a second level exists the build's range is
 * copied here and molt_partition_range reads it from here forever after.
 *
 * A ROW EXISTS IF AND ONLY IF THE VERTEX HAS MORE THAN ONE LEVEL, which is why
 * the level count in the descriptor is a sufficient test and `index` is never
 * loaded on the common path. Keeping that equivalence true is a constraint on
 * INSERT, not on this type: see molt_partition_admits.
 *
 * FIXME: store the row number DIRECTLY in `index`, not `1 + row`, and drop the
 * `- 1u` from every access below. The offset exists so 0 can mean "no row", but
 * the invariant right above says the level count already answers that, and every
 * caller tests it before it ever loads `index`. So the sentinel is answering a
 * question that is already answered, at the price of an encoding a reader has to
 * be told about. The continuation slot has the same defect for the same reason
 * and needs a real "no further group" marker rather than a biased value. This is
 * the same smuggled discriminator as the level count's `32 - height`; see the
 * FIXME on molt_max_levels.
 */
struct molt_growth_view_t {
  molt_level_t const* rows{};
  uint32_t stride{molt_row_slots};

  // NON-NULL ONLY WHEN THE GRAPH ALLOWS DEEP LEVELS and insert has pushed a vertex
  // past what the height field encodes inline. Keyed by the vertex's head row, it
  // holds the true level count for any vertex whose height carries the sentinel code
  // (molt_levels_elsewhere). A null pointer IS the off switch: levels_at then never
  // indexes it and `32 - height` keeps its original meaning. See molt_max_levels.
  uint8_t const* deep{};

  // THE ROW IS THE ROOT, and there is no index array any more. A vertex has a
  // row exactly when it has more than one level, which the height already says,
  // so the two meanings of `root` never overlap: at one level it is level 0's
  // base unit, above one it is the row, and level 0's base moves into slot 0 of
  // that row. The dense uint32-per-vertex table this replaces cost 32 MiB at
  // scale 23 to hold a number that is zero for almost every vertex.

  /// Level @p i, given the row from row(). No loop at all for the first
  /// molt_row_levels, which is every vertex the measurements have produced; past
  /// that, one dependent load per group, following the continuation in the row's
  /// last slot. A continuation holds `1 + row` so that 0 can mean "no further
  /// group".
  __host__ __device__ molt_level_t level_at(uint64_t r, uint32_t i) const
  {
    while (i >= molt_row_levels) {
      r = static_cast<uint64_t>(rows[r * stride + molt_row_levels].base) - 1u;
      i -= molt_row_levels;
    }
    return rows[r * stride + i];
  }

  /// @p height's level count. For a graph without deep levels this is just
  /// `32 - height` and @p r is unused; when the height carries the sentinel code
  /// the count lives in the side store, keyed by the head row @p r.
  ///
  /// A STORED COUNT IS ALWAYS > molt_max_inline_levels, because that is the only
  /// condition under which publish writes one, so 0 is free to mean "never written".
  /// That lets a vertex the build left at the top inline code (height 21, no store
  /// entry) coexist with a deep graph: its byte reads 0 and the count falls back to
  /// `32 - height`, which is the same eleven. The null test handles a graph with no
  /// store at all. Both guards matter: the second is what keeps a build-made count
  /// from being read as a sentinel once the store exists.
  __host__ __device__ uint32_t levels_at(uint32_t height, uint64_t r) const
  {
    auto const code = molt_partition_levels(height);
    if (deep != nullptr && code == molt_levels_elsewhere) {
      auto const stored = static_cast<uint32_t>(deep[r]);
      return stored != 0u ? stored : code;
    }
    return code;
  }
};

/**
 * @brief Level 0's hash range: the row's if the vertex has levels, else the degree's.
 *
 * Every partitioned probe and scan must route through this rather than calling
 * molt_partition_buckets on the descriptor's degree. The two agree exactly until
 * the vertex grows a level and disagree silently afterwards, and the failure is
 * not a slow lookup but a wrong answer on keys the build placed correctly.
 *
 * @p levels is what selects, and it is already in a register — the caller decoded
 * it from the height to get here. So a single-level vertex costs one comparison
 * and never touches the growth arrays, which is the whole reason insert is made
 * to keep the row and the level count in lockstep rather than the other way
 * round. Measured as 2895 of 3000 keys unreachable when a 400-edge insert raised
 * the degree with nothing pinning the range.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ inline molt_unit_t molt_partition_range(uint64_t locator, uint64_t degree)
{
  // STORED, NOT DERIVED, and that is the whole of it. `ceil(degree / load)` is
  // right only while the degree stands still. Insert raises it and delete
  // lowers it, so a hub built at 3000 keys across 108 buckets recomputed 72
  // after being erased down to 2000 and every probe went to the wrong bucket
  // (molt_insert_test.cu case 20a). The count is written once, when level 0 is
  // sized, and read from lane 1 of the descriptor the caller already holds.
  //
  // NO GROWTH ROW AND NO INDEX ARRAY are involved any more. Pinning this number
  // is what used to force a 32 B row onto a vertex that had never grown, plus a
  // dense 4 B-per-vertex table to find that row.
  auto const nb0 = molt_nb0_of(locator);
  if (nb0 != 0) { return nb0; }

  // Zero means nothing has written it, which is a vertex the partitioned path
  // has not touched. Falling back keeps the pre-existing behaviour rather than
  // returning a bucket count of zero.
  return molt_partition_buckets<vertex_t, edge_t>(degree);
}

/**
 * @brief Keys insert may still put in the levels a vertex already has.
 *
 * ONE INVARIANT FOR THE WHOLE VERTEX: it holds at most `load` keys per bucket it
 * owns, summed over every level. That is the same δ=1/8 the build gives level 0,
 * and the reason it has to hold above level 0 too is the reader's stop rule.
 *
 * A level probe concludes "absent" at the first bucket that is NOT full. A level
 * insert has packed to capacity has no such bucket, so the probe cannot conclude
 * and walks the level end to end — measured as 5.32 buckets per level against
 * 1.23 for a level at δ, and 4.86 levels per query then costs 26 bucket reads
 * instead of 6. Returning `~0` here, which is what this did, is exactly what let
 * insert eat the slack the stop rule is made of. The slack is not spare room.
 *
 * WHY THE SINGLE-LEVEL CASE IS DIFFERENT. With no row, level 0's range is
 * `ceil(degree / load)` recomputed from the degree on every read, so the degree
 * may rise only as far as the top of the step it is already in — one more key
 * past `load * nb` and the same expression answers `nb + 1`, which moves every
 * key the build placed. The budget there is the distance to that boundary, and it
 * is tighter than δ rather than a different rule.
 *
 * COSTS NO STATE AND UNFREEZES ON DELETE. The bucket count of each level is in
 * the growth row, which the caller is already loading for level 0's range, and
 * the live key count is the degree. So delete lowering the degree raises this
 * budget by exactly the keys it removed, and the level those keys were in becomes
 * writable again with nothing to maintain and nothing to rebuild.
 *
 * The level count stays logarithmic because molt_level_buckets floors a new level
 * at twice the level below it, so each level doubles the budget this returns and
 * the batches between two spills double with it.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ inline uint64_t molt_partition_admits(molt_growth_view_t const& growth,
                                                          uint64_t v,
                                                          uint64_t locator,
                                                          uint64_t degree,
                                                          uint32_t levels)
{
  auto constexpr load = molt_bucket_load<vertex_t, edge_t>();
  if (levels == 1u) {
    // THROUGH molt_partition_range, not molt_partition_buckets, so the budget
    // and the addresses agree about how many buckets the vertex owns. With no
    // row the two are the same expression and this is still the distance to the
    // next step boundary described above. With a row — which delete writes to
    // pin the range before it lowers the degree — the vertex keeps the buckets
    // the build gave it, and the budget is the whole slack in them rather than
    // the sliver `ceil(degree / load)` implies for a degree the erases shrank.
    // Without this, refilling holes left by delete spilled into a new level
    // while the old one sat two thirds empty (molt_insert_test.cu case 20c).
    // The count now comes from lane 1 rather than from a row.
    auto const nb  = molt_partition_range<vertex_t, edge_t>(locator, degree);
    auto const cap = static_cast<uint64_t>(nb) * load;
    return (cap > degree) ? (cap - degree) : uint64_t{0};
  }

  // LEVEL 0 FROM LANE 1, the upper levels from the row. The row's slot 0 is a
  // copy kept for the scan's convenience; lane 1 is the one addressing uses, so
  // the budget has to agree with lane 1 or a key is admitted against a range it
  // will not be placed in.
  uint64_t buckets = molt_partition_range<vertex_t, edge_t>(locator, degree);
  auto const r     = static_cast<uint64_t>(molt_root(locator));
  for (uint32_t l = 1; l < levels; ++l) {
    buckets += static_cast<uint64_t>(growth.level_at(r, l).buckets);
  }
  auto const cap = buckets * load;
  return (cap > degree) ? (cap - degree) : uint64_t{0};
}

/**
 * @brief Buckets to give a NEW level, from measured demand and the level below it.
 *
 * Two terms, and each one alone is a failure mode.
 *
 * Demand is exact — the batch is known up front, which the open-addressing
 * literature's model does not allow — so sizing to it wastes nothing. But sizing
 * to it EXACTLY means a level is born full, the next batch escalates again, and
 * the level count tracks the batch count. Read cost then grows without bound.
 *
 * The `2 *` floor is what bounds it. Capacity doubling per level makes the level
 * count logarithmic in total keys inserted rather than linear in batches: level
 * `i` holds as much as every level below it combined, so molt_max_levels becomes a
 * real ceiling instead of a hope about batch sizes.
 *
 * @p prev_buckets is 0 FOR LEVEL 1, which is not an edge case but the point. The
 * doubling is against the previous LEVEL, never against level 0, so a first
 * overflow of four keys allocates one bucket rather than twice the whole vertex.
 * The geometric series then starts from that small base, which is what makes the
 * bound affordable at the 0.1-1% mutation rates that matter.
 *
 * Note this is the opposite of funnel hashing's shrinking levels, and the reason
 * is that funnel hashing's residual shrinks: with a fixed key set the keys
 * failing level `i` fall off geometrically. Under insertion keys arrive from
 * outside and the residual never shrinks, so a shrinking ratio explodes the level
 * count instead of terminating it.
 */
/**
 * @brief Headroom on a level sized from demand, as a multiplier on its keys.
 *
 * THE PRICE OF HAVING NO SECOND CHOICE, and it is paid in pool bytes rather than
 * in time. A level sized to exactly `demand` sits at load factor ~0.9-0.97 the
 * moment molt_partition_spill_kernel finishes filling it, because the kernel
 * writes precisely the keys the level was measured for. With @p iceberg off the
 * only fallback from a full bucket is the neighbour, and a forward walk at load
 * `a` costs ~1/(1-a) buckets, so the last keys into the level walk a long way.
 * Halving the load takes that walk to ~2 buckets. Small overflows are free — 4
 * keys and 8 keys both round to one bucket — so the bytes land on exactly the
 * large spills that were doing the walking.
 *
 * What the walk cost, measured. MOLT_INSERT_TRACE on rmat s24 ef16 +10%: the
 * partitioned write path was 5.91 ms of a 12.73 ms apply, 3.33 ms of it the spill
 * kernel alone. That 3.33 ms WAS the whole insert regression against the
 * unpartitioned path (12.73 vs 9.43 ms), and it is why the R-MAT insert median
 * against Hornet fell from 3.1x to ~1.7x. The bounded try kernel places all 26.3M
 * keys of the same batch in 0.54 ms, so the walk was the entire story.
 *
 * WHY @p iceberg TAKES IT BACK TO 1. Two-choice placement replaces the neighbour
 * of a full bucket with an INDEPENDENT one, and the cost of that is ~1 probe
 * regardless of load rather than 1/(1-a) — see molt_next_bucket. A level may then
 * run near full without a tail of keys walking, which is the whole reason the flag
 * exists: the same insert time for half the pool bytes. The two settings are
 * therefore the two designs, not a knob with a good value — pay bytes, or pay a
 * second hash — and they are meant to be MEASURED AGAINST EACH OTHER on runtime
 * AND footprint. Running iceberg at 2 measures nothing, since a half-empty level
 * gives two-choice nothing to do.
 *
 * Renumbering is still the third answer and still not implemented.
 * molt_key_product is multiplicative, so CONSECUTIVE keys are its best case:
 * consecutive ranks fill a level evenly by construction, making even occupancy a
 * property of the key space rather than something bought with either bytes or a
 * second hash. What deferred it is that the reader must recover a key's rank to
 * recompute its bucket, which needs a per-level MPHF and puts a dependent read
 * back on the lookup path — so the question is never "does renumbering fix
 * insert" but "does it fix insert without giving back the lookup win that
 * partitioning exists for".
 */
__host__ __device__ constexpr uint64_t molt_level_slack(bool iceberg)
{
  // Slack 1 for BOTH placement schemes: every first level is sized to its
  // overflow (demand), then grows geometrically (2 x prev) afterward. This
  // holds provisioning equal across iceberg off/on so the only difference
  // measured is molt_next_bucket (cascade vs two-choice), not the load factor.
  (void)iceberg;
  return 1u;
}

template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_level_buckets(uint64_t demand,
                                                            molt_unit_t prev_buckets,
                                                            bool iceberg)
{
  auto const need  = molt_partition_buckets<vertex_t, edge_t>(demand * molt_level_slack(iceberg));
  auto const floor = static_cast<molt_unit_t>(1) * prev_buckets;
  return (need > floor) ? need : floor;
}

/**
 * @brief Buckets an INSERT will walk in one level before escalating to the next.
 *
 * Build does not use this: its walk is the whole run, and that makes placement a
 * proof rather than an attempt — the run holds strictly more slots than the vertex
 * has keys, so a full lap must find one. A level that inserts have filled has no
 * such argument left, and a full lap on it would be the cost of the insert rather
 * than a bound on it.
 *
 * Four buckets, so the walk is 512 B: the escalation is nearly always decided
 * inside bytes the first access already brought in. The reader is NOT bounded by
 * this and does not need to be — it stops at the first bucket that is not full,
 * which is no later than where this stopped.
 */
inline constexpr molt_unit_t molt_level_window = 4;

/**
 * @brief The overflow word: one uint16 per bucket, and the routing lives in it.
 *
 * KEYED BY BUCKET, NOT BY KEY, which is the whole reason it is affordable. A
 * per-key record has to scale with the degree, so it either guesses a capacity
 * or gets re-derived when the degree crosses a step; both were tried and both
 * are why this is not one. A per-bucket record scales with the bucket count,
 * which is frozen when the level is created and never moves again.
 *
 * ONE JOB. Bits 0..molt_max_levels-1, THE LEVEL SET, are read off the key's LEVEL 0 home
 * bucket. Bit `l` means some key whose level-0 home is this bucket ended up in
 * level `l`. A key can only leave level 0 through its own home bucket, and the
 * thread that spills it sets the bit, so the set is a SUPERSET of the levels
 * that could hold a key homing here. Superset is the property that matters: a
 * stale bit costs one bucket read and a missing bit would cost correctness, and
 * since bits are only ever set there are no missing bits. So the in-order walk
 * over levels 1..L becomes a read of exactly the levels named, and the cost
 * stops scaling with the level count.
 *
 * ONLY EVER OR-ED. Nothing in here is ever cleared, by insert or by delete, so
 * the word cannot go stale in the direction that matters and no pass exists to
 * re-derive it.
 *
 * BIT 15 WAS molt_overflow_displaced, A SECOND JOB THIS WORD NO LONGER HAS. It
 * was sticky, set by placement on every bucket it cascaded a key past, and read
 * off every bucket a walk touched, because the reader's stop rule "this bucket
 * is not full, so nothing was ever pushed past it" rests on a live slot never
 * becoming empty again and delete broke exactly that. molt_slot_erased makes a
 * hole distinguishable from an untouched slot, which restores the rule, so the
 * bit is gone and with it the only reason a probe read this word off any bucket
 * other than the key's level-0 home.
 */

/// The word index of the bucket at @p unit. A bucket spans
/// class_units(multi_leaf_class) units, so this is dense over buckets.
template <typename vertex_t, typename edge_t>
__host__ __device__ __forceinline__ uint64_t molt_overflow_index(molt_unit_t unit)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return static_cast<uint64_t>(unit) / geometry::class_units(geometry::multi_leaf_class);
}

/// The word index of the LEVEL 0 home bucket for @p h. The one index a reader
/// can compute, which is why it is the one a writer must use.
template <typename vertex_t, typename edge_t>
__host__ __device__ __forceinline__ uint64_t molt_overflow_home_index(molt_unit_t base,
                                                                      molt_unit_t nb,
                                                                      uint64_t h)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));
  return molt_overflow_index<vertex_t, edge_t>(base + stride * molt_bucket_of_product(h, nb));
}

/**
 * @brief Where the overflow words live. Empty until insert grows a level.
 *
 * A HINT, in the same sense the growth rows are not. Every bit restates
 * something the levels already imply, so a reader that ignores the words walks
 * the levels in order and gets the same answers more slowly. `covers` is
 * therefore a bounds test with a fallback rather than an assertion, which is
 * what lets the array lag the pool by a batch without any ordering rule.
 *
 * Writable through the view, because the only writers are the placement threads
 * that already hold the bucket, and they write with atomicOr rather than a
 * store; see molt_overflow_mark.
 */
struct molt_overflow_view_t {
  molt_overflow_word_t* words{};
  uint64_t n{};

  __host__ __device__ bool present() const { return words != nullptr; }
  __host__ __device__ bool covers(uint64_t i) const { return (words != nullptr) && (i < n); }

  __host__ __device__ molt_overflow_word_t at(uint64_t i) const { return words[i]; }
};

/**
 * @brief Set @p bit of the word for @p unit's bucket, if it is not already set.
 *
 * THE READ IS NOT AN OPTIMISATION OF THE ATOMIC, it is what keeps insert's cost
 * off the key count. Every key that spills wants the same bit of the same word
 * as every other key spilling out of the same bucket, so without the guard this
 * is one scattered 2 B atomic per spilled key, which at the +40% batch is ~98M
 * of them. With it, the atomic fires about once per distinct bucket and level,
 * and every later key pays a load that the bucket read has already brought in.
 */
__device__ __forceinline__ void molt_overflow_mark(molt_overflow_view_t const& ov,
                                                   uint64_t i,
                                                   uint32_t bit)
{
  if (!ov.covers(i)) { return; }
  // ---- BEGIN g<2 slow-growth ablation: wide word, one direct atomicOr ----
  // A uint64 word (g=1) is its own 64-bit cell, so the atomic lands on words[i]
  // directly and `bit` can reach 63, via the native 64-bit atomicOr. Discarded
  // at compile time unless the 64-level path is built.
  if constexpr (molt_slow_growth_ablation_64) {
    auto const want = static_cast<molt_overflow_word_t>(molt_overflow_word_t{1} << bit);
    if ((ov.words[i] & want) != molt_overflow_word_t{0}) { return; }
    atomicOr(reinterpret_cast<unsigned long long*>(ov.words + i),
             static_cast<unsigned long long>(want));
    return;
  }
  // A 32-bit word (g=1.5) is its own cell too, so there is no two-per-cell
  // packing: the atomic lands on words[i] directly and `bit` can reach 31.
  // Discarded at compile time in every default (g>=2) build; the packed path
  // below runs then.
  if constexpr (molt_slow_growth_ablation) {
    auto const want = static_cast<molt_overflow_word_t>(molt_overflow_word_t{1} << bit);
    if ((ov.words[i] & want) != 0u) { return; }
    atomicOr(reinterpret_cast<unsigned int*>(ov.words + i), static_cast<unsigned int>(want));
    return;
  }
  // ---- END g<2 slow-growth ablation; default (g>=2) packed path follows ----
  auto const want = static_cast<uint16_t>(uint16_t{1} << bit);
  if ((ov.words[i] & want) != 0u) { return; }
  atomicOr(reinterpret_cast<unsigned int*>(ov.words + (i & ~uint64_t{1})),
           (i & uint64_t{1}) ? (static_cast<unsigned int>(want) << 16)
                             : static_cast<unsigned int>(want));
}

namespace detail {

template <typename T>
__host__ __device__ constexpr T molt_ceil_div(T a, T b)
{
  return (a + b - 1) / b;
}

}  // namespace detail

/// NOTE 2026-10-02: the smallest class a vertex may be placed in.
///
/// Without MOLT_16B_LEAF this is 0, the 32 B class, for everyone, which is the
/// behaviour that shipped. With it, class 0 is the new 16 B block and it is
/// offered only to runs with partitioning on, so an unpartitioned run starts
/// at class 1 and still sees 32/64/128 exactly as before.
///
/// IT IS THE RUN AND NOT THE VERTEX that the flag refers to. A single-leaf
/// vertex is never itself partitioned — molt_shape_of returns before the
/// partition branch for anything that fits one leaf — so this is not asking
/// whether this vertex hashes, it is asking whether the graph was built with
/// the partitioned read path, which is the configuration the 16 B class was
/// measured under.
__host__ __device__ constexpr uint32_t molt_min_leaf_class(bool partition)
{
#ifdef MOLT_16B_LEAF
  return partition ? 0u : 1u;
#else
  (void)partition;
  return 0u;
#endif
}

template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_shape_t molt_shape_of(edge_t degree,
                                                         bool inline_low_degree = false,
                                                         bool partition        = false)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  if (degree <= edge_t{0}) { return molt_shape_t{0, 0, 0, 0}; }

  // 19-23: degree 1 (and 2 at int32) live in lane 1. No leaf, no class.
  if (inline_low_degree &&
      static_cast<uint64_t>(degree) <= static_cast<uint64_t>(molt_inline_cap<vertex_t>())) {
    return molt_shape_t{0, 0, 0, 0};
  }

  // smallest class that fits, and one leaf is the whole vertex (item 33)
  //
  // NOTE 2026-10-02: the search starts at molt_min_leaf_class(partition)
  // rather than at 0. With MOLT_16B_LEAF the bottom of the ladder is the 16 B
  // class, and it is reserved for runs with partitioning on, so an unpartitioned
  // run must step over it and take the 32 B class as its smallest. The class
  // ladder is compile-time and this gate is runtime, which is the only way to
  // have the option default ON without changing what a `--partition 0` run
  // allocates. ORIGINAL: for (uint32_t c = 0; ...
  for (uint32_t c = molt_min_leaf_class(partition); c < geometry::num_size_classes; ++c) {
    if (static_cast<uint64_t>(degree) <= static_cast<uint64_t>(geometry::class_slots(c))) {
      return molt_shape_t{1, 0, 1, static_cast<uint8_t>(c)};
    }
  }

  // Requirement 136. Only the multi-leaf case is partitioned, and the test sits
  // BELOW the single-leaf returns rather than above them on purpose: a height-1
  // vertex has no index to remove, so hashing it would buy nothing and cost the
  // slack. Everything reaching here needs a second leaf, which is exactly the
  // set of vertices that pay for a descent today.
  if (partition) {
    return molt_shape_t{molt_partition_buckets<vertex_t, edge_t>(static_cast<uint64_t>(degree)),
                        0,
                        static_cast<uint8_t>(molt_partitioned_height),
                        static_cast<uint8_t>(geometry::multi_leaf_class)};
  }

  auto const leaves = detail::molt_ceil_div(static_cast<molt_unit_t>(degree),
                                            static_cast<molt_unit_t>(geometry::max_slots));

  molt_unit_t num_internal = 0;
  uint32_t height          = 1;
  molt_unit_t level        = leaves;
  while (level > 1) {
    level = detail::molt_ceil_div(level, static_cast<molt_unit_t>(geometry::fanout));
    num_internal += level;
    ++height;
  }

  return molt_shape_t{leaves,
                      num_internal,
                      static_cast<uint8_t>(height),
                      static_cast<uint8_t>(geometry::multi_leaf_class)};
}

/**
 * @brief Splitting a unit index into (chunk, offset within chunk).
 *
 * A unit index is relative to its own CLASS, not to the pool, and the class is
 * always known at the call site — from `size_class` in the descriptor for a
 * root, and from "always 128 B" for anything a tree walk reaches (item 33). So
 * a unit index never carries a class tag and these two functions never need
 * one (decision A7).
 *
 * Resolving a unit to an address is then a shift, a mask, a table load and a
 * multiply-add. The table load broadcasts, because every thread sweeping a
 * class reads the same entry, and the whole table is about 13 KB at scale 25.
 *
 * The device-side accessor that uses these lives with the pool view, not here:
 * this header is arithmetic only and holds no pointers.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_chunk_of(molt_unit_t unit)
{
  return unit >> molt_geometry_t<vertex_t, edge_t>::chunk_shift;
}

template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_unit_in_chunk(molt_unit_t unit)
{
  return unit & molt_geometry_t<vertex_t, edge_t>::chunk_mask;
}

/**
 * @brief How many units and chunks each class needs, and where the 128 B class
 * splits between leaves and internal nodes.
 *
 * **Each class numbers its own units from 0** (decision B2). There are no
 * global region bases, because the three classes are independent chunk lists
 * (item 31, decision A7) rather than regions of one allocation. Two
 * consequences worth stating, because the previous design turned on both:
 *
 *   alignment is automatic, for two independent reasons — a chunk base is
 *   allocator-aligned, and a run of equal-sized blocks starting aligned stays
 *   aligned. The cursor never checks alignment (items 28-30)
 *
 *   the ORDER of the classes is now arbitrary. Separate chunk lists cannot pad
 *   each other, so the descending 128/64/32 rule that the earlier layout
 *   depended on is no longer a rule at all (item 31b). It described a real
 *   property of a design we no longer have
 *
 * What IS still a rule is leaves before internal nodes inside the 128 B class:
 * it keeps a vertex's leaves contiguous so an adjacency scan streams, and it
 * concentrates the index — 6.7% of the bytes, hit by every probe — into a small
 * resident footprint. That is the only sub-ordering left.
 *
 * There is no reserve parameter and no capacity distinct from the count
 * (decision A8). A class that runs out appends one chunk, so nothing has to be
 * predicted and the waste is one partly filled chunk per class — 6 MB at any
 * graph size — rather than a fraction of the graph.
 */
struct molt_class_layout_t {
  // units actually in use per class, class-relative
  molt_unit_t units[molt_num_size_classes]{};

  // chunks the build allocates up front per class; the mutation path appends
  molt_unit_t chunks[molt_num_size_classes]{};

  // first unit of the internal-node run inside the 128 B class. Only that class
  // has an internal split, since internal nodes are always 128 B (item 3).
  molt_unit_t internal_base{};
};

/// NOTE 2026-10-02: takes the leaf counts as one array indexed BY CLASS,
/// rather than as three named parameters.
///
/// It used to read (num_leaves_128, num_internal, num_leaves_64,
/// num_leaves_32) and write units[2], units[1], units[0] by hand, which says
/// "three classes" four times in six lines and cannot express a fourth. The
/// top class is now named multi_leaf_class instead of 2, and every other class
/// is one line of a loop, so adding or removing a class changes nothing here.
///
/// ORIGINAL:
///   layout.internal_base = class_units(2) * num_leaves_128;
///   layout.units[2]      = layout.internal_base + node_units * num_internal;
///   layout.units[1]      = class_units(1) * num_leaves_64;
///   layout.units[0]      = class_units(0) * num_leaves_32;
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_class_layout_t molt_class_layout(
  molt_unit_t const* num_leaves_by_class, molt_unit_t num_internal)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  molt_class_layout_t layout{};

  auto constexpr top = geometry::multi_leaf_class;

  // Leaves first, then the internal nodes, inside the top class only. That
  // sub-ordering is the one rule left; see the comment above.
  layout.internal_base =
    static_cast<molt_unit_t>(geometry::class_units(top)) * num_leaves_by_class[top];
  layout.units[top] =
    layout.internal_base + static_cast<molt_unit_t>(geometry::node_units) * num_internal;

  for (uint32_t c = 0; c < geometry::num_size_classes; ++c) {
    if (c == top) { continue; }
    layout.units[c] = static_cast<molt_unit_t>(geometry::class_units(c)) * num_leaves_by_class[c];
  }

  for (uint32_t c = 0; c < geometry::num_size_classes; ++c) {
    layout.chunks[c] = detail::molt_ceil_div(
      layout.units[c], static_cast<molt_unit_t>(geometry::units_per_chunk));
  }

  return layout;
}

/**
 * @brief Unit of a vertex's leaf 0, given its rank within its own class.
 *
 * One line, because each class starts at 0 (B2). @p rank counts BLOCKS of this
 * class owned by lower-id vertices, not vertices — a class-2 vertex may own
 * many, while classes 0 and 1 are single-leaf by construction (item 33), which
 * is why one rank argument serves all three.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_leaf_unit(uint32_t size_class, molt_unit_t rank)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return size_class < geometry::num_size_classes
           ? static_cast<molt_unit_t>(geometry::class_units(size_class)) * rank
           : molt_descriptor_t::invalid_unit;
}

/// unit of a vertex's internal node 0, in the 128 B class; @p rank counts
/// internal nodes owned by lower-id vertices
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_internal_unit(molt_class_layout_t const& layout,
                                                             molt_unit_t rank)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return layout.internal_base + static_cast<molt_unit_t>(geometry::node_units) * rank;
}

/**
 * @brief The vertex's root, which is the LAST internal node it owns.
 *
 * The build emits levels in increasing address order inside the vertex's
 * internal range, so the final level's single node sits highest. Stage S6
 * preserves this and S8 asserts it.
 *
 * At height 1 the root is the leaf, so the answer is a unit of the vertex's own
 * class; above that it is always a 128 B unit, because a multi-leaf vertex uses
 * class 2 throughout (item 33). Both are class-relative indices and the caller
 * already knows which class from `height`.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ constexpr molt_unit_t molt_root_unit(uint32_t height,
                                                         molt_unit_t leaf_unit,
                                                         molt_unit_t internal_unit,
                                                         molt_unit_t num_internal)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  if (height == 0) { return molt_descriptor_t::empty_root; }
  // Height 1 and PARTITIONED agree here for the same reason: neither owns an
  // index node, so the root field has to name the leaf run instead. They differ
  // only in how many blocks that run is, which the degree already says
  // (requirement 136).
  if (height == 1 || molt_is_partitioned(height)) { return leaf_unit; }
  return internal_unit + static_cast<molt_unit_t>(geometry::node_units) * (num_internal - 1);
}

// ---------------------------------------------------------------------------
// The pool and the graph classes. Everything above is arithmetic; everything
// below owns or borrows memory.
// ---------------------------------------------------------------------------

/**
 * @brief Turns a (size class, unit) pair into an address. Non-owning.
 *
 * The device-side accessor, in the shape of edge_partition_device_view_t: a
 * trivially copyable struct of spans, passed BY VALUE into kernels, with
 * __device__ members and no rmm dependency. Every pool access in MOLT goes
 * through here, so no kernel ever computes a byte offset by hand.
 *
 * A unit index is relative to its own CLASS, and the class is always known at
 * the call site — from `size_class` in the descriptor for a root, and from
 * "always 128 B" for anything a tree walk reaches (item 33, decision A7). That
 * is why `at` takes the class as an argument rather than a unit index carrying a
 * tag, and why `node_keys` and `node_child` can hardwire it.
 *
 * Resolving a unit costs a shift, a mask, a table load and a multiply-add. The
 * table load broadcasts, because every thread sweeping a class reads the same
 * entry, so it comes from L1 after the first warp; the whole table is about
 * 13 KB at scale 25.
 */
template <typename vertex_t, typename edge_t>
struct molt_pool_view_t {
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;
  using child_t  = typename geometry::child_t;

  // chunk_bases[c][i] is the base of chunk i of class c
  raft::device_span<vertex_t* const> chunk_bases[molt_num_size_classes]{};

  __device__ vertex_t* at(uint32_t size_class, molt_unit_t unit) const
  {
    return chunk_bases[size_class][molt_chunk_of<vertex_t, edge_t>(unit)] +
           molt_unit_in_chunk<vertex_t, edge_t>(unit) * geometry::words_per_unit;
  }

  __device__ vertex_t* leaf_keys(uint32_t size_class, molt_unit_t unit) const
  {
    return at(size_class, unit);
  }

  // leaf_mask() is GONE (requirement 134). A leaf is keys only, and its live
  // count is the index of the first molt_key_pad slot — see molt_leaf_live. The
  // accessor is removed rather than deprecated so a stale caller cannot silently
  // read the block's last KEY as a bitmap.

  // internal nodes are always 128 B, so these take no class (item 3)
  __device__ vertex_t* node_keys(molt_unit_t unit) const
  {
    return at(geometry::multi_leaf_class, unit);
  }

  __device__ child_t* node_child(molt_unit_t unit) const
  {
    return reinterpret_cast<child_t*>(node_keys(unit) + geometry::fanout);
  }

  /**
   * @brief First word of a block, which at BUILD is that block's minimum key.
   *
   * True of a leaf because the build packs ascending from slot 0, and of an
   * internal node because keys[0] is its smallest separator, so a parent reads a
   * child's separator with one load and no branch on the child's kind
   * (decision B3). Only valid at build: after an insert a leaf is unordered and
   * slot 0 is no longer the minimum, which is exactly why the parent stores the
   * separator rather than re-deriving it.
   */
  __device__ vertex_t min_key(uint32_t size_class, molt_unit_t unit) const
  {
    return *at(size_class, unit);
  }
};

/**
 * @brief Everything a probe kernel needs, and nothing it cannot be handed. Non-owning.
 *
 * molt_graph_view_t cannot cross a kernel launch: it carries
 * std::optional<std::vector> members, so it is neither trivially copyable nor
 * device-constructible. This is the same split CSR has between
 * graph_view_t and edge_partition_device_view_t, and for the same reason.
 * molt_graph_view_t::device_view() produces this.
 *
 * The layout comes along because one question needs it: given a child unit,
 * is it a leaf or another index node? `internal_base` answers that with a
 * compare, which is the only thing a walk cannot derive from the descriptor
 * alone (decision B2). A descent driven by `height` never has to ask, so this is
 * for the checkers and for a future maintenance pass.
 *
 * On the cost of reading a descriptor: alignof(molt_descriptor_t) is 8, so the
 * compiler emits two 8 B loads rather than one 16 B load. That is not two
 * transactions — the struct is 16 B wide inside a 16 B aligned array, so both
 * lanes always land in the same 32 B sector and the pair costs one sector no
 * matter how the loads are issued. The 8 B alignment is deliberate and stays:
 * lane 0 has to be independently atomic (decision A4).
 */
template <typename vertex_t, typename edge_t>
struct molt_device_view_t {
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  raft::device_span<molt_descriptor_t const> descriptors{};
  molt_pool_view_t<vertex_t, edge_t> pool{};
  molt_class_layout_t layout{};
  bool inline_low_degree{false};

  /// Did placement take a second hashed bucket before walking forward? NOT a
  /// hint: it changes WHICH bucket holds a key, so a probe that disagrees with
  /// the build reports absent on a key that is there. See molt_next_bucket.
  bool iceberg{false};

  /// Empty unless the graph has been mutated; see molt_growth_view_t.
  molt_growth_view_t growth{};

  /// Empty unless insert grew a level; see molt_overflow_view_t. A null array IS
  /// the off switch: a reader tests `dir.present()` and takes the level walk,
  /// which is slower and equally correct.
  molt_overflow_view_t ov{};

  /// Are the directory's tag blocks Morton-compressed? NOT a hint, for the same
  /// reason `iceberg` is not: it changes how the bytes decode, so a reader that
  /// disagrees with the writer reads garbage rather than reading slowly.
  bool morton{false};

  /// Is a key pinned to the 32 B sector its product names? NOT a hint either,
  /// and for the strongest form of the reason: it decides which slot holds the
  /// key, so a probe that disagrees with placement looks in the wrong 32 B.
  /// See molt_sector_slots.
  bool sector{false};

  /// the degree, straight out of lane 0. No pool access at all (item 51)
  __device__ edge_t degree(vertex_t v) const
  {
    return static_cast<edge_t>(molt_degree_of(descriptors[v]));
  }

  /// lane 1 is keys, not a locator. Must be tested before molt_height, which
  /// reads bits that a packed key owns. See the note above molt_degree_of for
  /// why the answer lives in lane 0 and cannot live anywhere else.
  __device__ bool is_inline(vertex_t v) const
  {
    return inline_low_degree && molt_is_inline_desc(descriptors[v]);
  }

  /// leaves are numbered below internal_base inside the 128 B class (decision B2)
  __device__ bool is_leaf_unit(molt_unit_t unit) const { return unit < layout.internal_base; }
};

/**
 * @brief The pool: three independent chunk lists, one per size class. Owning.
 *
 * A chunk is one 2 MB device allocation belonging to exactly one class. Chunks
 * are NOT contiguous with each other, not even within a class, which is the
 * point: a class that runs out appends one chunk, nothing already placed moves,
 * and no capacity has to be predicted (items 31, 31a-31f, decisions A7 and A8).
 * The waste is one partly filled chunk per class — 6 MB at any graph size —
 * instead of a fraction of the graph.
 *
 * Superseded by that: the earlier design was one allocation holding three
 * descending regions, where growing a class shifted every region below it and
 * rewrote every descriptor pointing into them. That O(V) update is the thing the
 * whole structure exists to avoid.
 *
 * A static build allocates exactly the chunks the counts require and fills them
 * in order, so it stays byte-exact and reproducible. Mutation appends chunks
 * (A8) and hands out blocks from a per-class bump cursor (F2). The two-head
 * free list (F1) is not wired yet: a promotion retires a block that this launch
 * must not reuse, and leaking it until the epoch heads land is correct, just
 * not tight. FIXME: pop retired -> available at launch boundaries (45i).
 */
template <typename vertex_t, typename edge_t>
class molt_pool_t {
 public:
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  // words in one chunk, so a chunk is exactly geometry::chunk_bytes
  static constexpr size_t chunk_words = geometry::chunk_bytes / sizeof(vertex_t);

  // NOTE 2026-10-02: one more initializer under MOLT_16B_LEAF, and `zeros` is
  // value-initialized rather than spelled out. rmm::device_uvector has no
  // default constructor, so a std::array of them has to name every element and
  // the list is the one place the class count cannot be a loop.
  // ORIGINAL: three initializers, and `zeros[molt_num_size_classes] = {0, 0, 0}`.
  explicit molt_pool_t(raft::handle_t const& handle)
    : chunk_bases_{{rmm::device_uvector<vertex_t*>(0, handle.get_stream()),
                    rmm::device_uvector<vertex_t*>(0, handle.get_stream()),
#ifdef MOLT_16B_LEAF
                    rmm::device_uvector<vertex_t*>(0, handle.get_stream()),
#endif
                    rmm::device_uvector<vertex_t*>(0, handle.get_stream())}},
      bump_(molt_num_size_classes, handle.get_stream())
  {
    uint64_t const zeros[molt_num_size_classes]{};
    raft::update_device(bump_.data(), zeros, molt_num_size_classes, handle.get_stream());
  }

  /**
   * @brief Allocate the chunks @p layout calls for and publish their bases.
   *
   * An empty class allocates nothing at all, which is why an unused class costs
   * zero rather than one chunk.
   */
  molt_pool_t(raft::handle_t const& handle, molt_class_layout_t layout) : molt_pool_t(handle)
  {
    layout_ = layout;

    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      std::vector<vertex_t*> bases(layout_.chunks[c]);
      chunks_[c].reserve(layout_.chunks[c]);

      for (molt_unit_t i = 0; i < layout_.chunks[c]; ++i) {
        chunks_[c].emplace_back(chunk_words, handle.get_stream());
        bases[i] = chunks_[c].back().data();
      }

      chunk_bases_[c].resize(bases.size(), handle.get_stream());
      raft::update_device(
        chunk_bases_[c].data(), bases.data(), bases.size(), handle.get_stream());

      host_bump_[c] = layout_.units[c];
    }

    raft::update_device(bump_.data(), host_bump_, molt_num_size_classes, handle.get_stream());
  }

  molt_class_layout_t const& layout() const { return layout_; }

  /// device bump cursors, one uint64 per class. The insert kernel atomicAdds.
  raft::device_span<uint64_t> bump()
  {
    return raft::device_span<uint64_t>(bump_.data(), bump_.size());
  }

  /**
   * @brief Grow class @p size_class until it can hold @p extra_units past the bump.
   *
   * Allocation order is free-list, bump, then NEW CHUNK (F2, A8). The free list
   * is not wired, so this is bump then chunk. A chunk is 2 MB; the waste is one
   * partly filled chunk per class at any graph size.
   */
  void ensure_units(raft::handle_t const& handle, uint32_t size_class, molt_unit_t extra_units)
  {
    auto const need = host_bump_[size_class] + extra_units;
    while (static_cast<molt_unit_t>(chunks_[size_class].size()) * geometry::units_per_chunk <
           need) {
      append_chunk(handle, size_class);
    }
  }

  /// Units of @p size_class the chunk table can name. A unit below this
  /// resolves to an address; at or above it there is no chunk to resolve
  /// through, so a mutation kernel must treat this as the hard ceiling on what
  /// its bump may hand out.
  /// the host's copy of the bump, valid after harvest_bump
  molt_unit_t host_bump(uint32_t size_class) const { return host_bump_[size_class]; }

  molt_unit_t capacity_units(uint32_t size_class) const
  {
    return static_cast<molt_unit_t>(chunks_[size_class].size()) *
           static_cast<molt_unit_t>(geometry::units_per_chunk);
  }

  /// copy device bump back. Synchronises: the next ensure_units reads host_bump_.
  void harvest_bump(raft::handle_t const& handle)
  {
    raft::update_host(host_bump_, bump_.data(), molt_num_size_classes, handle.get_stream());
    handle.sync_stream();  // host_bump_ is the input to ensure_units on the next batch
    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      if (host_bump_[c] > layout_.units[c]) { layout_.units[c] = host_bump_[c]; }
    }
  }

  void publish_bump(raft::handle_t const& handle)
  {
    raft::update_device(bump_.data(), host_bump_, molt_num_size_classes, handle.get_stream());
  }

  /**
   * @brief Hand @p units units of @p size_class back, starting at @p base.
   *
   * THE FREE LIST F2 ALWAYS SPECIFIED AND NOTHING EVER FILLED. Insert only ever
   * grows, so until molt_reclaim_edges there was no producer and leaking was
   * both correct and free. A reclaim retires whole levels, and a level is a
   * contiguous run of the one class partitioned vertices use, so a retired range
   * is already the exact shape a later level asks for.
   *
   * KEPT SORTED AND COALESCED HERE rather than searched for in take_retired,
   * because a vertex's levels were cut from one batch reservation and are
   * therefore neighbours in the pool. Merging on the way in is what turns the
   * several levels one hub gives back into a single run large enough to satisfy
   * a later batch, which is the difference between a free list that gets used
   * and one that only fragments.
   */
  void retire_units(uint32_t size_class, molt_unit_t base, molt_unit_t units)
  {
    if (units == 0) { return; }

    auto& free = retired_[size_class];
    auto const at =
      std::lower_bound(free.begin(),
                       free.end(),
                       base,
                       [](auto const& r, molt_unit_t b) { return r.first < b; });
    auto it = free.insert(at, std::make_pair(base, units));
    retired_units_[size_class] += units;

    // Merge with the neighbour below, then with the one above, so the list holds
    // no two ranges that touch.
    if (it != free.begin()) {
      auto prev = it - 1;
      if (prev->first + prev->second == it->first) {
        prev->second += it->second;
        it = free.erase(it) - 1;
      }
    }
    auto next = it + 1;
    if ((next != free.end()) && (it->first + it->second == next->first)) {
      it->second += next->second;
      free.erase(next);
    }
  }

  /**
   * @brief First fit @p units contiguous units of @p size_class from the retired
   *        list, splitting the range it comes out of.
   *
   * False means the caller falls through to the bump, which is the order (F2,
   * A8) gives: free list, bump, then a new chunk. Returning a bool rather than
   * folding the bump in here keeps the bump protocol exactly where it was — the
   * device cursor is advanced by a kernel because the tree path's kernels
   * atomicAdd the same word, and a host-side store over it would clobber them.
   */
  bool take_retired(uint32_t size_class, molt_unit_t units, molt_unit_t* base_out)
  {
    auto& free = retired_[size_class];
    for (size_t i = 0; i < free.size(); ++i) {
      if (free[i].second < units) { continue; }

      *base_out = free[i].first;
      if (free[i].second == units) {
        free.erase(free.begin() + static_cast<ptrdiff_t>(i));
      } else {
        free[i].first += units;
        free[i].second -= units;
      }
      retired_units_[size_class] -= units;
      return true;
    }
    return false;
  }

  /// Units of @p size_class sitting in the retired list, which is pool capacity
  /// a later level can take without moving the high-water mark.
  molt_unit_t retired_units(uint32_t size_class) const { return retired_units_[size_class]; }

  size_t number_of_chunks(uint32_t size_class) const { return chunks_[size_class].size(); }

  // One chunk, for a host reader. The device path never uses this — it resolves
  // units through molt_pool_view_t — but a validator has to get the bytes back
  // somehow, and copying a chunk at a time is how it does it.
  rmm::device_uvector<vertex_t> const& chunk(uint32_t size_class, size_t index) const
  {
    return chunks_[size_class][index];
  }

  molt_pool_view_t<vertex_t, edge_t> view() const
  {
    molt_pool_view_t<vertex_t, edge_t> pool{};
    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      pool.chunk_bases[c] =
        raft::device_span<vertex_t* const>(chunk_bases_[c].data(), chunk_bases_[c].size());
    }
    return pool;
  }

 private:
  // one vector of chunks per class; appending never touches an existing entry,
  // which is why nothing already placed has to move (A8)
  std::array<std::vector<rmm::device_uvector<vertex_t>>, molt_num_size_classes> chunks_{};

  // the device-visible array of the above's base pointers, which is what
  // molt_pool_view_t::at() indexes
  std::array<rmm::device_uvector<vertex_t*>, molt_num_size_classes> chunk_bases_;

  molt_class_layout_t layout_{};

  // F2. Class-relative unit where the next block of that class will be cut.
  // Starts at the build's used count so mutation never overwrites a live block.
  rmm::device_uvector<uint64_t> bump_;
  uint64_t host_bump_[molt_num_size_classes]{};

  // F1. Ranges molt_reclaim_edges gave back, sorted by base and never touching.
  // Host side because that is where every class-2 reservation is decided; see
  // retire_units.
  std::array<std::vector<std::pair<molt_unit_t, molt_unit_t>>, molt_num_size_classes> retired_{};
  molt_unit_t retired_units_[molt_num_size_classes]{};

  void append_chunk(raft::handle_t const& handle, uint32_t size_class)
  {
    chunks_[size_class].emplace_back(chunk_words, handle.get_stream());

    std::vector<vertex_t*> bases(chunks_[size_class].size());
    for (size_t i = 0; i < bases.size(); ++i) {
      bases[i] = chunks_[size_class][i].data();
    }

    chunk_bases_[size_class].resize(bases.size(), handle.get_stream());
    raft::update_device(
      chunk_bases_[size_class].data(), bases.data(), bases.size(), handle.get_stream());
    layout_.chunks[size_class] = static_cast<molt_unit_t>(bases.size());
  }
};

// ---------------------------------------------------------------------------
// The graph classes.
// ---------------------------------------------------------------------------

template <typename vertex_t, typename edge_t, bool multi_gpu, typename Enable = void>
struct molt_graph_meta_t;

// single-GPU version
template <typename vertex_t, typename edge_t, bool multi_gpu>
struct molt_graph_meta_t<vertex_t, edge_t, multi_gpu, std::enable_if_t<!multi_gpu>> {
  vertex_t number_of_vertices{};

  // Carried as a scalar for the same reason wt_csr_graph_meta_t carries it, and
  // MOLT makes the case stronger rather than weaker: no array size yields the
  // live edge count, since the pool is sized in blocks and a block may be
  // partly live. Recovering it means popcounting every leaf mask, which touches
  // one 32 B sector per 128 B block to use 4 bytes of it.
  //
  // A second source now exists and is not cheaper: summing lane 0 of every
  // descriptor. That is a pass over V instead of over E/31, which is better on
  // a sparse graph and worse on a dense one, and it still needs a device-wide
  // reduction and a host synchronisation. Callers ask for the edge count
  // constantly and it has to be O(1) for them.
  //
  // So it is supplied at build time and maintained incrementally, counting
  // APPLIED mask transitions and not requested ones: inserting an edge that
  // already exists leaves the masks untouched and must leave this untouched too
  // (item 13, R6b). Both recomputations stay available as oracles, and the
  // do_expensive_check path of the molt_graph_t constructor runs them against
  // each other — three independent numbers that must agree.
  edge_t number_of_edges{};

  graph_properties_t properties{};

  // Runtime switch (19-23). Off keeps today's layout so insert and the existing
  // tests are unchanged. On stores degree-1 (and degree-2 at int32) in lane 1
  // and allocates no leaf — the measurement the flag exists to take.
  bool inline_low_degree{false};

  // Requirement 136: did the build hash any vertex's leaves instead of indexing
  // them? Not a switch — a RECORD of what the build did, which is why it travels
  // with the graph rather than being passed per call. Insert and delete refuse a
  // graph carrying it, because a partitioned vertex has no index for them to
  // maintain (see molt_partitioned_height).
  bool has_partitioned{false};

  // Did placement give every key a second candidate bucket? Travels with the
  // graph because it decides where a key IS, not merely how fast it is found —
  // see molt_device_view_t::iceberg.
  bool has_iceberg{false};

  // Did placement pin each key to the sector its product names? Travels for the
  // same reason as has_iceberg. See molt_sector_slots.
  bool has_sector{false};

  // Deliberately EMPTY on MOLT, and its emptiness is a result rather than an
  // omission. CSR's segment offsets exist so a caller can launch three
  // differently shaped kernels over three degree ranges; MOLT's work partition
  // is the three size classes themselves, which are a placement property fixed
  // at build rather than a binning computed per launch, and are threshold-free
  // (item 31, contribution C18). A reader arriving from the CSR prims will look
  // for this field, so it is kept and explained instead of removed.
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
  std::optional<std::vector<vertex_t>> hypersparse_degree_offsets{std::nullopt};
};

// molt_graph_view_t is a non-owning MOLT graph class (note that molt_graph_t is an owning MOLT
// graph class)
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Enable = void>
class molt_graph_view_t;

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
class molt_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu, std::enable_if_t<!multi_gpu>>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  using geometry_type                         = molt_geometry_t<vertex_t, edge_t>;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = multi_gpu;

  molt_graph_view_t(raft::device_span<molt_descriptor_t const> descriptors,
                    molt_pool_view_t<vertex_t, edge_t> pool,
                    molt_class_layout_t layout,
                    molt_graph_meta_t<vertex_t, edge_t, multi_gpu> meta)
    : detail::graph_base_t<vertex_t, edge_t>(
        meta.number_of_vertices, meta.number_of_edges, meta.properties),
      descriptors_(descriptors),
      pool_(pool),
      layout_(layout),
      inline_low_degree_(meta.inline_low_degree),
      has_partitioned_(meta.has_partitioned),
      has_iceberg_(meta.has_iceberg),
      has_sector_(meta.has_sector),
      segment_offsets_(meta.segment_offsets),
      hypersparse_degree_offsets_(meta.hypersparse_degree_offsets)
  {
  }

  edge_t number_of_edges() const { return this->number_of_edges_; }

  // one 16 B descriptor per vertex; lane 0 is the degree, lane 1 the locator
  raft::device_span<molt_descriptor_t const> descriptors() const { return descriptors_; }

  // resolves a (size class, unit) pair to an address; pass BY VALUE into kernels
  molt_pool_view_t<vertex_t, edge_t> pool() const { return pool_; }

  // units and chunks per class, and where the internal nodes start inside the
  // 128 B class
  molt_class_layout_t const& layout() const { return layout_; }

  // what a kernel can be handed; this view itself cannot cross a launch
  bool inline_low_degree() const { return inline_low_degree_; }

  molt_device_view_t<vertex_t, edge_t> device_view() const
  {
    return molt_device_view_t<vertex_t, edge_t>{
      descriptors_, pool_, layout_, inline_low_degree_, has_iceberg_, growth_, ov_, morton_,
      has_sector_};
  }

  /// did the build hash any vertex's leaves? See molt_partitioned_height
  bool has_partitioned() const { return has_partitioned_; }

  /// did placement give every key a second candidate bucket? See molt_next_bucket
  bool has_iceberg() const { return has_iceberg_; }

  /// is a key pinned to the sector its product names? See molt_sector_slots
  bool has_sector() const { return has_sector_; }

  /// where a mutated vertex's levels past the first one live; empty until insert
  /// runs. Set by molt_insert_edges, which owns the arrays it points into.
  molt_growth_view_t const& growth() const { return growth_; }
  void set_growth(molt_growth_view_t g) { growth_ = g; }

  /// the tag directories, empty unless insert built them. See
  /// molt_overflow_view_t for why dropping this is always safe.
  molt_overflow_view_t const& overflow() const { return ov_; }
  void set_overflow(molt_overflow_view_t o, bool morton)
  {
    ov_     = o;
    morton_ = morton;
  }

  // Always std::nullopt; see molt_graph_meta_t::segment_offsets for why that is
  // the answer and not a missing feature.
  std::optional<std::vector<vertex_t>> const& local_edge_partition_segment_offsets() const
  {
    return segment_offsets_;
  }

 private:
  raft::device_span<molt_descriptor_t const> descriptors_{};
  molt_pool_view_t<vertex_t, edge_t> pool_{};
  molt_class_layout_t layout_{};
  bool inline_low_degree_{false};
  bool has_partitioned_{false};
  bool has_iceberg_{false};
  bool has_sector_{false};
  bool morton_{false};
  molt_growth_view_t growth_{};
  molt_overflow_view_t ov_{};

  std::optional<std::vector<vertex_t>> segment_offsets_{};
  std::optional<std::vector<vertex_t>> hypersparse_degree_offsets_{};
};

// molt_graph_t is an owning MOLT graph class (note that molt_graph_view_t is a non-owning MOLT
// graph class)
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Enable = void>
class molt_graph_t;

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
class molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu, std::enable_if_t<!multi_gpu>>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  using geometry_type                         = molt_geometry_t<vertex_t, edge_t>;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = multi_gpu;

  molt_graph_t(raft::handle_t const& handle)
    : detail::graph_base_t<vertex_t, edge_t>(),
      descriptors_(0, handle.get_stream()),
      pool_(handle),
      growth_rows_(0, handle.get_stream()),
      ov_words_(0, handle.get_stream()),
      deep_levels_(0, handle.get_stream())
  {
  }

  molt_graph_t(raft::handle_t const& handle,
               rmm::device_uvector<molt_descriptor_t>&& descriptors,
               molt_pool_t<vertex_t, edge_t>&& pool,
               molt_graph_meta_t<vertex_t, edge_t, multi_gpu> meta,
               bool do_expensive_check = false);

  edge_t number_of_edges() const { return this->number_of_edges_; }

  molt_pool_t<vertex_t, edge_t>& pool() { return pool_; }
  molt_pool_t<vertex_t, edge_t> const& pool() const { return pool_; }

  rmm::device_uvector<molt_descriptor_t>& descriptors() { return descriptors_; }
  rmm::device_uvector<molt_descriptor_t> const& descriptors() const { return descriptors_; }

  void add_number_of_edges(edge_t n) { this->number_of_edges_ += n; }

  bool inline_low_degree() const { return inline_low_degree_; }

  molt_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> view() const
  {
    auto v = molt_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu>(
      raft::device_span<molt_descriptor_t const>(descriptors_.data(), descriptors_.size()),
      pool_.view(),
      pool_.layout(),
      molt_graph_meta_t<vertex_t, edge_t, multi_gpu>{this->number_of_vertices(),
                                                     this->number_of_edges(),
                                                     this->properties_,
                                                     inline_low_degree_,
                                                     has_partitioned_,
                                                     has_iceberg_,
                                                     has_sector_,
                                                     segment_offsets_,
                                                     hypersparse_degree_offsets_});
    v.set_growth(growth_view());
    v.set_overflow(overflow_view(), has_morton_);
    return v;
  }

  /// Levels past the first, for the vertices that have any. Empty until insert
  /// grows one, and a null `index` is what makes an unmutated graph read nothing —
  /// see molt_growth_view_t.
  molt_growth_view_t growth_view() const
  {
    return molt_growth_view_t{growth_rows_.size() == 0 ? nullptr : growth_rows_.data(),
                              molt_row_slots,
                              deep_levels_.size() == 0 ? nullptr : deep_levels_.data()};
  }

  rmm::device_uvector<molt_level_t>& growth_rows() { return growth_rows_; }

  /// The tag directories. Empty unless `--directory` armed insert, and a null
  /// `rows` is what makes every reader take the level walk instead — see
  /// molt_overflow_view_t.
  molt_overflow_view_t overflow_view() const
  {
    return molt_overflow_view_t{
      ov_words_.size() == 0 ? nullptr : const_cast<molt_overflow_word_t*>(ov_words_.data()),
      ov_words_.size()};
  }

  rmm::device_uvector<molt_overflow_word_t>& overflow_words() { return ov_words_; }

  /// Are the directory's tag blocks Morton-compressed? See
  /// molt_device_view_t::morton for why this one is not a hint.
  bool has_morton() const { return has_morton_; }
  void set_has_morton(bool m) { has_morton_ = m; }

  /// May insert maintain the overflow words for the vertices it grows? INTENT, carried
  /// on the graph because the flag is set at creation while the only code that
  /// acts on it runs in insert. Unlike has_partitioned this is safe to flip on a
  /// live graph in either direction: turning it off strands a directory that
  /// every reader is already free to ignore, and turning it on builds one at the
  /// next spill from keys the vertex already holds.
  bool has_directory() const { return has_directory_; }
  void set_has_directory(bool d) { has_directory_ = d; }

  /**
   * @brief Did the build hash any vertex's leaves? (requirement 136)
   *
   * A RECORD, not a hint: a partitioned vertex has no index, so there is no
   * slower-but-correct path to fall back to. Insert and delete therefore REFUSE
   * a graph carrying this rather than clearing it, which is what makes phase 1
   * safe to ship without a write path.
   */
  bool has_partitioned() const { return has_partitioned_; }
  void set_has_partitioned(bool p) { has_partitioned_ = p; }

  /// Same asymmetry again, and the strongest case of it: this decides which
  /// bucket holds a key, so a reader disagreeing with the build does not read
  /// slowly, it answers wrongly. See molt_next_bucket.
  bool has_iceberg() const { return has_iceberg_; }
  void set_has_iceberg(bool i) { has_iceberg_ = i; }

  /// Is a key pinned to the sector its product names? Not a hint either, and for
  /// the same reason: it decides which slot holds the key. See molt_sector_slots.
  bool has_sector() const { return has_sector_; }
  void set_has_sector(bool s) { has_sector_ = s; }

  /**
   * @brief May insert walk a whole lap of a level instead of stopping at four buckets?
   *
   * INSERT-TIME INTENT, so it sits on the graph rather than in the device view:
   * the reader already walks a lap (molt_level_resume_thread), so turning this on
   * cannot make a probe disagree with placement, and turning it off later leaves
   * every key already placed exactly where a reader looks for it.
   *
   * What it buys is density. A key gives up on a level after molt_level_window
   * buckets even when that level has free slots further round, which is the one
   * reason the vertex-wide budget in molt_partition_admits and a per-key claim
   * disagree. A lap refuses a key only when the level is genuinely full, so
   * levels fill as densely as the build fills them and the level count drops.
   *
   * What it costs is that one key's insert stops being a fixed 512 B burst and
   * becomes proportional to the level's bucket count, which is worst on the hubs
   * where insert throughput matters most. The two pull opposite ways — apply
   * slower, lookup faster from a shallower structure — so this exists to be
   * MEASURED rather than chosen, and defaults off.
   */
  bool has_cyclic() const { return has_cyclic_; }
  void set_has_cyclic(bool c) { has_cyclic_ = c; }

  /**
   * @brief Group a batch by target bucket instead of paying per key?
   *
   * WHAT IT FIXES. Insert and delete both walk one key at a time, so a batch of
   * N keys makes N independent bucket fetches even where many of them want the
   * same 128 B. At 80% of rmat s23 that is about 22 victims per bucket, and
   * delete measured 1101 ms against Hornet's 638 ms, which sorts its batch once
   * and then makes a single compacting pass. The per-key shape is right for a
   * streaming mutation and wrong for a bulk one.
   *
   * WHAT IT DOES. Sorts the batch by the level-0 home bucket, which also groups
   * it by vertex since a bucket belongs to one vertex, then gives one thread a
   * whole group: it reads that bucket once and settles every key in the group
   * against it. Keys the home bucket cannot settle fall through to the ordinary
   * per-key path, so the grouped pass is an accelerator and never the only
   * mechanism — which is what keeps it safe, since the fall-through is the code
   * that has always been correct.
   *
   * WHY THE FALL-THROUGH IS SMALL. A probe ends at its first bucket 97.5% of the
   * time, so the home bucket is where the overwhelming majority of keys are
   * found on delete and placed on insert. The grouping captures that majority
   * and leaves the tail to the walk.
   *
   * Defaults OFF: it is a second code path over the same invariants and it has
   * to earn its way in on measurement, not on argument.
   */
  bool has_batch_insert() const { return has_batch_insert_; }
  void set_has_batch_insert(bool b) { has_batch_insert_ = b; }

  bool has_batch_delete() const { return has_batch_delete_; }
  void set_has_batch_delete(bool b) { has_batch_delete_ = b; }

  /**
   * @brief May insert carry a vertex's level count past what the height field encodes?
   *
   * INSERT-TIME INTENT, carried on the graph like has_cyclic: the flag is set at
   * creation while the only code that acts on it runs in insert. Off, the cap is
   * molt_level_codes and the side store is never touched, so the graph is byte-for-byte
   * the original. On, insert publishes the sentinel height (molt_levels_elsewhere) for
   * any vertex past molt_max_inline_levels and stores the true count in deep_levels_,
   * raising the cap to molt_max_levels. Safe to flip on an empty graph; flipping it on a
   * populated one only changes what FUTURE spills may do. See molt_growth_view_t::deep.
   */
  bool allow_deep_levels() const { return allow_deep_levels_; }
  void set_allow_deep_levels(bool d) { allow_deep_levels_ = d; }

  /// The true level count of every vertex whose height carries the sentinel, keyed by
  /// its head row. Empty unless allow_deep_levels is on and insert grew a vertex past
  /// molt_max_inline_levels; molt_insert_edges owns resizing it. See molt_growth_view_t::deep.
  rmm::device_uvector<uint8_t>& deep_levels() { return deep_levels_; }
  rmm::device_uvector<uint8_t> const& deep_levels() const { return deep_levels_; }

 private:
  rmm::device_uvector<molt_descriptor_t> descriptors_;
  molt_pool_t<vertex_t, edge_t> pool_;
  rmm::device_uvector<molt_level_t> growth_rows_;
  rmm::device_uvector<molt_overflow_word_t> ov_words_;
  rmm::device_uvector<uint8_t> deep_levels_;
  bool inline_low_degree_{false};
  bool has_partitioned_{false};
  bool has_iceberg_{false};
  bool has_sector_{false};
  bool has_cyclic_{false};
  bool has_batch_insert_{false};
  bool has_batch_delete_{false};
  bool has_morton_{false};
  bool has_directory_{false};
  bool allow_deep_levels_{false};

  // both always std::nullopt on MOLT; see molt_graph_meta_t::segment_offsets
  std::optional<std::vector<vertex_t>> segment_offsets_{};
  std::optional<std::vector<vertex_t>> hypersparse_degree_offsets_{};
};

}  // namespace cugraph
