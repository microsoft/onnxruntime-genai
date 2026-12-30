// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// C ABI of libqwen4_plane (the CUDA data plane of the Qwen3.8-Flash CUDA-graph stack). The library is loaded at run time
// by the core GenAI library, which therefore never links the CUDA runtime. This header is included by both sides: the
// CUDA translation unit (qwen4_plane.cu) and the host loader (src/models/qwen4_graph_plane.h), so the structure layout
// and the function list cannot drift apart. It must stay plain C-compatible (no GenAI or CUDA includes).
#pragma once

#include <stddef.h>
#include <stdint.h>

// 3: prep and ple_rows return the CUDA error of the staged PLE path (they returned void); attach/detach were added.
// 4: required state/ctl buffer grew from 14 to 15 int64 words (word 14 carries active verify row count).
#define QWEN4_PLANE_ABI_VERSION 4

// The number of int64 words the `state` buffer of prep (the `ctl` buffer of a fold) must have room for; a larger buffer is fine.
// The kernels of the plane keep their words in 0..6, words 8 to 13 hold the draft tokens of rows 2 to 7 of a fold, and word 14
// (QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD) carries the active verify row count of a fold (the layout is in qwen4_plane.cu). With a
// staged PLE table (see prep below) row 0 of a fold (pos_add == 0, tok_ptr == state, pos_ptr == state + 1) copies words 0..13
// to the host in one go, and folded prep (pos_add in [-8, -2], prep_fold_async, prep_batched) reads all 15 words (0..14). The
// library is given the buffer as a pointer and cannot check its size: a smaller buffer is an out-of-bounds read of the device
// allocation.
#define QWEN4_PLANE_STATE_MIN_WORDS 15

// The encoding of the shard bytes of a PLE table, kept in bits 8..15 of Qwen4PleParams::pad_ (see below).
typedef enum Qwen4PlanePleFormat {
  // FP8 E4M3 codes times Qwen4PleParams::scale when it is positive, int8 values times -scale when it is negative
  // (QWEN4_PLANE_CAP_INT8_PLE). A head of a row is head_dim bytes. Every table that predates the field has this format.
  QWEN4_PLANE_PLE_FORMAT_LEGACY = 0,
  // GGUF IQ4_NL blocks (QWEN4_PLANE_CAP_IQ4_NL_PLE): 32 values in 18 bytes, a little-endian fp16 scale d and 16 bytes whose
  // low nibbles index values 0..15 and whose high nibbles index values 16..31 of the block in the IQ4_NL table; a value is
  // d * table[index]. A head of a row is head_dim / 32 blocks, and the scale field is ignored.
  QWEN4_PLANE_PLE_FORMAT_IQ4_NL = 1,
  // GGUF Q8_0 blocks (QWEN4_PLANE_CAP_Q8_0_PLE): 32 values in 34 bytes, a little-endian fp16 scale d and 32 int8 values q; a
  // value is d * q. A head of a row is head_dim / 32 blocks, and the scale field is ignored.
  QWEN4_PLANE_PLE_FORMAT_Q8_0 = 2,
} Qwen4PlanePleFormat;

// The bits of Qwen4PleParams::pad_, which is not padding: QWEN4_PLANE_PLE_STAGED marks a "staged" table, one the GPU cannot
// address, whose rows the host gathers (see prep below), bits 8..15 hold the Qwen4PlanePleFormat of the shards, and the other
// bits are zero. The format of every table that predates the field is the legacy 0, so a word of 0 or 1 keeps its meaning.
// The loader writes another format only for a library that reports its capability: a library without it would take every
// word but 1 for a resident table and decode the blocks as FP8 rows of head_dim bytes.
#define QWEN4_PLANE_PLE_STAGED 0x1
#define QWEN4_PLANE_PLE_FORMAT_SHIFT 8
#define QWEN4_PLANE_PLE_FORMAT_MASK 0xFF
#define QWEN4_PLANE_PLE_FORMAT_OF(pad) (((pad) >> QWEN4_PLANE_PLE_FORMAT_SHIFT) & QWEN4_PLANE_PLE_FORMAT_MASK)
#define QWEN4_PLANE_PLE_PAD_OF_FORMAT(format) ((int)(format) << QWEN4_PLANE_PLE_FORMAT_SHIFT)

// Host-registered PLE (per-layer embedding) table description, copied to the device once. The library trusts the loader
// for its invariants and does not validate them (ParseQwen4PleDescription enforces them): 1 <= n_heads <= 32,
// n_heads * head_dim <= 3072 (one 1024-thread block gathers a row, and a staged row must fit an 8192-byte ring slot),
// 0 <= heads_per_ngram <= n_heads, vocab[h] > 0 with the rows of every head inside the shards, 1 <= n_shards <= 256 with
// ascending shard_end, a non-null shard_ptr for every shard, a format of pad_ that the library reports the capability of,
// and a head_dim that is a multiple of 32 for the GGUF formats.
typedef struct Qwen4PleParams {
  int n_heads, head_dim, heads_per_ngram, n_shards;
  long long mult[4];
  long long vocab[32];
  long long offset[32];
  long long shard_end[256];
  const unsigned char* shard_ptr[256];
  // Dequantisation scale of the shard bytes of the legacy format, which are FP8 E4M3 when it is positive. A negative value
  // marks INT8 shards whose scale is |scale| (QWEN4_PLANE_CAP_INT8_PLE); a library without that capability would decode them
  // as FP8. The GGUF formats keep a scale in every block and ignore this one (the loader sets it to 1).
  float scale;
  int pad_;  // QWEN4_PLANE_PLE_STAGED and the Qwen4PlanePleFormat (see above)
  long long eos;
  long long capacity;
} Qwen4PleParams;

#ifdef __cplusplus
// The structure crosses the module boundary by layout, so a change to it must bump QWEN4_PLANE_ABI_VERSION.
static_assert(sizeof(void*) != 8 || sizeof(Qwen4PleParams) == 4680, "Qwen4PleParams layout changed");
static_assert(sizeof(void*) != 8 || offsetof(Qwen4PleParams, shard_ptr) == 2608, "Qwen4PleParams layout changed");
static_assert(sizeof(void*) != 8 || offsetof(Qwen4PleParams, pad_) == 4660, "Qwen4PleParams layout changed");
static_assert(sizeof(void*) != 8 || offsetof(Qwen4PleParams, eos) == 4664, "Qwen4PleParams layout changed");
static_assert(sizeof(void*) != 8 || offsetof(Qwen4PleParams, capacity) == 4672, "Qwen4PleParams layout changed");
#endif

// Physical layout of the state of a CausalConvWithState replay (Qwen4StateReplayDesc::kind 1; `layout` is ignored by the other
// kinds). The state of one slot holds channel_count channels of state_width positions in either order. Zero is the
// channel-first layout, which is what every plane that predates the field assumes (the field was tail padding that the host
// zeroed), so a descriptor that never sets it keeps its meaning. The history-first layout needs a plane that reports
// QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY; the plane reads the `value` input as [capacity, channel_count] in both layouts.
typedef enum Qwen4PlaneConvStateLayout {
  // [channel_count, state_width]: (channel, position) is at channel * state_width + position
  QWEN4_PLANE_CONV_STATE_CHANNEL_FIRST = 0,
  // [state_width, channel_count]: (channel, position) is at position * channel_count + channel
  QWEN4_PLANE_CONV_STATE_HISTORY_FIRST = 1,
} Qwen4PlaneConvStateLayout;

// Device descriptor for compact state-update replay (GatedDeltaNet, CausalConvWithState, PackedSparseAttentionIndexer).
typedef struct Qwen4StateReplayDesc {
  const void* source_state;
  void* destination_state;
  const void* value;
  const float* decay;
  const float* key;
  const float* delta;
  const void* source_aux_state;
  void* destination_aux_state;
  const int32_t* source_lengths;
  int32_t* destination_lengths;
  uint64_t channel_count;
  uint64_t state_width;
  uint64_t key_width;
  uint64_t key_head_count;
  uint64_t state_capacity;
  uint64_t aux_capacity;
  uint32_t capacity;
  uint32_t kept_count;
  uint32_t element_size;
  uint32_t compress_ratio;
  uint32_t kind;
  uint32_t layout;  // a Qwen4PlaneConvStateLayout, for kind 1 (it took the place of the 4 bytes of tail padding)
} Qwen4StateReplayDesc;

// The new field must not have changed the size of the descriptor that a plane built before it reads: every LP64 and LLP64
// target lays the 10 pointers, the 6 uint64_t and the 6 uint32_t (this one included; without it there were 5 of them and 4
// bytes of tail padding) out in 152 bytes, with `layout` in the last 4 bytes. This header is compiled into both the plane and
// the host loader, so neither side can drift from the other.
#ifdef __cplusplus
static_assert(sizeof(void*) != 8 || sizeof(Qwen4StateReplayDesc) == 152, "Qwen4StateReplayDesc must keep its 152 bytes");
static_assert(sizeof(void*) != 8 || offsetof(Qwen4StateReplayDesc, kind) == 144, "kind must stay where the planes read it");
static_assert(sizeof(void*) != 8 || offsetof(Qwen4StateReplayDesc, layout) == 148, "layout must take the former tail padding");
#else
_Static_assert(sizeof(void*) != 8 || sizeof(Qwen4StateReplayDesc) == 152, "Qwen4StateReplayDesc must keep its 152 bytes");
_Static_assert(sizeof(void*) != 8 || offsetof(Qwen4StateReplayDesc, layout) == 148, "layout must take the former tail padding");
#endif

// Limits of the compact state-update replay kernels (k_replay_gdn, k_replay_generic). The plane sizes its shared tiles and its
// grid from them and the host checks every replay descriptor against them while it builds it (ValidateQwen4ReplayDescriptor),
// so a geometry the kernels cannot hold fails the model load instead of silently corrupting the recurrent state.
#define QWEN4_PLANE_MAX_REPLAY_TRANSITIONS 8  // transitions one replay keeps: the capacity of the state_update outputs
#define QWEN4_PLANE_MAX_REPLAY_KEY_WIDTH 256  // GatedDeltaNet key width: a row of the key tile (a multiple of 4: float4 loads)
#define QWEN4_PLANE_REPLAY_ROWS_PER_BLOCK 32  // value rows of a GatedDeltaNet state one thread block of k_replay_gdn replays
// Thread blocks per value head of a state of `width` >= 1 value rows: ceil(width / QWEN4_PLANE_REPLAY_ROWS_PER_BLOCK).
// The kernel counts them in int and the host in uint64_t; the state can be INT32_MAX rows tall, where the usual
// (width + rows - 1) / rows overflows an int.
#define QWEN4_PLANE_REPLAY_BLOCKS_PER_HEAD(width) (1 + ((width) - 1) / QWEN4_PLANE_REPLAY_ROWS_PER_BLOCK)

// Optional exports "qwen4_plane_dflash_select" and "qwen4_plane_replay_state_updates": a library that predates them lacks the
// symbols, the loader leaves the pointers null, and the host then selects the draft chain itself and refuses compact state
// updates. Both return 0 or a cudaError_t, including the error of their own launch; cudaErrorInvalidValue comes before anything
// is launched, for the arguments named below.
//
// dflash_select walks the lattice of the drafter on the device: step s takes the best-scoring of the top_k candidates of the
// branch that step s - 1 chose (branch 0 for s = 0) and writes the token id to control word {2, 8, 9, 10, 11, 12, 13}[s]. The
// candidates are [drafts, top_k] int32 and the scores [drafts, top_k, top_k] float (the row of step s is that of the branch
// chosen before it); a tie takes the first of the best. drafts has to be in [1, 7], top_k at least 1, no pointer null.
typedef int (*Qwen4PlaneDflashSelectFn)(void* stream, const void* candidates, const void* scores, void* control, int drafts,
                                        int top_k);
// Extended dflash_select that passes the adaptive active-verify-row request directly as a kernel argument
// (packed_req < 0 selects rows on device, packed_req > 0 clears control word 14 to 0, packed_req == 0 reads word 14),
// avoiding per-round H2D memcpys. In either request path, bits 0..7 of the negated request carry the cap, bits 8..15
// the floor, and bits 16..27 param_milli in thousandths: the cost of each verify row past the first, as a fraction of a
// single-row step, for raw_rate and cal_rate, or the scale of the measured T(t) / T(2) - 1 latency curve for cal_curve.
// A param_milli of 0 selects the built-in default (a 0.065 row cost or a 1.0 curve scale); the GenAI host never
// sends 0.
// The rule mode in bits 28..30 is 0 for raw_rate, 1 for cal_rate, and 2 for cal_curve. Modes 1 and 2 require
// QWEN4_PLANE_CAP_DFLASH_RULE_MODE and top_k=16.
typedef int (*Qwen4PlaneDflashSelectReqFn)(void* stream, const void* candidates, const void* scores, void* control,
                                           int drafts, int top_k, int64_t packed_req);
// select_draft_inputs (optional export) fills the packed inputs of a drafter step whose committed row count r is only
// known on the device: r is control word 6 plus 1, clamped to [1, count]. It copies the r-th of `count` consecutive
// templates of `words` int32 each to `destination`, and overwrites the first int64 with the pending token, control word
// 0. The templates are pinned host or device memory and must stay unchanged until the kernel has run. words has to be
// in [2, 512].
typedef int (*Qwen4PlaneSelectDraftInputsFn)(void* stream, void* destination, const void* templates, int words,
                                             int count, const void* control);
// start_draft (optional export) begins a drafter step behind a verify step whose number r of committed rows only the
// device knows: r is control word 6 plus 1, clamped to [1, rows]. In one launch it does what select_draft_inputs does
// and copies the features of the r rows to the drafter's input; the rows of the input after them are undefined.
typedef struct Qwen4DraftStart {
  const void* features;  // [rows, feature_bytes]: of the verified rows
  void* draft_features;  // [rows, feature_bytes]
  size_t feature_bytes;  // a multiple of 16
  void* inputs;          // the destination, the templates (one per row count) and the words of select_draft_inputs
  const void* templates;
  int32_t words;
  int32_t rows;  // 1 .. QWEN4_PLANE_MAX_PREP_ROWS
  // [rows], optional: where the KV cache of the target holds the accepted rows, relative to the length before the step.
  // walk_tree fills it, since a drafter that reads that cache runs before tree_gather_rows compacts it.
  int32_t* kv_rows;
} Qwen4DraftStart;
typedef int (*Qwen4PlaneStartDraftFn)(void* stream, const Qwen4DraftStart* draft, const void* control);
// store_int32 (optional export) writes one int32 from a kernel. A copy of that size would make the GPU switch to its
// copy engine and back in the middle of a step.
typedef int (*Qwen4PlaneStoreInt32Fn)(void* stream, void* destination, int32_t value);
// store_words (optional export) writes up to 32 int32 the same way.
#define QWEN4_PLANE_MAX_STORE_WORDS 32
typedef int (*Qwen4PlaneStoreWordsFn)(void* stream, void* destination, const int32_t* values, int count);
// submit (optional export) hands the work queued on `stream` to the GPU, which a Windows driver may hold back until the
// next query or synchronization. Returns 0 or a cudaError_t; unfinished work is not an error.
typedef int (*Qwen4PlaneSubmitFn)(void* stream);

// replay_state_updates keeps the first kept_count (1 .. QWEN4_PLANE_MAX_REPLAY_TRANSITIONS) transitions of the state updates
// of a verify step. descs holds fast_count GatedDeltaNet descriptors (kind 2) followed by generic_count descriptors of the
// other kinds (1 = CausalConvWithState, 4 = PackedSparseAttentionIndexer; the Snapshot kind 3 of the host is not replayed by
// the plane). Every GatedDeltaNet descriptor gets fast_blocks_per_descriptor thread blocks, which have to cover its
// heads * QWEN4_PLANE_REPLAY_BLOCKS_PER_HEAD(state_width) blocks. kept_count replaces the one of every descriptor.
// Negative counts, a missing block budget for GatedDeltaNet descriptors, a null descs and a kept_count out of range are
// refused: a call that would skip its work and report success would leave the destination state stale. What the descriptors
// hold lives on the device and cannot be checked by the plane; the host validates it while it builds them
// (ValidateQwen4ReplayDescriptor).
typedef int (*Qwen4PlaneReplayStateUpdatesFn)(void* stream, const void* descs, int fast_count, int generic_count,
                                              int fast_blocks_per_descriptor, int kept_count);

// Speculative-tree commit (optional exports "qwen4_plane_tree_gather_rows" and "qwen4_plane_tree_pool_index_keys"). A
// tree verify step writes every per-row result (compact captures, QSA KV rows, drafter features) at its row; once the
// walk accepted a root-to-leaf path, tree_gather_rows moves path[i] to row i so the accepted rows form the prefix the
// replay and the drafter expect, and tree_pool_index_keys re-pools the QSA index-key blocks the path closed (a tree
// verify pools them in row order).
#define QWEN4_PLANE_MAX_TREE_ROWS 32
typedef struct Qwen4TreeRowsDesc {
  void* base;           // row 0 of the first row set
  uint64_t row_stride;  // bytes between consecutive rows of a set
  uint64_t row_bytes;   // bytes of a row to move (a multiple of 4)
  uint64_t set_count;   // independent row sets (for example KV heads), >= 1
  uint64_t set_stride;  // bytes between row sets
  // 1: the rows of a set are positions, offset by the committed length the call passes (KV caches)
  uint32_t positional;
  uint32_t reserved;
} Qwen4TreeRowsDesc;
// path: kept (1 .. QWEN4_PLANE_MAX_TREE_ROWS) host rows, path[0] = 0 and strictly increasing (topological rows), so the
// copies run in ascending order and each reads a row none of them has written yet. Returns 0 or a cudaError_t.
typedef int (*Qwen4PlaneTreeGatherRowsFn)(void* stream, const void* descs, int count, const int32_t* path, int kept,
                                          int64_t row_offset);
typedef struct Qwen4TreePoolDesc {
  float* index_key;        // pooled index keys of the slot, [state_capacity, 128] float (shared by the banks)
  const float* buffer;     // raw keys of the source bank's incomplete block, [aux rows, 128] float
  const int32_t* lengths;  // source bank index lengths: committed blocks, buffered tokens
  const float* raw_keys;   // compacted capture rows: raw keys of the accepted path, [capacity, 128] float
  const float* knorm;      // key RMSNorm weight, [128] float
  const float* cos;        // rotary tables, [positions, width] float
  const float* sin;
  int32_t width;  // rotary width (leading channels)
  float epsilon;
  int32_t state_capacity;
  int32_t reserved;
} Qwen4TreePoolDesc;
// Pools, normalizes and rotates (the arithmetic of the target's indexer) every block that the first `kept` raw keys
// close after the buffered tokens, writing index_key[committed + k]. Returns 0 or a cudaError_t.
typedef int (*Qwen4PlaneTreePoolIndexKeysFn)(void* stream, const void* descs, int count, int kept);

// Tree-verify row preparation with a staged (host-gathered) PLE table (optional export "qwen4_plane_prep_tree_staged").
// Row r is token tokens[r] at position state[1] + depths[r] whose n-gram context is the one its parent row produced
// (row 0: ctx_in); parents[0] = -1 and parents[r] < r. One synchronizing read of state[1] and ctx_in serves every row
// (a per-row prep reads its token, position and context back from the device), the rows' table rows are gathered on the
// host, and one launch per row writes input_ids / position_ids / ctx_out / ple at the given byte strides (row 0 also
// writes `committed`). Returns cudaErrorNotSupported when the table is not staged (rows are then prepared one by one),
// otherwise 0 or a cudaError_t.
typedef int (*Qwen4PlanePrepTreeStagedFn)(void* stream, const void* P, int rows, const int64_t* tokens,
                                          const int32_t* parents, const int32_t* depths, const void* ctx_in,
                                          void* ctx_out, size_t ctx_stride, void* input_ids, void* position_ids,
                                          void* committed, void* past_pos, void* ple_out, size_t ple_stride,
                                          void* state);

// A tree-verify step without copies (optional exports "qwen4_plane_prep_tree" and "qwen4_plane_publish_tree"): its inputs
// are kernel arguments, and a kernel writes its results to host memory. Around a small copy the device can be idle for tens
// of microseconds, because another engine executes it.
typedef struct Qwen4TreeStep {
  int64_t length;           // committed tokens: the position of row 0
  int64_t context[2];       // the two committed tokens before row 0, the older one first
  int32_t rows;             // 1 .. QWEN4_PLANE_MAX_TREE_ROWS
  int32_t active_rows;      // for control word QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD; 0 when all rows count
  int32_t pending_updates;  // for Qwen4TreeStepBuffers::pending_updates
  int32_t reserved;
  int32_t tokens[QWEN4_PLANE_MAX_TREE_ROWS];
  int32_t parents[QWEN4_PLANE_MAX_TREE_ROWS];  // parents[0] = -1, otherwise 0 <= parents[r] < r
  int32_t depths[QWEN4_PLANE_MAX_TREE_ROWS];   // depths[0] = 0, otherwise depths[parents[r]] + 1
} Qwen4TreeStep;
typedef struct Qwen4TreeStepBuffers {
  int64_t* state;            // the control words of the slot
  int64_t* ctx_commit;       // [2]: receives Qwen4TreeStep::context
  int64_t* ctx_out;          // [rows, 2]: the context after each row
  int64_t* input_ids;        // [rows]
  int64_t* position_ids;     // [rows]
  int32_t* tree_parents;     // [rows], or null when the target takes none (a chain: parents[r] = r - 1)
  int32_t* committed;        // [1]: receives the committed length
  int64_t* past_pos;         // as for prep
  void* ple_out;             // [rows, PLE width] bfloat16
  int32_t* pending_updates;  // [1], or null when the target defers no state updates
} Qwen4TreeStepBuffers;
// Prepares the rows of a tree and the control words 0 (the token of row 0), 1 (the committed length), 3 (1: the graph does
// not commit a prefix) and QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD in one launch. Returns cudaErrorNotSupported for a staged PLE
// table (see prep_tree_staged), cudaErrorInvalidValue for a malformed tree, otherwise 0 or a cudaError_t.
typedef int (*Qwen4PlanePrepTreeFn)(void* stream, const void* P, const Qwen4TreeStep* step,
                                    const Qwen4TreeStepBuffers* buffers);
// A tree that a drafter left in device memory: node i is row i + 1. The nodes come best first, each one behind its parent.
typedef struct Qwen4DraftedTree {
  const int32_t* tokens;   // [nodes]
  const int32_t* parents;  // [nodes]: the row of the parent, 0 .. i
  const float* log_probs;  // [nodes]: of the path to the node; read with a row_cost only
  int32_t nodes;           // 1 .. rows - 1 of the step
  int32_t min_nodes;       // kept whatever their probabilities
  float row_cost;          // 0 keeps all nodes, else the n best with the largest (1 + sum of exp(log_probs)) / (1 + n * row_cost)
  int32_t reserved;
  struct Qwen4TreeRows* device_rows;  // if not null, device memory that receives the rows as build_tree writes them
  int32_t* result;                    // host memory that the device can write, [1 + 2 * rows]: the nodes kept (-1 for a parent that is not a
                                      // row before its node, which leaves the root alone), the tokens and the parents of the rows
} Qwen4DraftedTree;
// prep_tree for a drafted tree (optional export "qwen4_plane_prep_drafted_tree"), so the verify step can be enqueued behind the
// drafter without a read back. `step` gives the length, the context, the rows, pending_updates and the token of row 0; the
// rest comes from `tree`. The rows after the tree repeat row 0 below the root; with a row_cost they are not active rows. The
// host may read tree->result once publish_tree has stored the sequence number of the step.
typedef int (*Qwen4PlanePrepDraftedTreeFn)(void* stream, const void* P, const Qwen4TreeStep* step,
                                           const Qwen4DraftedTree* tree, const Qwen4TreeStepBuffers* buffers);
// Follows the target graph of a tree step: accumulates the status words like or_status, sets the control words 3 and
// QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD back to 0, and writes the int64 words result[1] = control word 5, result[2 + r] =
// next_tokens[r] for r < rows, and last result[0] = sequence. `result` is host memory that the device can write: the
// caller polls result[0] after it has submitted the work of the stream (see submit). A library without the export
// submit does that itself. Returns 0 or a cudaError_t.
typedef int (*Qwen4PlanePublishTreeFn)(void* stream, const void* status, int status_count, void* state,
                                       const void* next_tokens, int rows, void* result, int64_t sequence);

// A greedy tree drafter on the device (optional exports "qwen4_plane_walk_tree", "qwen4_plane_build_tree" and
// "qwen4_plane_prep_tree_rows"). The caller can queue the next draft behind a verify step before it knows the result:
// walk_tree finds the accepted path and begins the drafter step with it, and build_tree turns the drafter's lattice
// into the rows of the next step.
typedef struct Qwen4TreeRows {
  int64_t sequence;     // of the build_tree call
  int32_t nodes;        // the drafts are the rows 1 .. nodes, the rows after them are padding
  int32_t active_rows;  // as Qwen4TreeStep::active_rows
  int32_t tokens[QWEN4_PLANE_MAX_TREE_ROWS];
  int32_t parents[QWEN4_PLANE_MAX_TREE_ROWS];
  int32_t depths[QWEN4_PLANE_MAX_TREE_ROWS];
} Qwen4TreeRows;
// Follows the target's next tokens (int64 per row) from row 0 to a child with the token of its parent, the first in row
// order, until there is none. Then begins a drafter step like start_draft, for the r rows of that path: row i of the
// drafter's features is that of row i of the path, and the pending token is the next token of its last row, which
// pending[0] receives as well; pending[1] receives r. The rows of the tree are `device_rows` or, when that is null, `rows`. Returns 0 or a
// cudaError_t.
typedef int (*Qwen4PlaneWalkTreeFn)(void* stream, const Qwen4TreeRows* rows, const Qwen4TreeRows* device_rows,
                                    const void* next_tokens, const Qwen4DraftStart* draft, int64_t* pending);
#define QWEN4_PLANE_MAX_TREE_DRAFTS 7
#define QWEN4_PLANE_MAX_TREE_TOP_K 32
typedef struct Qwen4TreeBuild {
  int32_t depth;       // depths of the lattice to use, 1 .. QWEN4_PLANE_MAX_TREE_DRAFTS
  int32_t top_k;       // candidates per depth, 1 .. QWEN4_PLANE_MAX_TREE_TOP_K
  int32_t budget;      // drafts, 1 .. QWEN4_PLANE_MAX_TREE_DRAFTS and below `rows`
  int32_t width;       // drafts per depth, 1 .. budget
  int32_t rows;        // rows of the verify step, at most QWEN4_PLANE_MAX_TREE_ROWS
  int32_t floor_rows;  // rows that `row_cost` never removes
  float depth_bonus;   // added to the score of a draft per depth, <= 0
  float temperature;   // of the scores; 1 when it is not positive
  float row_cost;      // of a row, as a fraction of a step with one row; negative: verify every draft
  // With a noise_scale, the score of the edge to a token is score * edge_scale + noise_scale * noise(noise_key, position, token)
  // (qwen4_sample_noise.h). The drafts of depth d have the position root_position + pending[1] + d, where pending[1] is the
  // number of tokens that walk_tree accepted in the step before, whose root has root_position.
  float noise_scale;  // 0: none
  float edge_scale;
  uint64_t noise_key;
  int64_t root_position;
} Qwen4TreeBuild;
// Builds the tree of BuildUbTreeProposal, cut to the drafts that are worth `row_cost`, below the token pending[0]. The
// candidates are [depth, top_k] int32 and the scores [depth, top_k, top_k] float. Writes the rows to `device_rows` and
// to `host_rows`, host memory that the device can write; the host may read them after a later publish_tree has stored
// its sequence number. Returns 0 or a cudaError_t.
typedef int (*Qwen4PlaneBuildTreeFn)(void* stream, const Qwen4TreeBuild* build, const void* candidates,
                                     const void* scores, const int64_t* pending, int64_t sequence,
                                     Qwen4TreeRows* device_rows, Qwen4TreeRows* host_rows);
// prep_tree with the tokens, the parents, the depths and the active rows of `device_rows` in place of those of `step`.
typedef int (*Qwen4PlanePrepTreeRowsFn)(void* stream, const void* P, const Qwen4TreeStep* step,
                                        const Qwen4TreeRows* device_rows, const Qwen4TreeStepBuffers* buffers);

// The largest logits of the rows of a step, for a host that samples with top-k (optional export "qwen4_plane_top_logits").
// `logits` holds `rows` (1 .. QWEN4_PLANE_MAX_PASS_ROWS) rows of `vocab` bfloat16 values. Row r gets, in host memory that the
// device can write, results[r].count entries in any order: the `count` (1 .. QWEN4_PLANE_MAX_TOP_LOGITS) largest values of the
// row, all values that tie with the last of them, and possibly a few more. A results[r].count above
// QWEN4_PLANE_TOP_LOGITS_CAPACITY means that not all of them fit: the entries are then of no use. A NaN is never an entry.
// Device memory works for the results as well (see sample_rows).
// `workspace` is device memory of QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(rows) bytes, 16-byte aligned. The host may read the
// results after publish_tree has stored the sequence number of the step. Returns 0 or a cudaError_t.
#define QWEN4_PLANE_MAX_TOP_LOGITS 128
#define QWEN4_PLANE_MAX_PASS_ROWS 64  // of a target pass over several request slots
#define QWEN4_PLANE_TOP_LOGITS_CAPACITY 511
typedef struct Qwen4TopLogits {
  int32_t count;
  int32_t reserved;
  struct {
    int32_t token;
    float logit;
  } entries[QWEN4_PLANE_TOP_LOGITS_CAPACITY];
} Qwen4TopLogits;
#define QWEN4_PLANE_TOP_LOGITS_GROUPS 8192  // groups of values per row, one per thread
#define QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(rows) ((size_t)(rows) * (QWEN4_PLANE_TOP_LOGITS_GROUPS * 2 + 16))
typedef int (*Qwen4PlaneTopLogitsFn)(void* stream, const void* logits, int rows, int vocab, int count, void* workspace,
                                     Qwen4TopLogits* results);

// Samples the next token of every row with noise that is a function of the position and the token
// (qwen4_sample_noise.h): the largest log p + noise of the distribution p that top_k, temperature and top_p leave of the
// row. `logits` is device memory that top_logits filled for `count` >= top_k. Row r has the depth depths[r] or, when
// `device_rows` is not null, device_rows->depths[r], and its next token the position root_position + depth + 1.
typedef struct Qwen4RowSampler {
  uint64_t noise_key;
  int64_t root_position;
  float temperature;  // > 0
  float top_p;        // outside (0, 1): no limit
  int32_t top_k;      // 1 .. QWEN4_PLANE_MAX_TOP_LOGITS
  int32_t rows;
  int32_t depths[QWEN4_PLANE_MAX_TREE_ROWS];
} Qwen4RowSampler;
typedef int (*Qwen4PlaneSampleRowsFn)(void* stream, const Qwen4RowSampler* sampler, const Qwen4TreeRows* device_rows,
                                      const Qwen4TopLogits* logits, int64_t* tokens);

// sample_rows for `count` (1 .. QWEN4_PLANE_MAX_SAMPLERS) requests of one target pass (optional export
// "qwen4_plane_sample_pass"): those of samplers[i] are the rows first_rows[i] .. first_rows[i] + samplers[i].rows - 1 of
// `logits` and `tokens`. The rows of no sampler keep their tokens.
#define QWEN4_PLANE_MAX_SAMPLERS 8
typedef int (*Qwen4PlaneSamplePassFn)(void* stream, const Qwen4RowSampler* samplers, const int32_t* first_rows, int count,
                                      const Qwen4TopLogits* logits, int64_t* tokens);

// Optional multi-GPU runtime helpers (loaded via dlsym / GetProcAddress without bumping QWEN4_PLANE_ABI_VERSION).
typedef int (*Qwen4PlaneGetDeviceFn)(int* device);
typedef int (*Qwen4PlaneGetDeviceCountFn)(int* count);
// A null `free_bytes` reads device properties only (total memory from the device properties) and creates no CUDA
// context on `device`; a non-null one also queries the free memory, which initializes the device's primary context.
typedef int (*Qwen4PlaneGetDeviceInfoFn)(int device, size_t* free_bytes, size_t* total_bytes, int* sm_count,
                                         int* clock_khz, int* compute_major, int* compute_minor, char* name_buf,
                                         size_t name_cap);
// Enables direct P2P access on `device` toward `peer_device` when supported by hardware/driver.
// Returns 1 if direct P2P was enabled (or already enabled), 0 if P2P is unsupported (staged fallback), or CUDA error > 1.
typedef int (*Qwen4PlaneEnablePeerAccessFn)(int device, int peer_device);
typedef int (*Qwen4PlaneMemcpyPeerFn)(void* dst, int dst_device, const void* src, int src_device, size_t bytes,
                                      void* stream);
typedef int (*Qwen4PlaneEventCreateFn)(void** event);
typedef int (*Qwen4PlaneEventDestroyFn)(void* event);
typedef int (*Qwen4PlaneEventRecordFn)(void* event, void* stream);
typedef int (*Qwen4PlaneStreamWaitEventFn)(void* stream, void* event);

// Optional CUDA Driver Virtual Memory Management (VMM) helpers for demand-paged contiguous KV caches (loaded via
// dlsym / GetProcAddress without bumping QWEN4_PLANE_ABI_VERSION or linking libcuda). Return 0 on success, non-zero error.
typedef int (*Qwen4PlaneVmmGranularityFn)(int device, size_t* granularity);
typedef int (*Qwen4PlaneVmmReserveFn)(void** ptr, size_t bytes, size_t alignment);
typedef int (*Qwen4PlaneVmmFreeFn)(void* ptr, size_t bytes);
typedef int (*Qwen4PlaneVmmMapPageFn)(void* page_va, size_t page_bytes, int device, uint64_t* out_handle);
typedef int (*Qwen4PlaneVmmUnmapPageFn)(void* page_va, size_t page_bytes, uint64_t handle);
// Maps and zero-fills `count` pages with one wait for all fills. On failure none of the pages stays mapped.
typedef int (*Qwen4PlaneVmmMapPagesFn)(void* const* page_vas, int count, size_t page_bytes, int device,
                                       uint64_t* out_handles);
typedef int (*Qwen4PlaneReplayStateUpdatesBatchedFn)(void* stream, const void* const* descs_per_slot,
                                                     const int* kept_per_slot, int slot_count, int fast_count,
                                                     int generic_count, int fast_blocks_per_descriptor);

// Limits of the folded multi-row prep (prep with a negative pos_add, prep_batched).
#define QWEN4_PLANE_MAX_PREP_ROWS 8        // rows of one folded verify step
#define QWEN4_PLANE_MAX_PREP_BATCH 8       // request slots prep_batched prepares in one call
#define QWEN4_PLANE_CTL_WORDS_PER_SLOT 16  // int64 control words of one request slot (the `state` of prep)
// Control word of a slot that carries its active verify row count (QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS). Before
// dflash_select the host may store a negated request in it (bits 0..7 the largest row count, 8..15 the smallest, 16..27
// the cost of one more verify row in thousandths of a one-row step); dflash_select then replaces it by the row count it
// chose. Zero (or any value that is not negative) asks for nothing and dflash_select leaves the word. A fold of a staged
// table (prep with a negative pos_add, prep_fold_async, prep_batched) reads the word (within QWEN4_PLANE_STATE_MIN_WORDS)
// and, when it holds a count below the row count of the fold, gathers the PLE rows of only that many rows (the rows after
// them get zero PLE rows). Batched prep spaces request slots QWEN4_PLANE_CTL_WORDS_PER_SLOT words apart.
#define QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD 14
// int64 words that prep_batched reserves for the n-gram contexts of one request slot in `ctx_out`: two for each of the
// QWEN4_PLANE_MAX_PREP_ROWS rows, whatever the row count of the call, so slot s starts at word s * 16 and the layout of the
// buffer does not change with the number of rows. The consumers of the buffer (the engine's per-slot views and the
// SpeculativePrefixCommit node, which reads slot s at s * (words / slots)) depend on that stride.
#define QWEN4_PLANE_CTX_WORDS_PER_SLOT (2 * QWEN4_PLANE_MAX_PREP_ROWS)

// X(return type, name, parameter list). The exported symbol is "qwen4_plane_" + name. `stream` is a cudaStream_t.
// CUDA runtime helpers return the cudaError_t as int (0 = success).
//
// prep and ple_rows return 0 on success. A PLE table that is not GPU-addressable (QWEN4_PLANE_PLE_STAGED in
// Qwen4PleParams::pad_) is "staged": the token and context words are read back to the host and the shard rows are gathered
// there, in the format of the table, for the kernel to decode (a gather of 32 or more
// rows by worker threads that the module starts when it first needs them). Every step of that staging (pinned
// allocation, device alias, creation of the completion event, copy, synchronisation, starting the worker threads, which
// fails with cudaErrorMemoryAllocation) is checked; when one fails, or when the table was never registered with
// set_ple_host_params, the function returns the cudaError_t (cudaErrorInvalidValue for the unregistered table) before
// it gathers or launches anything, so the outputs are untouched. Both also return the error of their own kernel
// launch. The one step that can fail after the launch is recording the completion event, which fences the staged
// buffers against a call on another stream: the function then waits for its stream before it returns the error, so
// the kernel has finished and the outputs are complete. Callers must check the result. ple_rows reads ctx_in while its
// last block writes ctx_out, so the two must not alias.
//
// A staged table is bound to one GPU. The first call that stages anything for it creates its pinned buffers and its completion
// events with the device that is current in the calling thread, and every later call that uses the table has to be made with
// that device current: an event can only be recorded on a stream of its own device, and these events are what fence the
// buffers against a call on another stream. A call made with another device current returns cudaErrorInvalidDevice before it
// stages, gathers or launches anything, so its outputs are untouched and the table keeps working on its own GPU. Using one
// table on several GPUs is not supported. The binding ends when the staged state of the table is dropped (by
// unset_ple_host_params, by release_ple_workspace or by the detach of the last loader), after which registering the table
// again with set_ple_host_params lets it bind to another GPU; registering a table that is still registered keeps the binding.
// A resident table (QWEN4_PLANE_PLE_STAGED clear) is not bound to a GPU.
//
// A staged table is not usable while the stream is being captured into a CUDA graph: the host gathers its rows when the call
// is made, which a replay would not repeat, and the read backs and waits of the call are not allowed on a capturing stream.
// The call returns cudaErrorStreamCaptureUnsupported before it copies, gathers or launches anything. Telling a staged table
// from a resident one takes a read back of the descriptor, which a capturing stream cannot make either, so the first call
// that uses a descriptor, and the first one after set_ple_host_params (it forgets what was learnt about every descriptor),
// has to be made outside a capture; a capture that meets a descriptor not yet told apart fails the same way.
//
// The other kernel exports return void. A launch the CUDA runtime rejects (bad configuration, no kernel image for the
// device, a failed lazy module load) leaves the stream healthy, so the failure is kept and reported, once, by the next
// stream_sync.
//
// prep prepares the graph inputs of one row: the token is read from tok_ptr and the position from pos_ptr plus pos_add. With
// QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH a pos_add in [-8, -2] instead prepares the rows = -pos_add rows of one folded verify
// step in a single call, from the control words `state` (int64): row r takes its token from word {0, 2, 8, 9, 10, 11, 12, 13}[r]
// and runs at position state[1] + r, and its n-gram context follows the tokens of the rows before it (row 0 starts from
// ctx_in). For row r it writes input_ids[r] and position_ids[r] (int64), past_pos[position], ple_out + r * n_heads * head_dim
// (bfloat16) and ctx_out[2r .. 2r + 1] (the token before it, then its own). Only row 0 writes committed[0] (int32), and a null
// committed pointer skips it, as for one row; a position outside the table sets bit 0 of state[5], as for one row. A pos_add
// below -8 is not a row count: prep returns cudaErrorInvalidValue before it launches anything. Several request slots in one
// call are prepared by prep_batched (QWEN4_PLANE_CAP_BATCHED_PREP), never by an encoding inside pos_add.
//
// The module keeps process-wide state (the staged tables registered through set_ple_host_params, and the worker threads of the
// staged gather) that is shared by every loader of the same library file. A loader calls attach once the module is loaded and
// validated and detach once before it unloads it; the module drops that state, and stops and joins its threads, only when the
// last attached loader detaches. A host must therefore detach before it releases the library (FreeLibrary / dlclose). The
// reference host, Qwen4Plane, detaches and then keeps the library mapped until the process exits (see qwen4_graph_plane.h).
#define QWEN4_PLANE_FUNCTIONS(X)                                                                                   \
  X(int, abi_version, (void))                                                                                      \
  X(int, sizeof_ple_params, (void))                                                                                \
  X(int, set_device, (int device))                                                                                 \
  X(const char*, error_string, (int error))                                                                        \
  X(int, device_alloc, (void** ptr, size_t bytes))                                                                 \
  X(int, device_free, (void* ptr))                                                                                 \
  X(int, host_alloc, (void** ptr, size_t bytes))                                                                   \
  X(int, host_free, (void* ptr))                                                                                   \
  X(int, host_register, (void* ptr, size_t bytes, unsigned flags))                                                 \
  X(int, host_unregister, (void* ptr))                                                                             \
  X(int, host_get_device_pointer, (void** device_ptr, void* host_ptr, unsigned flags))                             \
  X(int, device_memset, (void* ptr, int value, size_t bytes, void* stream))                                        \
  X(int, memcpy_h2d, (void* dst, const void* src, size_t bytes, void* stream))                                     \
  X(int, memcpy_d2h, (void* dst, const void* src, size_t bytes, void* stream))                                     \
  X(int, memcpy_d2d, (void* dst, const void* src, size_t bytes, void* stream))                                     \
  X(int, stream_sync, (void* stream))                                                                              \
  X(int, memcpy2d_d2d,                                                                                             \
    (void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t height, void* stream))   \
  X(int, stream_create, (void** stream))                                                                           \
  X(int, stream_destroy, (void* stream))                                                                           \
  X(int, prep,                                                                                                     \
    (void* stream, const void* params, const void* tok_ptr, const void* pos_ptr, int pos_add, const void* ctx_in,  \
     void* ctx_out, void* input_ids, void* position_ids, void* committed, void* past_pos, void* ple_out,           \
     void* state))                                                                                                 \
  X(void, argmax_part, (void* stream, const void* logits, int n, void* out_values, void* out_indices, int blocks)) \
  X(void, post_tok,                                                                                                \
    (void* stream, const void* tokens01, void* state, void* ctx_commit, const void* ctx_a, const void* ctx_b,      \
     const void* status, int status_count, void* result, int ring))                                                \
  X(void, post1,                                                                                                   \
    (void* stream, const void* values, const void* indices, int blocks, void* state, void* ctx_commit,             \
     const void* ctx_a, const void* status, int status_count, void* result, int ring))                             \
  X(void, head_prep,                                                                                               \
    (void* stream, const void* state, int rows, int head_length, int hidden_width, const void* hidden_src,         \
     void* hidden_dst, void* tokens, void* positions, void* committed))                                            \
  X(void, head_post, (void* stream, const void* next_token, void* state))                                          \
  X(void, or_status, (void* stream, const void* status, int status_count, void* state))                            \
  X(int, ple_rows,                                                                                                 \
    (void* stream, const void* params, const void* tokens, int n, const void* ctx_in, void* ctx_out,               \
     void* ple_out))                                                                                               \
  X(void, pool_keys,                                                                                               \
    (void* stream, const void* raw, int blocks, const void* key_norm, const void* cos, const void* sin, int width, \
     float epsilon, int first_block, void* out))                                                                   \
  X(void, transpose_f32, (void* stream, const void* src, void* dst, int n, int batch))                             \
  X(void, attach, (void))                                                                                          \
  X(void, detach, (void))

// ---- Optional exports and capabilities ---------------------------------------------------------------------------------
// A feature added after ABI version 3 does not bump the version: a library that predates it has to stay loadable for the
// packages that do not use it. Instead the library reports the features it was built with through the optional export
// "qwen4_plane_capabilities" (Qwen4PlaneCapabilitiesFn) as the OR of the QWEN4_PLANE_CAP_* bits below
// (QWEN4_PLANE_ALL_CAPABILITIES for a library built from this header). The loader resolves it without requiring it, so a
// library that predates the export reports 0, and keeps the mask in Qwen4Plane::capabilities. Wherever a package selects a
// feature, the loader calls Qwen4Plane::RequireCapabilities(bits, what), which fails the model load with a diagnostic naming
// the missing capability, what required it and the library path, instead of letting the package run on a library that would
// misread it.
//
// To add a capability: define the next free bit, add it to QWEN4_PLANE_CAPABILITIES (the name is what the diagnostic prints;
// the library reports every listed bit with no further change), implement it, call RequireCapabilities where the loader
// selects it, and cover a library with and a library without the bit in the qwen4_plane tests.
#define QWEN4_PLANE_CAP_INT8_EMBEDDING 0x1ull  // embed_gather: per-row INT8 embedding tables (any row count)
#define QWEN4_PLANE_CAP_INT8_PLE 0x2ull        // a negative Qwen4PleParams::scale marks INT8 PLE shards (legacy format)
// prep: a pos_add in [-8, -2] prepares the -pos_add rows of one folded verify step in a single call (see the notes on prep
// above). A library without it reads that pos_add as an offset of one row and leaves the other rows of the step stale.
#define QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH 0x4ull
// prep_batched: the optional export "qwen4_plane_prep_batched" (below), the folded prep of several request slots in one call.
// Only a model with model.qwen4_graph.max_batch_size > 1 needs it, so a library without it still loads every other package.
#define QWEN4_PLANE_CAP_BATCHED_PREP 0x8ull
// replay_state_updates: a CausalConvWithState state (descriptor kind 1) in the history-first layout, [history, channels]
// (Qwen4StateReplayDesc::layout, Qwen4PlaneConvStateLayout). A library without it reads every conv state as channel-first,
// so a history-first state would be corrupted by a partial acceptance: the host requires the bit only for a package that has
// such a state, and channel-first packages keep loading with a library that lacks it.
#define QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY 0x10ull
// prep_batched: slot s of its ctx_out starts at word s * QWEN4_PLANE_CTX_WORDS_PER_SLOT whatever the row count. A library
// that has prep_batched but not this bit writes slot s at word s * 2 * rows, which the SpeculativePrefixCommit node reads at
// the other offset for 1 to 7 rows and several slots, so the n-gram context a slot commits would be wrong without any error
// (8 rows give both strides the same value). The host requires it with QWEN4_PLANE_CAP_BATCHED_PREP.
#define QWEN4_PLANE_CAP_CTX_SLOT_STRIDE 0x20ull
// prep, prep_batched and ple_rows: PLE shards of the GGUF block format that Qwen4PleParams::pad_ names (Qwen4PlanePleFormat).
// A library without the bit would take a staged table for a resident one and decode the blocks as FP8 rows of head_dim bytes,
// so the loader requires the bit of a table whose description names the format in its `format` line, before it maps a shard.
#define QWEN4_PLANE_CAP_IQ4_NL_PLE 0x40ull  // QWEN4_PLANE_PLE_FORMAT_IQ4_NL: 18 bytes per 32 values
#define QWEN4_PLANE_CAP_Q8_0_PLE 0x80ull    // QWEN4_PLANE_PLE_FORMAT_Q8_0: 34 bytes per 32 values
// dflash_select and staged folded prep: active verify row selection via control word 14
// (QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD). A library without this bit ignores a negated request in word 14 and leaves it
// unconsumed instead of writing the selected row count, so the host gates active-row setup on it.
#define QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS 0x100ull
// dflash_select and dflash_select_req interpret request bits 28..30; older planes ignore them.
#define QWEN4_PLANE_CAP_DFLASH_RULE_MODE 0x200ull

// X(bit, name), in bit order.
#define QWEN4_PLANE_CAPABILITIES(X)                                         \
  X(QWEN4_PLANE_CAP_INT8_EMBEDDING, "int8_embedding")                       \
  X(QWEN4_PLANE_CAP_INT8_PLE, "int8_ple")                                   \
  X(QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH, "negative_pos_add_batch")       \
  X(QWEN4_PLANE_CAP_BATCHED_PREP, "batched_prep")                           \
  X(QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY, "conv_history_first_replay") \
  X(QWEN4_PLANE_CAP_CTX_SLOT_STRIDE, "ctx_slot_stride")                     \
  X(QWEN4_PLANE_CAP_IQ4_NL_PLE, "iq4_nl_ple")                               \
  X(QWEN4_PLANE_CAP_Q8_0_PLE, "q8_0_ple")                                   \
  X(QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, "active_verify_rows")               \
  X(QWEN4_PLANE_CAP_DFLASH_RULE_MODE, "dflash_rule_mode")

#define QWEN4_PLANE_CAPABILITY_BIT_(bit, name) | (bit)
#define QWEN4_PLANE_ALL_CAPABILITIES (0ull QWEN4_PLANE_CAPABILITIES(QWEN4_PLANE_CAPABILITY_BIT_))

typedef unsigned long long (*Qwen4PlaneCapabilitiesFn)(void);

// Layout of the embedding table that embed_gather reads.
typedef enum Qwen4PlaneEmbeddingFormat {
  QWEN4_PLANE_EMBEDDING_BF16 = 0,      // table_rows x width bfloat16
  QWEN4_PLANE_EMBEDDING_INT8_ROW = 1,  // table_rows x width int8, followed by table_rows float scales (one per row)
} Qwen4PlaneEmbeddingFormat;

// Optional export "qwen4_plane_embed_gather" (QWEN4_PLANE_CAP_INT8_EMBEDDING): enqueues the gather of n rows of an
// embedding table into `out` ([n, width] bfloat16; INT8 rows are multiplied by their row scale). `table` is device
// addressable and holds table_rows rows of `width` elements in `format` (a Qwen4PlaneEmbeddingFormat); `ids` holds n int64
// token ids on the device, and an id outside [0, table_rows) reads row 0. Both that bound and the start of the INT8 row
// scales (table + table_rows * width bytes) come from table_rows, the vocabulary size of the model, so the plane has no
// vocabulary size of its own. Returns 0, including for n <= 0 (nothing is launched), or cudaErrorInvalidValue before it
// launches anything for a null table, ids or out, table_rows <= 0, width <= 0, an unknown format, a BF16 table whose width is not a multiple of 8
// (a row is copied in 16-byte vectors; an INT8 row has no such limit), or an INT8 table whose scales would not be 4-byte
// aligned (table_rows * width not a multiple of 4).
typedef int (*Qwen4PlaneEmbedGatherFn)(void* stream, const void* table, long long table_rows, int format, const void* ids,
                                       void* out, int n, int width);

// Optional export "qwen4_plane_embed_rows" (void; stream, table, ids, out, rows, width): the gather of libraries that predate
// embed_gather. It reads a BF16 table of an unknown row count, so it applies no upper bound to the ids, it does nothing
// for a width <= 0 (it has no INT8 mode), and its width must be a multiple of 8 (the loader refuses a BF16 table of another
// width). The loader uses it only for a BF16 table when the library has no embed_gather.

// Optional export "qwen4_plane_prep_batched" (QWEN4_PLANE_CAP_BATCHED_PREP, and QWEN4_PLANE_CAP_CTX_SLOT_STRIDE for the
// layout of ctx_out below): prep of the `rows` rows of one folded verify step (see prep; rows == 1 is the plain next-token
// row) for each of `batch` request slots, in one call. `rows` is in [1, QWEN4_PLANE_MAX_PREP_ROWS] and `batch` in
// [1, QWEN4_PLANE_MAX_PREP_BATCH]; the pointers are those of prep except that every one is the base of an array over the
// slots, which are numbered 0 .. batch - 1:
//   state         int64, QWEN4_PLANE_CTL_WORDS_PER_SLOT words per slot, the control words of the slot (prep's `state`)
//   ctx_in        int64[batch][2]                       the n-gram context in front of row 0
//   ctx_out       int64[batch][QWEN4_PLANE_CTX_WORDS_PER_SLOT]: slot s starts at word s * QWEN4_PLANE_CTX_WORDS_PER_SLOT
//                 whatever `rows` is, and row r of it is at words 2r .. 2r + 1 as for prep; the words of a slot beyond
//                 2 * rows are not written
//   input_ids, position_ids   int64[batch][rows]
//   committed     int32[batch], or null to skip         row 0 of the slot writes its committed length
//   past_pos      int64[batch][Qwen4PleParams::capacity]
//   ple_out       bfloat16[batch][rows][n_heads * head_dim]
// A slot whose control word state[3] is nonzero is muted: its rows are token 0 at position r with eos contexts and a zero PLE
// row, so a slot that takes no part in the step still feeds the graph valid inputs, and its control words are left alone. A
// table that is staged on the host prepares the rows of every slot from its control words, muted or not (those of a muted
// slot hold token 0 at position 0 after the engine mutes it, plus the draft tokens it kept, all valid inputs); the caller
// ignores the rows of a muted slot either way.
// Returns 0, or the cudaError_t: cudaErrorInvalidValue before anything is launched for a `rows` or `batch` out of range or a
// null pointer other than `committed`, and, for a PLE table staged on the host, the errors named for prep.
typedef int (*Qwen4PlanePrepBatchedFn)(void* stream, const void* params, int rows, int batch, const void* ctx_in, void* ctx_out,
                                       void* input_ids, void* position_ids, void* committed, void* past_pos, void* ple_out,
                                       void* state);

// Optional staged Q8_0 single-slot prep. Metadata is enqueued on stream; the worker writes BF16
// into mapped_ple on the host and release-stores 1 to ready before it exits. The caller owns the
// buffers and ready word and joins the job even if the target run fails.
typedef int (*Qwen4PlanePrepFoldAsyncFn)(void* stream, const void* params, int rows, const void* ctx_in,
                                         void* ctx_out, void* input_ids, void* position_ids, void* committed,
                                         void* past_pos, void* state, void* mapped_ple, uint32_t* ready, void** job);
typedef int (*Qwen4PlaneFinishFoldAsyncFn)(void* job);
// Optional best-effort async prefill host PLE prefetch for the next chunk while the current chunk runs on GPU.
typedef int (*Qwen4PlanePrefetchPleRowsFn)(const void* params, const int64_t* host_tokens, int n, int64_t ctx0,
                                           int64_t ctx1);

// ---- Test hooks -------------------------------------------------------------------------------------------------------
// Compiled into the library only when it is built with QWEN4_PLANE_TEST_HOOKS (the CMake option ENABLE_TESTS). They are not
// part of QWEN4_PLANE_FUNCTIONS and the host loader never resolves them: the unit tests look them up by name
// ("qwen4_plane_test_inject_staged_fault", "qwen4_plane_test_stats", "qwen4_plane_test_peek_last_error",
// "qwen4_plane_test_stream_capture", "qwen4_plane_test_device_count") to fail one CUDA step of the staged PLE path, to observe
// what the module did, to see the last CUDA error it left on the calling thread, to call it while a stream is being captured
// and to count the GPUs.

// The step of the staged PLE path that an injected fault replaces with an error.
typedef enum Qwen4PlaneFaultSite {
  QWEN4_PLANE_FAULT_NONE = 0,
  QWEN4_PLANE_FAULT_HOST_ALLOC = 1,       // pinned cudaHostAlloc of a staging buffer
  QWEN4_PLANE_FAULT_HOST_MALLOC = 2,      // malloc of the host n-gram row cache
  QWEN4_PLANE_FAULT_DEVICE_ALIAS = 3,     // cudaHostGetDevicePointer of a mapped staging buffer
  QWEN4_PLANE_FAULT_COPY = 4,             // device-to-host cudaMemcpyAsync
  QWEN4_PLANE_FAULT_SYNC = 5,             // cudaStreamSynchronize / cudaDeviceSynchronize
  QWEN4_PLANE_FAULT_EVENT_CREATE = 6,     // cudaEventCreateWithFlags of a completion event (only when it is created)
  QWEN4_PLANE_FAULT_EVENT_RECORD = 7,     // cudaEventRecord of a completion event, after the kernel was launched
  QWEN4_PLANE_FAULT_THREAD_START = 8,     // creation of a gather worker thread (std::thread throws std::system_error)
  QWEN4_PLANE_FAULT_LAUNCH = 9,           // a kernel launch that the CUDA runtime rejects (see Qwen4PlaneTestInjectFaultFn)
  QWEN4_PLANE_FAULT_GATHER_SCRATCH = 10,  // the scratch lists of a gather thread (std::bad_alloc)
} Qwen4PlaneFaultSite;

typedef struct Qwen4PlaneTestStats {
  long long gather_rows;              // host gathers of a PLE row
  long long staged_launches;          // staged kernels launched
  long long global_cleanups;          // releases of the whole staged state of the module
  long long live_pinned_allocations;  // pinned staging buffers currently allocated
  long long prefill_capacity_rows;    // prefill row capacity summed over the staged workspaces
  long long staged_tables;            // registered staged tables
  long long attached_loaders;         // loaders currently attached to the module
  long long fault_armed;              // 1 while an injected fault has not fired yet
  long long unfenced_drains;          // waits for a stream because its completion event could not be recorded
  long long gather_pool_threads;      // live worker threads of the staged PLE gather
  long long ple_cache_slots;          // PLE n-gram cache slots summed over the staged workspaces
  long long environment_reads;        // environment variables that the staged PLE path looked up
} Qwen4PlaneTestStats;

// Arms one fault: the (skip + 1)-th execution of `site` from now on fails with `error` instead of calling CUDA, once. A site
// of QWEN4_PLANE_FAULT_NONE disarms. Returns 0, or cudaErrorInvalidValue for an unknown site or an `error` of 0.
// QWEN4_PLANE_FAULT_LAUNCH does not replace a CUDA call: the (skip + 1)-th kernel launch that the module reports the status of
// (every export that launches a kernel) is preceded by a launch of no blocks, which the runtime rejects like any bad launch
// configuration, so what the export reports for its launch is the error that the runtime recorded (its code depends on the CUDA
// version). The kernel itself still runs, so every argument has to be valid. `error` is not used, but like for every other site
// it must not be 0.
typedef int (*Qwen4PlaneTestInjectFaultFn)(int site, int skip, int error);
// Fills `stats`. Returns 0, or cudaErrorInvalidValue for a null `stats`.
typedef int (*Qwen4PlaneTestStatsFn)(Qwen4PlaneTestStats* stats);
// Returns the last CUDA error of the calling thread without clearing it (cudaPeekAtLastError).
typedef int (*Qwen4PlaneTestPeekLastErrorFn)(void);
// Starts (`begin` != 0) or ends the capture of `stream` into a CUDA graph that is thrown away, in the thread-local mode so
// that only the calling thread is affected. Returns the CUDA error of the call, 0 on success.
typedef int (*Qwen4PlaneTestStreamCaptureFn)(void* stream, int begin);
// Returns the number of CUDA devices, 0 when there is none. Unlike set_device, a failure leaves no error behind as the last
// error of the calling thread, so a test can look before it commits to a device.
typedef int (*Qwen4PlaneTestDeviceCountFn)(void);
