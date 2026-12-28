#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/MoE.h"
#include "metal/abi/Trellis.h"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/ShortConvolution.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace splash::ops {

// How a MoE block's router weights the top-k experts it selects, the
// highest scores first and the lower expert id among equal scores: Softmax,
// by the softmax of their scores; SigmoidNormalized, by each one's
// sigmoid(score) over the sum of theirs plus 1e-20, in fp32. A sigmoid
// router selects by score as it would by sigmoid(score), which is monotonic.
// SigmoidBiased selects by sigmoid(score) plus the block's selection bias
// (BlockMoeWeights::selectionBias) and weights by each one's sigmoid(score)
// over the sum of theirs, at least 2^-14, times MoeShape::routedScale.
// SqrtSoftplusNormalized (DeepSeek-V4.1's) is a biased selection, with a
// shared expert, by sqrt(softplus(score)) in place of the sigmoid.
enum class MoeRouter : uint8_t { Softmax, SigmoidNormalized, SigmoidBiased, SqrtSoftplusNormalized };

// The experts' activation: SwiGlu, silu(gate) * up; ReluSquared, relu(up)^2
// of an expert without a gate projection.
enum class MoeActivation : uint8_t { SwiGlu, ReluSquared };

// The routings the MoE kernels compile (kernels/shared/moe.metal, moe_gguf.metal). slicesSuffix names
// the grouping's and the expert passes' kernels, activationSuffix the gate/up pass's.
struct CompiledMoeRouting final {
  MoeRouter router;
  uint32_t sharedSlices;
  bool sharedGate;
  uint32_t maximumExperts;
  std::string_view selectSuffix;
  std::string_view slicesSuffix;
  bool selectionBias = false;
  uint32_t gateSoftcap = 0;
  uint32_t upSoftcap = 0;
  std::string_view activationSuffix = "";
  // The experts' activation: ReLU^2 runs the ungated up pass alone.
  MoeActivation activation = MoeActivation::SwiGlu;
};
inline constexpr std::array kCompiledMoeRoutings{
    CompiledMoeRouting{MoeRouter::Softmax, 1, true, SPLASH_MOE_WIDE_EXPERT_SLOTS, "", ""},
    // Flint's: the shared expert is twice the routed experts' width.
    CompiledMoeRouting{MoeRouter::SigmoidNormalized, 2, false, SPLASH_MOE_EXPERT_SLOTS, "_sigmoid_s2", "_s2"},
    CompiledMoeRouting{MoeRouter::SigmoidNormalized, 0, false, SPLASH_MOE_EXPERT_SLOTS, "_sigmoid_biased_s0", "_s0",
                       true, 4, 25, "_softcap4_25"},
    // Nemotron-H's: a biased sigmoid router, and no shared expert in the
    // block (the model runs its own).
    CompiledMoeRouting{MoeRouter::SigmoidBiased, 0, false, SPLASH_MOE_WIDE_EXPERT_SLOTS, "_sigmoid_bias_s0", "_s0",
                       false, 0, 0, "", MoeActivation::ReluSquared},
    // DeepSeek-V4.1's: a biased sqrt-softplus selection, and an ungated
    // shared expert of the routed experts' width.
    CompiledMoeRouting{MoeRouter::SqrtSoftplusNormalized, 1, false, SPLASH_MOE_WIDE_EXPERT_SLOTS,
                       "_sqrtsoftplus_s1", "", true},
};

// A biased selection is the sigmoid router's, of a block without a shared
// expert (moe_route_select_f32_sigmoid_biased_s0), or the sqrt-softplus
// router's, whose shared expert is ungated (moe_route_select_f32_*sqrtsoftplus_s1).
static_assert(std::ranges::all_of(kCompiledMoeRoutings,
                                  [](const CompiledMoeRouting &compiled) {
                                    return (compiled.router == MoeRouter::SqrtSoftplusNormalized) ==
                                               (compiled.selectionBias && compiled.sharedSlices) &&
                                           (!compiled.selectionBias || !compiled.sharedGate);
                                  }),
              "a biased selection is a sigmoid router's without a shared expert or a sqrt-softplus one's");

// Shared slice s is expert id experts + s, which every row visits; the shared expert is the slices'
// sum. With sharedGate a slice's weight is the sigmoid of the row times the scalar gate, else 1.
struct MoeShape final {
  uint32_t hiddenSize = 0;
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  MoeRouter router = MoeRouter::Softmax;
  // The SwiGLU clamp of every expert, routed and shared: up to [-limit,
  // limit] and gate to at most limit before silu(gate) * up (DeepSeek-V4.1's
  // 10); 0 for none.
  float swigluLimit = 0.0f;
  uint32_t sharedSlices = 1;
  bool sharedGate = true;
  // The format of the router's rows (QuantizedSegment::rows), which picks its
  // float tile (Linear::ggufFloatTile).
  uint32_t routerFormat = QuantizedSegment::kFloat32;
  MoeActivation activation = MoeActivation::SwiGlu;
  // The width of the rows the router reads (MoeBuffers::routerInput), when
  // not hiddenSize: Nemotron-H's latent MoE routes its hidden rows and runs
  // the experts on their projection to hiddenSize.
  uint32_t routerInputSize = 0;
  // The average routes an expert from which a chunk's int8 passes pay, 0 where none may run (moeInt8Routes).
  uint32_t int8Routes = 0;
  // Most routed expert tensors decode by grid lookups (moeGridLookupExperts).
  bool gridLookupExperts = false;
  // Whether any block's routed experts decode by grid lookups, whose sums the
  // matrix tile adds in another order than the staged tile's: the fork's
  // ungated blocks then keep the staged passes (selectMoe).
  bool anyGridLookupExperts = false;
  // A biased selection ranks the experts by sigmoid(score) plus each one's
  // bias (BlockMoeWeights::selectionBias) and scales its weights by
  // routedScale, as a SigmoidBiased router does (DeepSeek-V4.1's 1.5, by
  // sqrt(softplus(score))); it is 1 for every other.
  bool selectionBias = false;
  float routedScale = 1.0f;
  // Of the SwiGLU's gate factor and up value; 0 for silu(gate) * up.
  uint32_t gateSoftcap = 0;
  uint32_t upSoftcap = 0;
  // In at least one layer.
  bool trellisExperts = false;

  [[nodiscard]] constexpr bool valid() const noexcept {
    // Rows that fill 64-column tiles (the expert passes' output tiles; the
    // gather and combine run 256 columns a part, the last as many as the rows
    // have), experts of an intermediate width that does too, and a routing
    // compiled for the router, shared slices, gate and experts.
    return hiddenSize && hiddenSize % 64 == 0 && experts && expertsPerToken && expertsPerToken <= experts &&
           expertIntermediateSize && expertIntermediateSize % 64 == 0 && compiledRouting() &&
           routerInput() % 32 == 0 &&
           (router == MoeRouter::SigmoidBiased ? routedScale > 0 : selectionBias || routedScale == 1.0f);
  }
  [[nodiscard]] constexpr uint32_t routerInput() const noexcept {
    return routerInputSize ? routerInputSize : hiddenSize;
  }
  [[nodiscard]] constexpr const CompiledMoeRouting *compiledRouting() const noexcept {
    for (const CompiledMoeRouting &compiled : kCompiledMoeRoutings)
      if (compiled.router == router && compiled.sharedSlices == sharedSlices && compiled.sharedGate == sharedGate &&
          compiled.selectionBias == selectionBias && compiled.gateSoftcap == gateSoftcap &&
          compiled.upSoftcap == upSoftcap && compiled.activation == activation &&
          experts <= compiled.maximumExperts)
        return &compiled;
    return nullptr;
  }
  // Scores per row of the select and group kernels that route the block (metal/abi/MoE.h).
  [[nodiscard]] constexpr uint32_t routerWidth() const noexcept {
    return experts > SPLASH_MOE_EXPERT_SLOTS ? SPLASH_MOE_WIDE_EXPERT_SLOTS : SPLASH_MOE_EXPERT_SLOTS;
  }
  [[nodiscard]] constexpr uint32_t routesPerToken() const noexcept {
    return expertsPerToken + sharedSlices;
  }
  bool operator==(const MoeShape &) const = default;
};

// routed: slots * N rows of K inputs. shared: slice s's rows are s * N on, or a down's column
// window s, in a format of their own.
struct BlockExpertProjection final {
  QuantizedSegment routed;
  QuantizedSegment shared;
};

// Slot s < floorSlots is slot s of chunk 0, any other slot (s - floorSlots) % chunkSlots of chunk
// 1 + (s - floorSlots) / chunkSlots; slot l's planes start at row l * N of its chunk's regions.
class ExpertChunks final {
public:
  ExpertChunks() = default;
  // The chunks `planes`, a floor chunk of floorSlots slots and elastic
  // chunks of chunkSlots slots each, which hold `slots` slots of the routed
  // segments gate, up and down: GGUF or trellis planes, slots * N
  // rows of K inputs. Throws unless there are 1 to MOE_EXPERT_MAX_CHUNKS
  // chunks, together `slots` slots or more, and each view of a chunk holds
  // its slots' planes (the floor chunk min(floorSlots, slots) slots, each
  // elastic chunk chunkSlots of them but the last that holds slots, which
  // holds the rest) as requireSegmentPlanes counts a segment of their rows. A
  // format without plane1 has its meta view in plane1's entry. A gate of no
  // rows and no inputs (an ungated block's) is unread: its entries need only
  // name a buffer, which `of` leaves as they are. Chunks whose gate entries
  // alias another projection's take no expert load (MoE::addExpertLoad),
  // whose gate jobs would write that projection.
  [[nodiscard]] static ExpertChunks of(std::vector<metal::MetalBuffer> planes, uint32_t floorSlots,
                                       uint32_t chunkSlots, uint32_t slots, const QuantizedSegment &gate,
                                       const QuantizedSegment &up, const QuantizedSegment &down);

  // The live chunks' alone; null for a default value.
  [[nodiscard]] const std::shared_ptr<const std::vector<metal::MetalBuffer>> &planes() const noexcept {
    static const std::shared_ptr<const std::vector<metal::MetalBuffer>> none;
    return live_ ? live_->planes[live_->count.load(std::memory_order_acquire) - 1] : none;
  }
  [[nodiscard]] uint32_t floorSlots() const noexcept { return floorSlots_; }
  [[nodiscard]] uint32_t chunkSlots() const noexcept { return chunkSlots_; }
  [[nodiscard]] bool empty() const noexcept { return !live_; }
  [[nodiscard]] uint32_t chunks() const noexcept { return live_ ? static_cast<uint32_t>(live_->planes.size()) : 0; }
  [[nodiscard]] uint32_t liveChunks() const noexcept {
    return live_ ? live_->count.load(std::memory_order_acquire) : 0;
  }
  // Between commands, once no slot in use lies past the first `chunks` chunks; every copy then names
  // those alone. Throws std::invalid_argument unless 1 to chunks().
  void keep(uint32_t chunks);
  // Whether `of` checked the chunks for these slots and segments.
  [[nodiscard]] bool checkedFor(uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                                const QuantizedSegment &down) const noexcept;

private:
  friend struct MoE;
  struct Routed final {
    uint32_t formatId = 0;
    uint32_t outputSize = 0;
    uint32_t inputSize = 0;
    uint32_t trellisCode = 0, rotIn = 0, rotOut = 0;
    bool operator==(const Routed &) const = default;
  };
  [[nodiscard]] static Routed routedOf(const QuantizedSegment &segment) noexcept {
    return {segment.formatId, segment.outputSize, segment.inputSize, segment.trellisCode, segment.rotIn, segment.rotOut};
  }

  // Shared by every copy; planes[k - 1] holds the first k chunks' views.
  struct Live final {
    std::vector<std::shared_ptr<const std::vector<metal::MetalBuffer>>> planes;
    std::atomic<uint32_t> count = 0;
  };
  std::shared_ptr<Live> live_;
  uint32_t floorSlots_ = 0;
  uint32_t chunkSlots_ = 0;
  uint32_t slots_ = 0;
  std::array<Routed, 3> routed_{}; // gate, up, down
};

struct MoeScratch;
struct MoeBuffers;
class MoePlan;
class MoeExpertStream;

// One sparse block's weights, which the loaded model owns.
struct BlockMoeWeights final {
  QuantizedSegment router;           // [experts][routerInput()]
  QuantizedSegment sharedScalarGate; // [1][hidden]
  // Unread for ReluSquared experts; the shared projections are unread
  // without shared slices.
  BlockExpertProjection gate;
  BlockExpertProjection up;
  BlockExpertProjection down;
  // F32 [3][experts]: scales of the gate, up and down products, applied before rounding.
  metal::MetalBuffer expertScales;
  // uint32 per expert, MOE_SLOT_ABSENT without a slot; where the block loads, only the grouping reads it.
  metal::MetalBuffer slotTable;
  uint32_t slots = 0;
  const MoeExpertStream *stream = nullptr;
  uint32_t streamBlock = 0;
  // The slots of the experts routed, which the load's host step writes for the passes after it.
  metal::MetalBuffer loadSlotTable = {};
  ExpertChunks chunks = {};
  // A biased selection's or SigmoidBiased router's bias (MoeShape::selectionBias), F32 [experts].
  metal::MetalBuffer selectionBias = {};
  // Views of the shared expert for a layer whose adapter updates it.
  Projection sharedGateProjection = {}, sharedUpProjection = {}, sharedDownProjection = {};
  bool sharedLora = false;
  // Both halves of an oQh gate_up_proj share the input transform.
  bool fusedTrellisGateUp = false;
  [[nodiscard]] bool loads() const;
};
// Whether a block's passes take int8 rows, the down pass only after the gate/up pass.
[[nodiscard]] inline bool moeInt8Projection(const BlockExpertProjection &p) noexcept {
  return quant_moe_int8_format(p.routed.formatId) &&
         (!p.shared.outputSize || quant_moe_int8_format(p.shared.formatId));
}
[[nodiscard]] inline bool moeInt8GateUp(const BlockMoeWeights &block) noexcept {
  // The fork's: an ungated block (Nemotron-H's ReLU², no gate) by its up alone.
  const bool ungated = !block.gate.routed.outputSize && !block.gate.routed.inputSize;
  return (ungated || moeInt8Projection(block.gate)) && moeInt8Projection(block.up);
}
[[nodiscard]] inline bool moeInt8Down(const BlockMoeWeights &block) noexcept {
  const BlockExpertProjection &p = block.down;
  // The fork's: an ungated block's down stays bf16, its ReLU² products' range too wide for a group's int8 step.
  return moeInt8GateUp(block) && block.gate.routed.outputSize && quant_moe_int8_down_format(p.routed.formatId) &&
         (!p.shared.outputSize || quant_moe_int8_down_format(p.shared.formatId));
}
// The fork's switches of the experts' passes, read once from the server's environment: selectMoe plans by them,
// and the persistent cache names the ones that move the logits (persistentCacheNamespace).
struct MoeSwitches {
  bool relu2Matrix = true;  // SPLASH_MOE_RELU2_MATRIX=0 turns it off
  bool relu2Int8 = true;    // SPLASH_MOE_RELU2_INT8=0 turns it off
  bool clampMatrix = false; // SPLASH_MOE_CLAMP_MATRIX=1 turns it on
};
[[nodiscard]] const MoeSwitches &moeSwitches() noexcept;
// One chunk of all `slots` experts, slot e expert e.
[[nodiscard]] ExpertChunks residentExpertChunks(const BlockMoeWeights &weights);

struct MoeLoadPart final {
  const MoeBuffers *buffers = nullptr;
  const MoePlan *plan = nullptr;
};

// addLoad runs between the grouping and the expert passes: it makes the parts' experts resident and
// writes their slots. `beside` adds dispatches that run meanwhile, on experts resident before it.
class MoeExpertStream {
public:
  virtual ~MoeExpertStream() = default;
  virtual void addLoad(metal::CommandGraph &graph, std::span<const MoeLoadPart> parts, uint32_t block,
                       const std::function<void()> &beside = {}) const = 0;
  // Every block's experts are resident, until memory goes back between commands: one encoded now takes no loads.
  [[nodiscard]] virtual bool whole() const = 0;
};

inline bool BlockMoeWeights::loads() const { return stream && !stream->whole(); }

// Every routed expert may leave one tile partly filled; no tile is empty.
[[nodiscard]] constexpr uint32_t moeMaximumTiles(uint32_t rows, MoeShape shape,
                                                 uint32_t tileRows) noexcept {
  const uint32_t routed = rows * shape.expertsPerToken;
  return std::min(routed / tileRows + shape.experts, routed) +
         shape.sharedSlices * ((rows + tileRows - 1) / tileRows);
}

// A row per route and tileRows - 1 more, which a tile's last 16-row fragment may read; their block
// sums follow, 16-byte aligned.
[[nodiscard]] constexpr uint64_t trellisGroupedRows(MoeShape shape, uint32_t rows, uint32_t tileRows) noexcept {
  return uint64_t{rows} * shape.routesPerToken() + tileRows - 1;
}
[[nodiscard]] constexpr uint64_t trellisGroupedBytes(MoeShape shape, uint32_t rows, uint32_t tileRows) noexcept {
  const uint64_t grouped = trellisGroupedRows(shape, rows, tileRows);
  const uint32_t widest =
      shape.hiddenSize > shape.expertIntermediateSize ? shape.hiddenSize : shape.expertIntermediateSize;
  return (grouped * widest * 2 + 15) / 16 * 16 + grouped * (widest / TRELLIS_ROTATION_MIN) * sizeof(float);
}

struct MoeWorkspace final {
  uint64_t selectedExpertsBytes = 0;
  uint64_t routingWeightsBytes = 0;
  uint64_t tileDescriptorsBytes = 0;
  uint64_t tileCountBytes = 0;
  uint64_t groupedRoutesBytes = 0;
  uint64_t routeRowsBytes = 0;
  uint64_t expertSlotsBytes = 0;
  uint64_t groupedInputBytes = 0;
  uint64_t expertIntermediateBytes = 0;
  uint64_t expertOutputBytes = 0;
  uint64_t inputCodesBytes = 0;
  uint64_t inputScalesBytes = 0;
  bool operator==(const MoeWorkspace &) const = default;
};

struct MoeScratch final {
  // rows * routesPerToken() routes: expert ids and fp32 routing weights.
  metal::MetalBuffer selectedExperts;
  metal::MetalBuffer routingWeights;
  // Grouped rows are one per route, tile after tile; inputs and intermediates hold tileRows - 1 more,
  // which a last tile's matmul may read. groupedInput holds the router's scores until the gather.
  metal::MetalBuffer tileDescriptors;
  metal::MetalBuffer tileCount;
  metal::MetalBuffer groupedRoutes;
  metal::MetalBuffer routeRows;
  // uint32 per expert: the grouping's copy of a streamed block's slot table, for the passes beside its load.
  metal::MetalBuffer expertSlots;
  metal::MetalBuffer groupedInput;
  metal::MetalBuffer expertIntermediate;
  metal::MetalBuffer expertOutput;
  // By LinearInput::Int8ByRow; both empty without int8 passes.
  metal::MetalBuffer inputCodes;
  metal::MetalBuffer inputScales;
};

struct MoeScratchField final {
  metal::MetalBuffer MoeScratch::*buffer;
  uint64_t MoeWorkspace::*bytes;
  const char *name;
};
inline constexpr std::array<MoeScratchField, 12> kMoeScratchFields{{
    {&MoeScratch::selectedExperts, &MoeWorkspace::selectedExpertsBytes, "MoE selected experts"},
    {&MoeScratch::routingWeights, &MoeWorkspace::routingWeightsBytes, "MoE routing weights"},
    {&MoeScratch::tileDescriptors, &MoeWorkspace::tileDescriptorsBytes, "MoE tile descriptors"},
    {&MoeScratch::tileCount, &MoeWorkspace::tileCountBytes, "MoE tile count"},
    {&MoeScratch::groupedRoutes, &MoeWorkspace::groupedRoutesBytes, "MoE grouped routes"},
    {&MoeScratch::routeRows, &MoeWorkspace::routeRowsBytes, "MoE route rows"},
    {&MoeScratch::expertSlots, &MoeWorkspace::expertSlotsBytes, "MoE expert slots"},
    {&MoeScratch::groupedInput, &MoeWorkspace::groupedInputBytes, "MoE grouped input"},
    {&MoeScratch::expertIntermediate, &MoeWorkspace::expertIntermediateBytes, "MoE expert intermediate"},
    {&MoeScratch::expertOutput, &MoeWorkspace::expertOutputBytes, "MoE expert output"},
    {&MoeScratch::inputCodes, &MoeWorkspace::inputCodesBytes, "MoE input codes"},
    {&MoeScratch::inputScales, &MoeWorkspace::inputScalesBytes, "MoE input scales"},
}};
static_assert(sizeof(MoeWorkspace) == kMoeScratchFields.size() * sizeof(uint64_t) &&
              sizeof(MoeScratch) == kMoeScratchFields.size() * sizeof(metal::MetalBuffer),
              "every scratch buffer is in kMoeScratchFields");
inline constexpr auto kMoeWorkspaceFields = [] {
  std::array<uint64_t MoeWorkspace::*, kMoeScratchFields.size()> fields{};
  for (size_t i = 0; i < fields.size(); ++i) fields[i] = kMoeScratchFields[i].bytes;
  return fields;
}();

// Rows of a grouped tile. A row's bits are the same on every tile, but for the grid lookup formats on the matrix tile.
enum class MoeExpertTile : uint8_t { M8 = 8, M16 = 16, M32 = 32 };

// Column tiles a down threadgroup on the matrix tile runs in turn on a wide grid.
inline constexpr uint8_t kMoeDownColumnTiles = 4;
static_assert(256 / GGUF_TILE_COLUMNS % kMoeDownColumnTiles == 0, "whole threadgroups span the hidden size");

// The device's policy for a MoE plan, which the execution plans derive.
struct MoeConfig final {
  MoeExpertTile expertTile = MoeExpertTile::M8;
  FloatPlan router{};
  // Of a prefill chunk, each pass where its experts' formats take int8 rows (moe_int8.metal).
  bool int8Passes = false;
  // One dispatch over all tiles of a block without loads, at most MOE_CHAINED_MAX_DOWN_COLUMNS down columns.
  bool chainedPasses = false;
  // The passes stage their decoded weights in threadgroup memory.
  bool trellisStaged = false;
  // 32-row tiles run strips of 32 columns (moe_trellis_pass_w32).
  bool trellisWide = false;
  // 32-row tiles run on the matrix tile, which reads the step's rows in place.
  bool matrixTile = false;
  // Per threadgroup, each GGUF_TILE_COLUMNS wide; divides the hidden size's, 1 where the passes chain.
  uint8_t downColumnTiles = 1;
  bool operator==(const MoeConfig &) const = default;
};

class MoePlan final {
public:
  [[nodiscard]] MoeShape shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t rows() const noexcept { return rows_; }
  [[nodiscard]] MoeConfig configuration() const noexcept { return config_; }
  [[nodiscard]] uint32_t tileRows() const noexcept {
    return static_cast<uint32_t>(config_.expertTile);
  }
  [[nodiscard]] uint32_t maximumTiles() const noexcept { return maximumTiles_; }
  // Whether the step is narrow, of at most MOE_NARROW_ROWS rows on the GGUF
  // staged passes (not the matrix tile's, the int8 ones or a trellis block's,
  // which read every step in place or gather it): its gate/up pass reads its
  // input rows in place, a column tile each route's row through the grouped
  // routes, a staged tile all of the step's rows in one 8-row matmul
  // (inputRows) whose routes' rows it stores, the bits of the gathered rows'
  // (a row's sums are the same bits on every tile's matmul), so the step runs
  // no gather: one dependent dispatch and the copy of its routed rows fewer
  // (MoE::addRouted). The fork's ungated (ReLU^2) block's up pass reads them
  // so too (MoeGgufUpParams).
  [[nodiscard]] bool narrow() const noexcept {
    return rows_ <= MOE_NARROW_ROWS && !config_.matrixTile && !shape_.trellisExperts;
  }
  // The gate/up pass reads the rows through the grouped routes, and no gather runs.
  [[nodiscard]] bool readsInPlace() const noexcept { return narrow() || config_.matrixTile; }
  // A narrow step's matmul reads past its rows, and discards those sums.
  [[nodiscard]] uint32_t inputRows() const noexcept {
    return narrow() ? moe_matmul_rows(rows_, MOE_NARROW_ROWS) : rows_;
  }
  [[nodiscard]] const MoeWorkspace &workspace() const noexcept {
    return workspace_;
  }

private:
  friend struct MoE;
  MoePlan(MoeShape shape, uint32_t rows, MoeConfig config);

  MoeShape shape_;
  uint32_t rows_;
  MoeConfig config_;
  uint32_t maximumTiles_;
  MoeWorkspace workspace_;
};

struct MoeBuffers final {
  metal::MetalBuffer input;
  // Empty, the output is the routed experts' sum alone.
  metal::MetalBuffer residual;
  metal::MetalBuffer output;
  MoeScratch scratch;
  // A decode step's lanes, a SplashLaneRows each; 0 for a prompt chunk, whose every row routes.
  uint32_t lanes = 0;
  metal::MetalBuffer laneRows;
  // The router's rows of MoeShape::routerInputSize; empty, input.
  metal::MetalBuffer routerInput = {};
};

// What moe_combine reads (kernels/shared/moe.metal).
struct MoeCombine final {
  metal::MetalBuffer expertOutput;
  metal::MetalBuffer routeRows;
  metal::MetalBuffer routingWeights;
  metal::MetalBuffer residual;
  MoeCombineParams params{};
};

struct MoE final {
  // 1 to SPLASH_PREFILL_EXPERT_ROWS rows.
  [[nodiscard]] static MoePlan plan(MoeShape shape, uint32_t rows, MoeConfig config);
  // A step is addRouting, a streamed block's load with addResident beside it, then addRouted. Steps that share a load
  // route first, then run in turn.
  static void addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers,
                         const BlockMoeWeights &weights, const MoePlan &plan);
  static void addResident(metal::CommandGraph &graph, const MoeBuffers &buffers,
                          const BlockMoeWeights &weights, const MoePlan &plan);
  // Separate steps for callers that supply a computed expert result before combining.
  static void addExpertOutputs(metal::CommandGraph &graph, const MoeBuffers &buffers,
                               const BlockMoeWeights &weights, const MoePlan &plan);
  static void addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                         const MoePlan &plan, const ShortConvVerify *convolution = nullptr);
  static void addRouted(metal::CommandGraph &graph, const MoeBuffers &buffers,
                        const BlockMoeWeights &weights, const MoePlan &plan,
                        const ShortConvVerify *convolution = nullptr);
  // The combine and the convolution of its rows in one dispatch, at most MOE_COMBINE_CONVOLUTION_ROWS
  // a lane; convolution.buffers.input is unread, and only the tape's combined rows are written.
  static void addCombineConvolution(metal::CommandGraph &graph, const MoeCombine &combine,
                                    const ShortConvVerify &convolution);
  // The routing of `rows` rows of `input` by a block's `router`,
  // `sharedScalarGate` (unread without shape.sharedGate) and `selectionBias`
  // (unread without shape.selectionBias or a SigmoidBiased router): the router's fp32
  // scores in `scores` (rows of shape.routerWidth()), then each row's top-k
  // experts and the shared slices with their routing weights in `selected`
  // and `routingWeights` (shape.routesPerToken() per row).
  static void addRoutes(metal::CommandGraph &graph, const metal::MetalBuffer &input, const QuantizedSegment &router,
                        const QuantizedSegment &sharedScalarGate, const metal::MetalBuffer &selectionBias,
                        const metal::MetalBuffer &scores,
                        const metal::MetalBuffer &selected, const metal::MetalBuffer &routingWeights, uint32_t rows,
                        MoeShape shape, FloatPlan routerPlan);
  // ReLU^2 in place on `elements` bf16 values (a multiple of 256): the
  // ReluSquared experts' activation, and that of a dense FFN beside them
  // (Nemotron-H's shared expert).
  static void addReluSquared(metal::CommandGraph &graph, const metal::MetalBuffer &values, uint64_t elements);
  // A streamed experts' load (MoeExpertStream::addLoad): the gate, up and
  // down projections of up to `jobs` experts, job j's projection z staged in
  // `staging` as native rows or as the planes its checkpoint stores, plane s
  // from sources[(3j + z) * params.source_planes + s] (bytes) on
  // (MoeExpertLoadParams), repacked into the planes of slot slots[j] of
  // `chunks` as `params` lays them out (its floor_slots and chunk_slots the
  // chunks'). The host step before it writes
  // the sources, the slots and the grid (expertLoadGroups threadgroups, the
  // jobs it staged, 3) into `grid`. Any slot may be written, so the dispatch
  // reaches every chunk.
  static void addExpertLoad(metal::CommandGraph &graph, const metal::MetalBuffer &staging,
                            const ExpertChunks &chunks, const metal::MetalBuffer &slots,
                            const metal::MetalBuffer &sources, const MoeExpertLoadParams &params, uint32_t jobs,
                            const metal::IndirectGrid &grid);
  // The threadgroups that repack one job's largest projection.
  [[nodiscard]] static uint32_t expertLoadGroups(const MoeExpertLoadParams &params) noexcept;
};

} // namespace splash::ops
