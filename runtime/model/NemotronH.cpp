#include "NemotronH.hpp"

#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/NemotronHTarget.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SparseRowStore.hpp"

#include <algorithm>

namespace splash::model {

namespace {

// A layer's weights; a MoE layer's routed experts are block `block` of
// `experts` (openMoeExperts).
NemotronHLayerWeights readLayer(WeightFile &file, const NemotronHLayout &layout, uint32_t index,
                                const MoeExperts &experts, uint32_t block) {
  const auto f32 = [&](uint32_t width, std::string_view label) { return readNorm(file, width, true, label, layout.rmsEpsilon).buffer; };
  NemotronHLayerWeights layer;
  layer.norm = readNorm(file, layout.hiddenSize, true, "block-norm", layout.rmsEpsilon);
  switch (NemotronHLayout::block(layout, index)) {
  case NemotronBlock::Mamba: {
    NemotronMambaWeights m;
    m.in = readBlockProjection(file, layout.mambaInProjectionRows, layout.hiddenSize, "ssm-in");
    m.mixer.convolution = f32(layout.convolutionDimension * kGdnConvolutionTaps, "ssm-conv");
    m.mixer.convolutionBias = f32(layout.convolutionDimension, "ssm-conv-bias");
    m.mixer.dtBias = f32(layout.gdnValueHeads, "ssm-dt-bias");
    m.mixer.a = f32(layout.gdnValueHeads, "ssm-a");
    m.mixer.d = f32(layout.gdnValueHeads, "ssm-d");
    m.mixer.norm = f32(layout.mambaInnerSize, "ssm-norm");
    m.out = readBlockProjection(file, layout.hiddenSize, layout.mambaInnerSize, "ssm-out");
    layer.block = std::move(m);
    break;
  }
  case NemotronBlock::Attention: {
    ops::BlockWeights qkv;
    uint32_t offset = 0;
    for (const std::string_view label : {"attn-q", "attn-k", "attn-v"}) {
      ops::QuantizedSegment segment = readQuantizedSegment(file, label);
      segment.columnOffset = offset;
      offset += segment.outputSize;
      qkv.segments.push_back(std::move(segment));
    }
    if (offset != layout.packedFullWidth) throw WeightStoreError("Nemotron-H attention q | k | v has unexpected rows");
    QwenAttentionWeights a;
    a.inputProjection = {offset, layout.hiddenSize, std::move(qkv)};
    a.outputProjection = readBlockProjection(file, layout.hiddenSize, layout.attentionWidth, "attn-output");
    layer.block = std::move(a);
    break;
  }
  case NemotronBlock::Moe: {
    NemotronMoeWeights m;
    const uint32_t count = NemotronHLayout::layerExperts(layout, index);
    m.experts.router = readQuantizedSegment(file, "router");
    m.experts.selectionBias = f32(count, "exp-probs-bias");
    // Without a latent (Lightning's, Cascade-3's), the experts read the
    // hidden rows and add to them.
    if (layout.moeLatentSize)
      m.latentDown = readBlockProjection(file, layout.moeLatentSize, layout.hiddenSize, "latent-down");
    if (!experts.store) {
      m.experts.up.routed = readQuantizedSegment(file, "experts-up");
      m.experts.down.routed = readQuantizedSegment(file, "experts-down");
      m.experts.slotTable = experts.resident;
      m.experts.slots = count;
      m.experts.chunks = ops::residentExpertChunks(m.experts);
    }
    m.experts.expertScales = file.section(
        checkedMultiply<WeightStoreError>(uint64_t{3} * count, kFloat32Bytes, "expert scale bytes"), "expert-scales");
    if (layout.moeLatentSize)
      m.latentUp = readBlockProjection(file, layout.hiddenSize, layout.moeLatentSize, "latent-up");
    m.sharedUp = readBlockProjection(file, layout.sharedIntermediateSize, layout.hiddenSize, "shared-up");
    m.sharedDown = readBlockProjection(file, layout.hiddenSize, layout.sharedIntermediateSize, "shared-down");
    // The store keeps the block's router and selection bias, which predict
    // its routes.
    if (experts.store) experts.store->bind(block, m.experts);
    m.shape = layout.moeBlockShape();
    m.shape.experts = count;
    m.shape.expertIntermediateSize = NemotronHLayout::layerExpertWidth(layout, index);
    // The fork's: the block's int8 up pass, where its format takes int8 rows (moe_expert_int8_up_s0).
    const ops::BlockMoeWeights *const self = &m.experts;
    m.shape.int8Routes = ops::moeInt8Routes({&self, 1}, ops::ExpertActivation::ReluSquared);
    if (!m.shape.valid()) throw WeightStoreError("Nemotron-H MoE block has no compiled shape");
    layer.block = std::move(m);
    break;
  }
  }
  return layer;
}

} // namespace

// Grid-lookup experts in any block keep every block's ReLU² passes staged
// (ops::MoeShape::anyGridLookupExperts): Bolt's IQ2_XXS, Super's IQ3_XXS ups.
void markGridLookupExperts(std::vector<NemotronHLayerWeights> &layers) {
  const bool grid = std::ranges::any_of(layers, [](const NemotronHLayerWeights &layer) {
    const auto *m = std::get_if<NemotronMoeWeights>(&layer.block);
    return m && (ops::gridLookup(m->experts.up.routed.formatId) || ops::gridLookup(m->experts.down.routed.formatId));
  });
  for (NemotronHLayerWeights &layer : layers)
    if (auto *m = std::get_if<NemotronMoeWeights>(&layer.block)) m->shape.anyGridLookupExperts = grid;
}

NemotronHWeights loadNemotronHWeights(metal::MetalBackend &backend, const NemotronHLayout &layout,
                                      const QwenTargetFiles &files) {
  const auto *loader = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files);
  if (!loader) throw WeightStoreError(std::string(layout.family) + " loads from a GGUF only");
  GgufTargetLoader &gguf = loader->get();
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  NemotronHWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  // Its MoE layers' experts, in a store when they stream: its blocks those
  // layers, in order (gguf::streamedExperts).
  MoeExperts experts;
  if (gguf.streamsExperts())
    experts.store = std::make_shared<ExpertStore>(backend, gguf.streamedExperts(), layout.moeBlockShape(),
                                                  gguf.expertStoreOptions());
  else
    experts.resident = residentExpertSlots(backend, layout.experts);
  result.experts = experts.store;
  for (uint32_t index = 0, block = 0; index < layout.layers; ++index) {
    WeightFile file = gguf.layer(index);
    result.layers.push_back(readLayer(file, layout, index, experts, block));
    block += NemotronHLayout::block(layout, index) == NemotronBlock::Moe;
    result.files.push_back(file.finish());
  }
  markGridLookupExperts(result.layers);
  {
    WeightFile file = gguf.head();
    result.finalNorm = readNorm(file, layout.hiddenSize, true, "final-norm", layout.rmsEpsilon);
    // Split planes and their norms where the loader split the head (TargetImages::splitHead).
    result.logitsProjection = readHead(file, layout.vocabularySize, layout.hiddenSize);
    result.files.push_back(file.finish());
  }
  {
    WeightFile file = gguf.embedding();
    result.tokenEmbedding = readBlockEmbedding(file, layout.vocabularySize, layout.hiddenSize, "embedding");
    result.files.push_back(file.finish());
  }
  result.manifestFingerprintSha256 = weightManifestFingerprint(result.files);
  result.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

QwenTargetGeometry qwenTargetGeometry(const NemotronHWeights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.moeBlockOverride = weights.layout.moeBlockShape();
  geometry.kvLayout = weights.layout.kvLayout();
  geometry.stateLayout = weights.layout.gdnStateLayout();
  // The runtime sizes its MoE scratch for the geometry's shape, of the most
  // experts and the widest, and its formats, which every block's plans take
  // (NemotronHTarget) so that a block of other formats needs no more.
  std::vector<const ops::BlockMoeWeights *> moeBlocks;
  for (const NemotronHLayerWeights &layer : weights.layers)
    std::visit(
        [&](const auto &block) {
          using Block = std::decay_t<decltype(block)>;
          if constexpr (std::is_same_v<Block, NemotronMoeWeights>) {
            for (const ops::Projection *p : {&block.latentDown, &block.latentUp, &block.sharedUp, &block.sharedDown})
              if (p->outputSize) geometry.include(*p);
            moeBlocks.push_back(&block.experts);
            geometry.moeAnyGridLookupExperts |= block.shape.anyGridLookupExperts;
            geometry.moeMinExperts =
                geometry.moeMinExperts ? std::min(geometry.moeMinExperts, block.shape.experts) : block.shape.experts;
          } else if constexpr (std::is_same_v<Block, NemotronMambaWeights>) {
            geometry.include(block.in);
            geometry.include(block.out);
          } else {
            geometry.include(block.inputProjection);
            geometry.include(block.outputProjection);
          }
        },
        layer.block);
  geometry.moeRouterFormat = ops::moeRouterFormat(moeBlocks);
  geometry.moeInt8Routes = ops::moeInt8Routes(moeBlocks, ops::ExpertActivation::ReluSquared);
  geometry.prefillProjections = geometry.decodeProjections;
  geometry.include(weights.logitsProjection);
  // The draft's head over its subset of the vocabulary (QwenTargetGeometry::finish).
  ops::ProjectionShape subset = weights.logitsProjection.shape();
  subset.outputSize = geometry.draftVocabulary.columns(geometry.vocabularySize);
  geometry.decodeProjections.push_back(subset);
  for (auto *shapes : {&geometry.prefillProjections, &geometry.decodeProjections}) {
    std::sort(shapes->begin(), shapes->end());
    shapes->erase(std::unique(shapes->begin(), shapes->end()), shapes->end());
  }
  return geometry;
}

std::unique_ptr<QwenTarget> makeQwenTarget(const NemotronHWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<NemotronHTarget>(weights, geometry, backend, operators, prefillChunks);
}

SparseRowStoreOptions streamedTableRows(const NemotronHLayout &) { return {}; }

} // namespace splash::model
