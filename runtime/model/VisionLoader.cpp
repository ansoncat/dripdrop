#include "model/VisionLoader.hpp"
#include "metal/abi/Vision.h"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/InklingVision.hpp"
#include "model/MuseGlimmerVision.hpp"
#include "model/PixtralVision.hpp"
#include "model/QwenVision.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightLayout.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <cerrno>
#include <functional>
#include <memory>
#include <system_error>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// A RADIO mmproj's source tensor of a dtype preparation reads (bindMmproj); 1.9.2's
// bindPlannedSections checks Qwen's own.
vision::Input input(std::string name, SourceTensor tensor) {
  if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
    throw WeightStoreError("vision tensor " + name + " in " + tensor.file->path().string() + " is " + tensor.dtype +
                           "; preparation reads BF16, F16 or F32");
  return {std::move(name), std::move(tensor)};
}

// RADIO's sections, in the order QwenVision.cpp reads them, from a
// nemotron_omni mmproj (no MLX source): the patch embedding (already in the
// image's [channel, patch-row, patch-col] order, no bias), positions, prefix
// tokens, each block's with its q, k and v weights and biases each one
// tensor (bindMmproj fuses them for an mmproj that does), the final norm if
// the layout has one, the merger's RMS weight and two projections, without
// biases, and last the video patch embedding (two frames' [channel,
// patch-row, patch-col] in a row, frame-major, also as stored).
void planRadio(const ops::VisionLayout &l, std::vector<Section> &sections) {
  const auto add = [&](std::string gguf, uint32_t rows, uint32_t columns = 1, bool follows = false) {
    Section section{"", std::move(gguf), rows, columns, rows, columns};
    section.follows = follows;
    sections.push_back(std::move(section));
  };
  const auto affine = [&](const std::string &gguf, uint32_t rows, uint32_t columns) {
    add(gguf + ".weight", rows, columns);
    add(gguf + ".bias", rows);
  };
  const auto norm = [&](const std::string &gguf) {
    add(gguf + ".weight", l.hiddenSize);
    add(gguf + ".bias", l.hiddenSize);
  };
  add("v.patch_embd.weight", l.hiddenSize, l.patchDimension);
  add("v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  add("v.class_embd", l.prefixTokens, l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const auto gguf = "v.blk." + std::to_string(i) + ".";
    norm(gguf + "ln1");
    for (const char *part : {"weight", "bias"})
      for (const char *head : {"q", "k", "v"})
        add(gguf + "attn_" + head + "." + part, l.hiddenSize, part[0] == 'w' ? l.hiddenSize : 1, *head != 'q');
    affine(gguf + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(gguf + "ln2");
    affine(gguf + "ffn_up", l.intermediateSize, l.hiddenSize);
    affine(gguf + "ffn_down", l.hiddenSize, l.intermediateSize);
  }
  if (l.finalNorm) norm("v.post_ln");
  add("mm.model.mlp.0.weight", l.mergedHiddenSize);
  add("mm.model.mlp.1.weight", l.mergerIntermediateSize, l.mergedHiddenSize);
  add("mm.model.mlp.3.weight", l.outputHiddenSize, l.mergerIntermediateSize);
  add("v.patch_embd.weight.1", l.hiddenSize, 2 * l.patchDimension);
}

// The sections of layout, in file order, placed after the header block:
// Inkling's as its tower plans them (inklingVisionPlan), RADIO's (planRadio)
// and Qwen's here.
Plan plan(const ops::VisionLayout &l) {
  if (l.tower == ops::VisionTower::Inkling) return inklingVisionPlan(l);
  Plan result{l.depth, l.patchSize, 0, {}};
  auto &sections = result.sections;
  if (ops::isRadioVision(l)) {
    planRadio(l, sections);
    // RADIO's BF16 sections, one of which may continue the one before it unaligned (Section::follows).
    uint64_t at = kWeightFileAlignment, end = at;
    for (auto &s : sections) {
      s.offset = s.follows ? end : at;
      end = s.offset + uint64_t(s.storedRows) * s.storedColumns * kBFloat16Bytes;
      at = alignWeightOffset(end);
    }
    result.bytes = at;
    return result;
  }
  const auto add = [&](std::string mlx, std::string gguf, uint32_t rows, uint32_t columns = 1,
                       uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    sections.push_back({"vision_tower." + mlx, std::move(gguf), rows, columns, paddedRows ? paddedRows : rows,
                        paddedColumns ? paddedColumns : columns});
    sections.back().tensors = {sections.back().gguf};
  };
  const auto affine = [&](const std::string &mlx, const std::string &gguf, uint32_t rows, uint32_t columns,
                          uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    add(mlx + ".weight", gguf + ".weight", rows, columns, paddedRows, paddedColumns);
    sections.back().projection = true;
    add(mlx + ".bias", gguf + ".bias", rows, 1, paddedRows);
  };
  const auto norm = [&](const std::string &mlx, const std::string &gguf) {
    add(mlx + ".weight", gguf + ".weight", l.hiddenSize);
    add(mlx + ".bias", gguf + ".bias", l.hiddenSize);
  };
  affine("patch_embed.proj", "v.patch_embd", l.hiddenSize, l.patchDimension);
  sections.front().patch = true;
  // One weight a temporal frame.
  sections.front().tensors.push_back("v.patch_embd.weight.1");
  add("pos_embed.weight", "v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const auto mlx = "blocks." + std::to_string(i) + ".", gguf = "v.blk." + std::to_string(i) + ".";
    norm(mlx + "norm1", gguf + "ln1");
    affine(mlx + "attn.qkv", gguf + "attn_qkv", 3 * l.hiddenSize, l.hiddenSize);
    affine(mlx + "attn.proj", gguf + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(mlx + "norm2", gguf + "ln2");
    affine(mlx + "mlp.linear_fc1", gguf + "ffn_up", l.intermediateSize, l.hiddenSize, l.paddedIntermediateSize);
    affine(mlx + "mlp.linear_fc2", gguf + "ffn_down", l.hiddenSize, l.intermediateSize, 0, l.paddedIntermediateSize);
  }
  norm("merger.norm", "v.post_ln");
  affine("merger.linear_fc1", "mm.0", l.mergedHiddenSize, l.mergedHiddenSize);
  affine("merger.linear_fc2", "mm.2", l.outputHiddenSize, l.mergedHiddenSize);
  vision::placeSections(result);
  return result;
}

// Binds the tower under the prefix that holds its patch embedding. MLX's Conv3d patch weight is in another order than
// the image's; the two other shapes are in it already.
void bindCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const uint64_t p = layout.patchSize;
  const std::string mlxPrefix = "vision_tower.";
  const auto holds = [&](std::string_view prefix) {
    return checkpoint.find(std::string(prefix) + "patch_embed.proj.weight") != nullptr;
  };
  // Without a match MLX's prefix, which the refusal then names.
  const auto found = std::ranges::find_if(vision::kCheckpointPrefixes, holds);
  const std::string prefix =
      found == std::ranges::end(vision::kCheckpointPrefixes) ? mlxPrefix : std::string(*found);
  vision::CheckpointTensors source(checkpoint);
  for (auto &s : plan.sections) {
    const std::string name = prefix + s.mlx.substr(mlxPrefix.size());
    if (s.patch) {
      const std::vector<uint64_t> mlxPatch{s.rows, 2, p, p, 3}, imagePatch{s.rows, 3, 2, p, p},
          flatPatch{s.rows, 3 * 2 * p * p};
      s.inputs.push_back(source.input(name, {mlxPatch, imagePatch, flatPatch}));
      // Only MLX's order needs reordering.
      s.patch = s.inputs.back().tensor.shape == mlxPatch;
    } else {
      s.inputs.push_back(source.input(name, {s.columns == 1 ? std::vector<uint64_t>{s.rows}
                                                            : std::vector<uint64_t>{s.rows, s.columns}}));
    }
  }
  vision::placeQuantizedMatrices(plan);
}

void requireMmprojMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.projector_type", "qwen3vl_merger", layout, SPLASH_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.use_gelu") != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_gelu");
  // A deepstack block feeds the language model through tensors this tower does not have.
  const auto deepstack = gguf.numericArray("clip.vision.is_deepstack_layers");
  if (!deepstack || deepstack->size() != layout.depth)
    throw WeightStoreError("vision metadata must list clip.vision.is_deepstack_layers per block");
  if (std::any_of(deepstack->begin(), deepstack->end(), [](double x) { return x != 0; }))
    throw WeightStoreError("vision deepstack layers are unsupported");
}

// The metadata of a clip nemotron_omni mmproj of RADIO's layout: its image
// normalization the CLIP mean and std the kernels compile, as the f32 values
// the GGUF holds.
void requireRadioMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  if (metadata.architecture() != "clip" || metadata.stringValue("clip.projector_type") != "nemotron_omni")
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads},
           {"clip.vision.projector.scale_factor", layout.spatialMerge},
           {"clip.use_gelu", 1}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) || std::abs(*epsilon - float(SPLASH_VISION_NORM_EPSILON)) > 1e-12)
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  constexpr float mean[3] = {0.48145466F, 0.4578275F, 0.40821073F}, deviation[3] = {0.26862954F, 0.26130258F,
                                                                                      0.27577711F};
  for (const auto &[key, expected] : {std::pair{"clip.vision.image_mean", mean}, std::pair{"clip.vision.image_std",
                                                                                          deviation}}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 || !std::equal(values->begin(), values->end(), expected,
                                                      [](double x, float y) { return float(x) == y; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

// GGUF: a qwen3vl_merger mmproj describing this tower, all of whose tensors
// preparation uses. The patch embedding is one [channel, patch-row,
// patch-col] weight per temporal frame (v.patch_embd.weight and .weight.1).
// A nemotron_omni mmproj describes RADIO (requireRadioMetadata); its patch
// embedding is one frame's, and v.patch_embd.weight.1 a video tubelet's two
// frames (six channels). Its q, k and v may be one attn_qkv tensor (llama.cpp's
// converter for Super), which then fills the three sections they follow in;
// its position table may carry a trailing extent of 1.
void bindMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  if (!ops::isRadioVision(layout)) {
    requireMmprojMetadata(gguf, layout);
    vision::bindPlannedSections(gguf, kQwenVisionFormats, plan);
    return;
  }
  requireRadioMetadata(gguf, layout);
  if (gguf.find("v.blk.0.attn_qkv.weight")) {
    std::erase_if(plan.sections, [](vision::Section &s) {
      const auto at = s.gguf.find(".attn_");
      if (at == std::string::npos || s.gguf.size() < at + 8) return false;
      const char head = s.gguf[at + 6];
      if (head == 'q' && s.gguf[at + 7] == '.') {
        s.gguf.replace(at + 6, 1, "qkv");
        s.rows *= 3;
        s.storedRows *= 3;
      }
      return (head == 'k' || head == 'v') && s.gguf[at + 7] == '.';
    });
  }
  const uint64_t p = layout.patchSize;
  std::set<std::string, std::less<>> used;
  for (auto &s : plan.sections) {
    for (uint32_t frame = 0; frame < (s.patch ? 2u : 1u); ++frame) {
      std::string name = s.gguf + (frame ? ".1" : "");
      GgufTensor t = gguf.require(name);
      while (t.dims.size() > 2 && t.dims.back() == 1) t.dims.pop_back();
      const bool radioPatch = (&s == &plan.sections.front() || s.gguf == "v.patch_embd.weight.1");
      const std::vector<uint64_t> shape = s.patch          ? std::vector<uint64_t>{p, p, 3, s.rows}
                                          : radioPatch     ? std::vector<uint64_t>{p, p, s.columns / (p * p), s.rows}
                                          : s.columns == 1 ? std::vector<uint64_t>{s.rows}
                                                           : std::vector<uint64_t>{s.columns, s.rows};
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      used.insert(name);
      s.inputs.push_back(input(std::move(name), {&gguf.source(), dtype, t.dims, t.offset, t.bytes}));
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
}

// How a tower's image is laid out, bound to either kind of source and read back.
struct TowerImage {
  Plan (*plan)(const ops::VisionLayout &);
  void (*bindCheckpoint)(const SafetensorsCheckpoint &, const ops::VisionLayout &, Plan &);
  void (*bindMmproj)(const GgufFile &, const ops::VisionLayout &, Plan &);
  ops::VisionWeights (*read)(WeightFile &, const ops::VisionLayout &, const Plan &);
};

// The image of the layout's tower. Qwen's and RADIO's sections are the
// fork's plan's; RADIO loads from a GGUF mmproj only.
const TowerImage &towerImage(const ops::VisionLayout &layout) {
  static constexpr TowerImage kQwen{plan, bindCheckpoint, bindMmproj, readQwenVision};
  static constexpr TowerImage kInkling{inklingVisionPlan, bindInklingCheckpoint, bindInklingMmproj, readInklingVision};
  static constexpr TowerImage kMuseGlimmer{museGlimmerVisionPlan, bindMuseGlimmerCheckpoint,
                                           bindMuseGlimmerMmproj, readMuseGlimmerVision};
  static constexpr TowerImage kPixtral{pixtralVisionPlan, bindPixtralCheckpoint, bindPixtralMmproj, readPixtralVision};
  static constexpr TowerImage kRadio{
      plan,
      [](const SafetensorsCheckpoint &, const ops::VisionLayout &, Plan &) {
        throw WeightStoreError("RADIO's vision tower loads from a GGUF mmproj only");
      },
      bindMmproj,
      [](WeightFile &file, const ops::VisionLayout &tower, const Plan &) { return readRadioVision(file, tower); }};
  if (layout.tower == ops::VisionTower::Radio) return kRadio;
  if (layout.tower == ops::VisionTower::MuseGlimmer) return kMuseGlimmer;
  if (layout.tower == ops::VisionTower::Pixtral) return kPixtral;
  return layout.tower == ops::VisionTower::Inkling ? kInkling : kQwen;
}
} // namespace

// Shared with the image's writer, which outlives the loader's call.
struct VisionLoader::Planned {
  ops::VisionLayout layout;
  std::unique_ptr<SafetensorsCheckpoint> checkpoint;
  std::unique_ptr<WeightSource> mmproj;
  Plan plan;
  void checkUnchanged() const {
    if (checkpoint) checkpoint->checkUnchanged();
    else mmproj->checkUnchanged();
  }
};

VisionLoader::VisionLoader(const std::filesystem::path &directory, VisionSource source,
                           const ops::VisionLayout &layout, SourceContents contents) {
  requireVisionLayout(layout);
  auto planned = std::make_shared<Planned>();
  planned->layout = layout;
  const TowerImage &tower = towerImage(layout);
  planned->plan = tower.plan(layout);
  if (source == VisionSource::Safetensors) {
    planned->checkpoint = std::make_unique<SafetensorsCheckpoint>(directory, contents);
    tower.bindCheckpoint(*planned->checkpoint, layout, planned->plan);
  } else if (source == VisionSource::Gguf) {
    planned->mmproj = std::make_unique<WeightSource>(directory / "mmproj.gguf");
    const GgufFile mmproj(std::array<WeightSource *, 1>{planned->mmproj.get()}, contents);
    tower.bindMmproj(mmproj, layout, planned->plan);
  } else {
    throw WeightStoreError("only MLX and GGUF vision sources are written into images");
  }
  planned_ = std::move(planned);
}

VisionLoader::~VisionLoader() = default;

const ops::VisionLayout &VisionLoader::layout() const noexcept { return planned_->layout; }

const vision::Plan &VisionLoader::imagePlan() const noexcept { return planned_->plan; }

ImagePlan VisionLoader::image() const {
  return {"vision/model.bin", std::string(kVisionMagic), planned_->layout.depth, 0, planned_->plan.bytes,
          [planned = planned_](std::span<uint8_t> bytes, const metal::MetalBuffer &) {
            vision::writeVision(bytes, planned->plan);
            planned->checkUnchanged();
          },
          0, std::make_shared<const std::vector<gguf::Fill>>(vision::parsedBytes(planned_->plan)),
          vision::imageFormats(planned_->plan)};
}

void VisionLoader::check() const {
  const ImagePlan plan = image();
  const uint64_t bytes = plan.bytes;
  void *memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (memory == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "cannot map the vision image");
  const std::unique_ptr<void, std::function<void(void *)>> mapped(memory, [bytes](void *m) { munmap(m, bytes); });
  plan.write(std::span<uint8_t>(static_cast<uint8_t *>(memory), bytes), {});
}

VisionTowerWeights loadVisionTowerWeights(metal::MetalBackend &backend, WeightImages &images,
                                          const VisionLoader &source, bool deferred) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const ops::VisionLayout &layout = source.layout();
  VisionTowerWeights result;
  const ImagePlan plan = source.image();
  WeightFile file = images.load(plan, deferred);
  result.tensors = towerImage(layout).read(file, layout, source.imagePlan());
  result.files.push_back(file.finish());
  result.imageBytes = plan.bytes;
  result.actualAllocatedBytes =
      images.deferredBytes() + metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

// The writer relies on these relations: padding only adds rows or columns, and patch frames, patch padding, the
// projector's middle matrix and the position table's presence are as in the tower's own layout.
void requireVisionLayout(const ops::VisionLayout &layout) {
  const ops::VisionLayout own = ops::visionLayout(layout.tower, layout.outputHiddenSize);
  const uint32_t frames = own.patchDimension / (ops::kImageChannels * own.patchSize * own.patchSize);
  if (!layout.depth || !layout.hiddenSize || !layout.patchDimension || !layout.intermediateSize ||
      !layout.paddedIntermediateSize || !layout.mergedHiddenSize || !layout.outputHiddenSize || !layout.heads ||
      !layout.headDimension || !layout.patchSize || !layout.spatialMerge ||
      (own.positionGridSide != 0) != (layout.positionGridSide != 0) ||
      layout.heads * layout.headDimension != layout.hiddenSize ||
      layout.paddedIntermediateSize < layout.intermediateSize ||
      layout.mergedHiddenSize != layout.hiddenSize * layout.spatialMerge * layout.spatialMerge ||
      layout.patchDimension != ops::kImageChannels * frames * layout.patchSize * layout.patchSize ||
      layout.paddedPatchDimension < layout.patchDimension ||
      (own.paddedPatchDimension == own.patchDimension && layout.paddedPatchDimension != layout.patchDimension) ||
      (own.projectorHiddenSize != 0) != (layout.projectorHiddenSize != 0))
    throw WeightStoreError("vision layout is inconsistent");
}

} // namespace splash::model
