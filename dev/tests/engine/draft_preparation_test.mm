// A tiny DFlash2 draft checkpoint written into its block images, every byte
// against independent oracles: each copied tensor as stored, and each
// projection's planes the CPU reference's of the af4g64 rows
// run_draft_preparation.py quantizes as MLX does (FIXTURE/expected). Then
// the writer over memory of 0xFF bytes writes every byte, each image matches
// its golden hash, again once the images are released and restored, and the
// draft loader reads the images.
//
//   draft-preparation METALLIB FIXTURE GOLDENS
// GOLDENS is dev/tests/fixtures/weight-goldens/goldens.json; its README says
// how to update it.
#include "GgufFixtures.hpp"
#include "GgufFormatReference.hpp"
#include "MuseGlimmerCheckpoints.hpp"
#include "TestAdmission.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/Embedding.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <vector>

using namespace gguf_fixtures;
using namespace gguf_reference;

namespace {

namespace ops = splash::ops;
using splash::metal::MetalBackend;

// The draft fixture: two layers of width 256, two KV heads.
model::DFlashDraftLayout tinyDraftLayout() {
  model::DFlashDraftLayout layout;
  layout.layers = 2;
  layout.hiddenSize = 256;
  layout.vocabularySize = 256;
  layout.dynamicSize = 256;
  layout.qkvSize = 512;
  layout.attentionSize = 256;
  layout.intermediateSize = 256;
  layout.attentionHeadDimension = 64;
  layout.rotaryTheta = 10'000'000.0F;
  layout.targetLayerCount = 1;
  layout.selectorRank = 256;
  layout.kvHeads = 2;
  return layout;
}

std::vector<uint8_t> tensorBytes(const model::SourceTensor &tensor) {
  std::vector<uint8_t> bytes(tensor.bytes);
  tensor.read(0, bytes);
  return bytes;
}

std::vector<uint8_t> bytesOf(std::span<const uint8_t> bytes) { return {bytes.begin(), bytes.end()}; }

// Whether `image` holds `bytes` at `offset`.
bool holds(const std::vector<uint8_t> &image, uint64_t offset, const std::vector<uint8_t> &bytes) {
  return offset + bytes.size() <= image.size() && std::equal(bytes.begin(), bytes.end(), image.begin() + offset);
}

// Each copy of the planned image as stored in the checkpoint, and the planes
// of each projection the CPU reference's of its parts' expected rows.
void checkImage(const std::vector<uint8_t> &image, const model::gguf::Image &plan,
                const model::SafetensorsCheckpoint &checkpoint, const model::SafetensorsCheckpoint &expected) {
  for (const model::gguf::Copy &copy : plan.copies)
    check(holds(image, copy.destination, tensorBytes(checkpoint.require(copy.source.name))),
          plan.name + " " + copy.source.name + ": as stored");
  for (const model::gguf::Repack &step : plan.repacks) {
    std::vector<uint8_t> native;
    for (const model::gguf::TensorRows &source : step.sources) {
      const std::vector<uint8_t> rows = tensorBytes(expected.require(source.name));
      native.insert(native.end(), rows.begin(), rows.end());
    }
    const Fmt f = Fmt(step.format);
    native.resize(size_t(step.rows) * rowBytes(f, uint32_t(step.columns)), 0);
    const Packed planes = repack(f, native, uint32_t(step.rows), uint32_t(step.columns), nullptr);
    check(step.format == GGUF_FMT_AF4G64 && holds(image, step.plane0, planes.w0) && holds(image, step.meta, planes.meta),
          plan.name + " " + step.sources.front().name + ": af4g64 planes of MLX's quantization");
  }
}

// A checkpoint that ships its mask token's embedding beside its weights
// (mask_embedding.safetensors): model.bin holds it after the codebooks, the
// loader reads it as shipped, and each lane's mask rows of the draft input
// take it, the lane's anchor row as the table gave it. An embedding of
// another shape is refused.
void checkMaskEmbedding(MetalBackend &backend, const std::filesystem::path &root,
                        const model::DFlashDraftLayout &layout) {
  const splash::test::TemporaryDirectory directory("splash-draft-mask");
  for (const auto &entry : std::filesystem::directory_iterator(root))
    if (entry.path().extension() == ".safetensors")
      std::filesystem::copy_file(entry.path(), directory.path() / entry.path().filename());
  const uint64_t rowBytes = uint64_t{layout.hiddenSize} * 2;
  std::vector<uint8_t> mask(rowBytes);
  for (uint32_t column = 0; column < layout.hiddenSize; ++column) {
    const uint16_t bits = uint16_t(0x3400 + column);
    std::memcpy(mask.data() + uint64_t{column} * 2, &bits, 2);
  }
  const std::filesystem::path path = directory.path() / "mask_embedding.safetensors";
  splash::test::writeSyntheticShard(path, {{"mask_embedding", "BF16", {layout.hiddenSize}, mask}});
  model::WeightImages images(backend, "mask fixture");
  model::DraftCheckpointLoader loader(backend, images, directory.path(), layout);
  check(loader.hasMaskEmbedding(), "the loader finds the mask embedding the checkpoint ships");
  const model::DFlashDraftWeights draft = model::loadDFlashDraftWeights(backend, loader, layout);
  check(draft.maskEmbedding && bytesOf(model::contentsOf(draft.maskEmbedding)) == mask,
        "the draft reads the mask embedding as shipped");
  // Two lanes of poisoned draft input rows.
  const uint32_t lanes = 2, rows = lanes * SPLASH_DRAFT_QUERY_ROWS;
  const auto input =
      backend.allocateBuffer(rows * rowBytes, splash::metal::BufferStorage::Shared, "draft input rows");
  std::memset(input.contents(), 0xA5, rows * rowBytes);
  splash::metal::CommandGraph graph;
  ops::Embedding::addDraftMaskRows(graph, draft.maskEmbedding, input, layout.hiddenSize, lanes);
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  const std::vector<uint8_t> written = bytesOf(model::contentsOf(input));
  bool set = true;
  for (uint32_t row = 0; row < rows; ++row) {
    const auto begin = written.begin() + row * rowBytes;
    set = set && (row % SPLASH_DRAFT_QUERY_ROWS
                      ? std::equal(mask.begin(), mask.end(), begin)
                      : std::all_of(begin, begin + rowBytes, [](uint8_t byte) { return byte == 0xA5; }));
  }
  check(set, "each lane's mask rows take the mask embedding, its anchor row as it was");
  splash::test::writeSyntheticShard(path, {{"mask_embedding", "BF16", {layout.hiddenSize / 2}, {}}});
  std::string reason;
  try {
    const model::SafetensorsCheckpoint checkpoint(directory.path());
    static_cast<void>(model::planDraftImages(checkpoint, layout));
  } catch (const std::exception &error) {
    reason = error.what();
  }
  check(reason.find("source tensor shape does not match: mask_embedding") != std::string::npos,
        "a mask embedding of another shape is refused by its shape: " + reason);
}

// Why the draft fails to plan once `tensor` replaces the tensor of its name;
// empty where it plans.
std::string draftRefusal(const model::DFlashDraftLayout &layout, const splash::test::SyntheticTensor &tensor) {
  const splash::test::TemporaryDirectory directory("splash-draft-refused");
  std::vector<splash::test::SyntheticTensor> tensors = splash::test::draftTensors(layout);
  for (splash::test::SyntheticTensor &stored : tensors)
    if (stored.name == tensor.name) stored = tensor;
  splash::test::writeSyntheticShard(directory.path() / "model.safetensors", tensors);
  try {
    const model::SafetensorsCheckpoint checkpoint(directory.path());
    static_cast<void>(model::planDraftImages(checkpoint, layout));
  } catch (const std::exception &error) {
    return error.what();
  }
  return "";
}

// A draft quantized before, as an MLX 4-bit conversion stores a projection
// (U32 codes, eight to a word), is refused for what it is: the draft loads
// from its release's BF16 tensors. A norm stored as F32, which a draft copies
// as stored, is refused by its dtype alone.
void checkQuantizedDraft(const model::DFlashDraftLayout &layout) {
  const std::string projection = "layers.0.attention_conv.kernel_projection.weight";
  const std::string quantized =
      draftRefusal(layout, {projection, "U32", {layout.dynamicSize, layout.hiddenSize / 8}});
  check(quantized.find("BF16") != std::string::npos && quantized.find(projection + " is U32") != std::string::npos &&
            quantized.find("quantized before") != std::string::npos,
        "a quantized draft is refused as one, not as a shape: " + quantized);
  const std::string norm = "norm.weight";
  const std::string wide = draftRefusal(layout, {norm, "F32", {layout.hiddenSize}});
  check(wide.find("BF16") != std::string::npos && wide.find(norm + " is F32") != std::string::npos &&
            wide.find("quantized before") == std::string::npos,
        "an F32 norm is refused by its dtype, not as a draft quantized before: " + wide);
}

// The packed assistant keeps its convolutions and selector as BF16 sources.
// Check every Q4_K plane, including the order of the three fused projections.
void checkPackedDraft(MetalBackend &backend, model::DFlashDraftLayout layout) {
  using splash::test::SyntheticTensor;
  splash::test::TemporaryDirectory directory("splash-draft-packed");
  const auto path = directory.path() / "model.safetensors";
  std::vector<SyntheticTensor> tensors;
  for (const auto &tensor : splash::test::draftTensors(layout)) {
    if (tensor.name != "fc.weight" && !tensor.name.ends_with("_proj.weight")) {
      tensors.push_back(tensor);
      continue;
    }
    const uint64_t rows = tensor.shape[0];
    std::vector<uint8_t> codes(rows * 128), scales, offsets;
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t(i * 7 + i / 128 + tensors.size());
    for (size_t row = 0; row < rows; ++row) {
      scales.insert(scales.end(), {0x23, 0x24});
      offsets.insert(offsets.end(), {0x87, 0xc7});
    }
    tensors.push_back({tensor.name + "_packed", "U8", {rows, 128}, std::move(codes)});
    tensors.push_back({tensor.name + "_scale", "F16", {rows, 1}, std::move(scales)});
    tensors.push_back({tensor.name + "_offset", "F16", {rows, 1}, std::move(offsets)});
  }
  layout.fractionalQ4 = true;
  splash::test::writeSyntheticShard(path, tensors);
  {
    model::WeightImages images(backend, "packed draft");
    model::DraftCheckpointLoader loader(backend, images, directory.path(), layout);
    const auto draft = model::loadDFlashDraftWeights(backend, loader, layout);
    const model::SafetensorsCheckpoint checkpoint(directory.path());
    const auto plans = model::planDraftImages(checkpoint, layout);
    const auto contents = images.contents();
    uint32_t packed = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
      const auto image = bytesOf(contents[i].bytes);
      for (const auto &step : plans[i].repacks) {
        if (step.format != GGUF_FMT_Q4K) {
          check(step.format == GGUF_FMT_AF4G64, "BF16 draft projections remain af4g64");
          continue;
        }
        std::vector<uint8_t> native;
        for (const auto &source : step.sources) {
          const auto codes = tensorBytes(checkpoint.require(source.name + ".weight_packed"));
          for (size_t at = 0; at < codes.size(); at += 128) {
            auto block = fractionalQ4K(codes.data() + at, 0x2423, 0xc787);
            native.insert(native.end(), block.begin(), block.end());
          }
          ++packed;
        }
        const auto planes = repack(Q4K, native, uint32_t(step.rows), uint32_t(step.columns), nullptr);
        check(holds(image, step.plane0, planes.w0) && holds(image, step.meta, planes.meta),
              step.sources.front().name + ": packed draft Q4_K planes");
      }
    }
    check(packed == 7 * layout.layers + 1 && draft.contextProjection.blocks().segments.front().formatId == GGUF_FMT_Q4K,
          "all and only the attention, MLP and context projections load as Q4_K");
  }
  const auto refuses = [&](const std::string &name) {
    splash::test::writeSyntheticShard(path, tensors);
    std::string reason;
    try {
      const model::SafetensorsCheckpoint checkpoint(directory.path());
      static_cast<void>(model::planDraftImages(checkpoint, layout));
    } catch (const std::exception &error) { reason = error.what(); }
    check(reason.find(name) != std::string::npos, "refuse malformed packed assistant tensor " + name + ": " + reason);
  };
  tensors.push_back({"fc.weight", "BF16", {256, 256}});
  refuses("fc");
  tensors.pop_back();
  std::erase_if(tensors, [](const auto &t) { return t.name == "layers.0.self_attn.k_proj.weight_offset"; });
  refuses("layers.0.self_attn.k_proj.weight_offset");
}

} // namespace

// A Qwen3 DSpark checkpoint (Lightning's draft, DraftSelectorKind::Markov)
// of tinyDraftLayout's sizes: no convolutions, its sinks named
// attention_sink_bias, its mask embedding its token table's mask token row
// and its Markov head's markov_w1 rows and markov_w2 float rows, each read
// as stored, or with markovQ8_0 markov_w2's rows as ggml's
// quantize_row_q8_0_ref writes them (gguf_reference::quantizeQ8_0), a block
// of 0 as 0 and one whose 1 / d overflows as q of 0, in an image of other
// formats.
void checkMarkovDraft(MetalBackend &backend) {
  model::DFlashDraftLayout layout = tinyDraftLayout();
  layout.convolutions = false;
  layout.attentionSinks = true;
  layout.selector = model::DraftSelectorKind::Markov;
  layout.markovRank = 64;
  layout.maskToken = 7;
  const uint64_t hidden = layout.hiddenSize, vocabulary = layout.vocabularySize, rank = layout.markovRank;
  const uint64_t kv = layout.contextKvSize() / 2, heads = layout.attentionSize / layout.attentionHeadDimension;
  // Distinct bytes of a tensor of `values` BF16 values.
  uint8_t seed = 0;
  const auto distinct = [&](uint64_t values) {
    std::vector<uint8_t> bytes(values * 2);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 7 + seed);
    ++seed;
    return bytes;
  };
  const std::vector<uint8_t> table = distinct(vocabulary * hidden), w1 = distinct(vocabulary * rank),
                             sinks = distinct(heads);
  // Finite BF16 values (Q8_0 refuses others), exact: k / 64 for k in [-125, 125].
  std::vector<uint8_t> w2(vocabulary * rank * 2);
  for (uint64_t i = 0; i < vocabulary * rank; ++i) {
    const float value = float(int(i * 37 % 251) - 125) / 64.0F;
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    const uint16_t high = uint16_t(bits >> 16);
    std::memcpy(w2.data() + 2 * i, &high, 2);
  }
  // A block of 0, and one whose largest value is BF16's smallest subnormal.
  std::fill(w2.begin(), w2.begin() + 2 * 64, uint8_t{0});
  w2[2 * 32] = 1;
  std::vector<splash::test::SyntheticTensor> tensors{
      {"embed_tokens.weight", "BF16", {vocabulary, hidden}, table},
      {"markov_head.markov_w1.weight", "BF16", {vocabulary, rank}, w1},
      {"markov_head.markov_w2.weight", "BF16", {vocabulary, rank}, w2},
      {"fc.weight", "BF16", {hidden, layout.targetHiddenSize()}},
      {"hidden_norm.weight", "BF16", {hidden}},
      {"norm.weight", "BF16", {hidden}}};
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const std::string prefix = "layers." + std::to_string(layer) + ".", attention = prefix + "self_attn.";
    for (const auto &[name, shape] : std::vector<std::pair<std::string, std::vector<uint64_t>>>{
             {prefix + "input_layernorm.weight", {hidden}},
             {attention + "q_proj.weight", {layout.attentionSize, hidden}},
             {attention + "k_proj.weight", {kv, hidden}},
             {attention + "v_proj.weight", {kv, hidden}},
             {attention + "q_norm.weight", {layout.attentionHeadDimension}},
             {attention + "k_norm.weight", {layout.attentionHeadDimension}},
             {attention + "o_proj.weight", {hidden, layout.attentionSize}},
             {prefix + "post_attention_layernorm.weight", {hidden}},
             {prefix + "mlp.gate_proj.weight", {layout.intermediateSize, hidden}},
             {prefix + "mlp.up_proj.weight", {layout.intermediateSize, hidden}},
             {prefix + "mlp.down_proj.weight", {hidden, layout.intermediateSize}}})
      tensors.push_back({name, "BF16", shape});
    tensors.push_back({attention + "attention_sink_bias", "BF16", {heads}, sinks});
  }
  const splash::test::TemporaryDirectory directory("splash-draft-markov");
  splash::test::writeSyntheticShard(directory.path() / "model.safetensors", tensors);
  model::WeightImages images(backend, "markov fixture");
  model::DraftCheckpointLoader loader(backend, images, directory.path(), layout);
  check(loader.hasMaskEmbedding(), "a Qwen3 DSpark draft holds its mask embedding");
  const model::DFlashDraftWeights draft = model::loadDFlashDraftWeights(backend, loader, layout);
  const auto row = table.begin() + layout.maskToken * hidden * 2;
  check(draft.maskEmbedding && bytesOf(model::contentsOf(draft.maskEmbedding)) == std::vector<uint8_t>(row, row + hidden * 2),
        "a Qwen3 DSpark's mask embedding is its token table's mask token row");
  bool read = draft.markovEmbedding.outputSize == vocabulary && draft.markovEmbedding.inputSize == rank &&
              draft.markovEmbedding.rows().formatId == GGUF_FMT_BF16 &&
              bytesOf(model::contentsOf(draft.markovEmbedding.rows().rows)) == w1 &&
              draft.markovProjection.formatId == GGUF_FMT_BF16 &&
              bytesOf(model::contentsOf(draft.markovProjection.plane0)) == w2;
  for (const auto &layer : draft.layers)
    read = read && !layer.attentionConvolution && !layer.mlpConvolution &&
           bytesOf(model::contentsOf(layer.sinks)) == sinks;
  check(read, "a Qwen3 DSpark's Markov head and sinks read as stored, without convolutions");

  // The reference's Q8_0 blocks, but for the second's q, 0 here.
  std::vector<float> values(vocabulary * rank);
  for (size_t i = 0; i < values.size(); ++i) {
    uint16_t high;
    std::memcpy(&high, w2.data() + 2 * i, 2);
    const uint32_t bits = uint32_t(high) << 16;
    std::memcpy(&values[i], &bits, 4);
  }
  values[32] = 0.0F;
  std::vector<uint8_t> q8 = gguf_reference::quantizeQ8_0(values);
  layout.markovQ8_0 = true;
  model::WeightImages q8Images(backend, "markov q8 fixture");
  model::DraftCheckpointLoader q8Loader(backend, q8Images, directory.path(), layout);
  const model::DFlashDraftWeights q8Draft = model::loadDFlashDraftWeights(backend, q8Loader, layout);
  check(q8Draft.markovProjection.formatId == GGUF_FMT_Q80 && q8Draft.markovProjection.outputSize == vocabulary &&
            q8Draft.markovProjection.inputSize == rank &&
            bytesOf(model::contentsOf(q8Draft.markovProjection.plane0)) == q8 &&
            bytesOf(model::contentsOf(q8Draft.markovEmbedding.rows().rows)) == w1,
        "a Qwen3 DSpark's markov_w2 loads as ggml's Q8_0 rows of it (markovQ8_0), markov_w1 as stored");
  const auto formats = [](const model::DFlashDraftWeights &weights) {
    std::string all;
    for (const auto &file : weights.files)
      all += file.formats;
    return all;
  };
  check(formats(draft).find("markov_head.markov_w2.weight") != std::string::npos && formats(draft) != formats(q8Draft),
        "a Qwen3 DSpark's Q8_0 Markov image states other formats than its BF16 one");
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 4) {
      std::fprintf(stderr, "usage: draft-preparation METALLIB FIXTURE GOLDENS\n");
      return 2;
    }
    const std::filesystem::path root(argv[2]);
    const Goldens hashes = goldens(argv[3], @"draft_images");
    MetalBackend backend(argv[1]);
    const model::DFlashDraftLayout layout = tinyDraftLayout();
    guarded("draft preparation", [&] {
      model::WeightImages images(backend, "fixture");
      model::DraftCheckpointLoader loader(backend, images, root, layout);
      const model::DFlashDraftWeights draft = model::loadDFlashDraftWeights(backend, loader, layout);
      const model::SafetensorsCheckpoint checkpoint(root), expected(root / "expected");
      const std::vector<model::gguf::Image> plans = model::planDraftImages(checkpoint, layout);
      const auto contents = images.contents();
      check(contents.size() == plans.size(), "the draft loads every planned image");
      std::vector<std::vector<uint8_t>> loaded;
      for (size_t index = 0; index < plans.size(); ++index) {
        const auto &image = contents[index];
        loaded.push_back(bytesOf(image.bytes));
        checkImage(loaded.back(), plans[index], checkpoint, expected);
        const auto buffer = backend.allocateBuffer(plans[index].bytes, splash::metal::BufferStorage::Shared, "image");
        std::memset(buffer.contents(), 0xFF, plans[index].bytes);
        model::writeGgufImage(backend, buffer, plans[index]);
        check(bytesOf(model::contentsOf(buffer)) == loaded.back(), plans[index].name + ": every byte written");
        checkGolden(hashes, std::string(image.component), image.bytes, std::string(image.component) + ": golden");
      }
      images.release();
      splash::test::restoreWeights(images);
      for (size_t index = 0; index < loaded.size(); ++index)
        check(bytesOf(images.contents()[index].bytes) == loaded[index],
              std::string(images.contents()[index].component) + ": restored");
      // The draft loader reads every projection as one af4g64 segment of the
      // layout's sizes.
      const auto projection = [](const ops::Projection &p, uint32_t n, uint32_t k) {
        return p.outputSize == n && p.inputSize == k && p.blocks().segments.size() == 1 &&
               p.blocks().segments.front().formatId == GGUF_FMT_AF4G64;
      };
      bool read = draft.layers.size() == layout.layers && draft.files.size() == layout.layers + 1 &&
                  projection(draft.contextProjection, layout.hiddenSize, layout.targetHiddenSize()) &&
                  projection(draft.selectorProjection, layout.selectorRank, layout.hiddenSize);
      for (const auto &layer : draft.layers)
        read = read && projection(layer.attentionDynamic, layout.dynamicSize, layout.hiddenSize) &&
               projection(layer.qkvProjection, layout.qkvSize, layout.hiddenSize) &&
               projection(layer.outputProjection, layout.hiddenSize, layout.attentionSize) &&
               projection(layer.downProjection, layout.hiddenSize, layout.intermediateSize);
      check(read && !draft.maskEmbedding, "the draft loader reads the draft images");
    });
    guarded("draft mask embedding", [&] { checkMaskEmbedding(backend, root, layout); });
    guarded("Qwen3 DSpark draft", [&] { checkMarkovDraft(backend); });
    guarded("packed draft", [&] { checkPackedDraft(backend, layout); });
    guarded("quantized draft", [&] { checkQuantizedDraft(layout); });
    std::printf("%s (%d failures)\n", failures ? "draft preparation tests FAILED" : "draft preparation tests passed",
                failures);
    return failures ? 1 : 0;
  }
}
