#pragma once

// A DSpark drafter's proposals (kernels/decode/dspark.metal,
// metal/abi/DSpark.h): its Markov head's chain over each lane's block, and
// each lane's tree of it.

#include "metal/CommandGraph.hpp"
#include "metal/abi/DSpark.h"
#include "ops/Weights.hpp"

#include <functional>

namespace splash::ops {

// A step's inputs: the block rows' logits (fp32 [rows][vocabulary]), the
// bias the Markov head projects from each lane's token before the step's
// (fp32 [lanes][vocabulary]), the rows' streams and mixes (fp32
// [rows][MHC_STREAMS][hidden], [rows][MHC_MIXES]), that token's Markov
// embedding (bf16 [lanes][rank]) and the confidence head (fp32 [hidden +
// rank]). Its outputs: the proposals and their confidences (uint32 and fp32
// [lanes][SPLASH_DRAFT_PROPOSAL_TOKENS]), and each lane's token before the
// step's (uint32 [lanes]), which becomes the step's.
struct DSparkStepBuffers final {
  metal::MetalBuffer logits;
  metal::MetalBuffer bias;
  metal::MetalBuffer streams;
  metal::MetalBuffer mixes;
  metal::MetalBuffer markov;
  metal::MetalBuffer confidenceHead;
  metal::MetalBuffer proposedTokens;
  metal::MetalBuffer confidence;
  metal::MetalBuffer previous;
};

// A cycle's trees (DSparkTreeParams): the lanes' proposals and confidences
// (DSparkStepBuffers'), each lane's host chain's tokens and rates
// (ops::DraftSelectorBuffers' chainTokens and chainRates), and the selector's
// tree buffers they
// fill (ops::DraftSelectorBuffers' tree tokens, trees, scores, sizes, draws
// and caps).
struct DSparkTreeBuffers final {
  metal::MetalBuffer proposedTokens;
  metal::MetalBuffer confidence;
  metal::MetalBuffer chainTokens;
  metal::MetalBuffer chainRates;
  metal::MetalBuffer treeTokens;
  metal::MetalBuffer trees;
  metal::MetalBuffer treeScores;
  metal::MetalBuffer treeSizes;
  metal::MetalBuffer treeDraws;
  metal::MetalBuffer treeCaps;
};

// A Markov head: the embedding rows of each token (bf16 [vocabulary][rank])
// and their float projection [vocabulary, rank] into the bias of the next
// token's logits (fp32).
struct DSparkMarkovHead final {
  const EmbeddingWeights &embedding;
  const QuantizedSegment &projection;
};

// A chain's state: each lane's token before a step (uint32 [lanes]), which
// the step writes its own token to, and that token's Markov embedding (bf16
// [lanes][rank]) and bias (fp32 [lanes][vocabulary]).
struct DSparkChainBuffers final {
  metal::MetalBuffer previous;
  metal::MetalBuffer markov;
  metal::MetalBuffer bias;
};

struct DSparkMarkov final {
  // The chains of params.lanes lanes from each lane's token in
  // buffers.previous (its anchor), a step a position of params.block (at
  // most params.lane_rows and SPLASH_DRAFT_PROPOSAL_TOKENS): the Markov
  // embedding and bias of the token before it, then `step` of params at that
  // position (DeepSeek-V4.1's: addStep).
  static void addChain(metal::CommandGraph &graph, const DSparkChainBuffers &buffers, const DSparkMarkovHead &head,
                       DSparkStepParams params, const std::function<void(const DSparkStepParams &)> &step);
  // Step params.position of the chains of params.lanes lanes.
  static void addStep(metal::CommandGraph &graph, const DSparkStepBuffers &buffers, const DSparkStepParams &params);
  // Step params.position of a draft without a confidence head
  // (dspark_markov_argmax_step): of DSparkStepBuffers' logits, bias,
  // proposedTokens, confidence and previous alone, its confidence its token's
  // softmax probability.
  static void addArgmaxStep(metal::CommandGraph &graph, const DSparkStepBuffers &buffers,
                            const DSparkStepParams &params);
  static void addTrees(metal::CommandGraph &graph, const DSparkTreeBuffers &buffers, const DSparkTreeParams &params);
};

} // namespace splash::ops
