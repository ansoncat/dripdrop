#include "ops/DSparkMarkov.hpp"

#include "ops/Embedding.hpp"
#include "ops/Linear.hpp"

#include <stdexcept>

namespace splash::ops {

void DSparkMarkov::addChain(metal::CommandGraph &graph, const DSparkChainBuffers &buffers, const DSparkMarkovHead &head,
                            DSparkStepParams params, const std::function<void(const DSparkStepParams &)> &step) {
  if (!params.lanes || !params.block || params.block > params.lane_rows ||
      params.block > SPLASH_DRAFT_PROPOSAL_TOKENS)
    throw std::invalid_argument("invalid DSpark chain");
  for (uint32_t position = 0; position < params.block; ++position) {
    params.position = position;
    Embedding::add(graph, buffers.previous, head.embedding, buffers.markov, params.lanes);
    addGgufFloat(graph, buffers.markov, head.projection, buffers.bias, params.lanes, params.vocabulary, 0,
                 FloatOutput::Float32, FloatPlan{});
    step(params);
  }
}

void DSparkMarkov::addStep(metal::CommandGraph &graph, const DSparkStepBuffers &buffers,
                           const DSparkStepParams &params) {
  // A threadgroup per lane.
  graph.add("dspark_markov_step",
            {buffers.logits, buffers.bias, buffers.streams, buffers.mixes, buffers.markov, buffers.confidenceHead,
             buffers.proposedTokens, buffers.confidence, buffers.previous},
            params, {params.lanes, 1, 1}, {DSPARK_STEP_THREADS, 1, 1});
}

void DSparkMarkov::addArgmaxStep(metal::CommandGraph &graph, const DSparkStepBuffers &buffers,
                                 const DSparkStepParams &params) {
  graph.add("dspark_markov_argmax_step",
            {buffers.logits, buffers.bias, buffers.proposedTokens, buffers.confidence, buffers.previous}, params,
            {params.lanes, 1, 1}, {DSPARK_STEP_THREADS, 1, 1});
}

void DSparkMarkov::addTrees(metal::CommandGraph &graph, const DSparkTreeBuffers &buffers,
                            const DSparkTreeParams &params) {
  graph.add("dspark_tree",
            {buffers.proposedTokens, buffers.confidence, buffers.chainTokens, buffers.chainRates, buffers.treeTokens,
             buffers.trees,
             buffers.treeScores, buffers.treeSizes, buffers.treeDraws, buffers.treeCaps},
            params, {(params.lanes + 31) / 32, 1, 1}, {32, 1, 1});
}

} // namespace splash::ops
