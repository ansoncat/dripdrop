#pragma once

// What a store of streamed routed experts reports (ExpertStore::stats, /status), without Metal.

#include "model/LatencyHistogram.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::model {

struct ExpertStoreStats final {
  // At the cap, at the floor and now; the live figures are zero while the store is released.
  uint64_t capBytes = 0;
  uint64_t floorBytes = 0;
  uint64_t liveBytes = 0;
  bool lent = false; // PoolState::lent
  uint64_t loanBytes = 0; // of floorBytes, what returnLoan() gives back
  uint64_t chargedBytes = 0; // the cap without what is lent or on loan
  uint64_t capChunks = 0;
  uint64_t chunks = 0;
  uint64_t arenaBytes = 0; // the live chunks'
  uint64_t stagingBytes = 0;
  uint64_t slots = 0;    // the live chunks'
  uint64_t experts = 0;  // every block's routed experts
  uint64_t resident = 0; // slots holding an expert
  // Per streamed size, one expert's planes.
  std::vector<uint64_t> slotBytes;
  // Chunks given back while memory was short, and taken back.
  uint64_t shrinks = 0;
  uint64_t regrows = 0;
  // What growTowardCap() would take next.
  uint64_t growUnitBytes = 0;
  // The bytes of every chunk above the floor, in the order
  // releaseAboveFloor() gives them back (the first is releaseUnitBytes).
  std::vector<uint64_t> releaseUnits;
  // Per use (uses[0] a prompt's loads, uses[1] a decode step's, whose steps
  // route their lanes' verify rows, ops::MoeBuffers::lanes): the
  // blocks loaded and of them those whose routed experts were all resident
  // (no read), the distinct experts they routed, those not resident and
  // of them those read ahead, the experts read ahead whole (routed or not),
  // the bytes read from the sources (ahead or not, routed or not), and the
  // round trips of the loads' host steps, one per round (metal::
  // HostStepTiming: the GPU's work before a step to the runner taking it up,
  // its work, its end to the GPU's work after it).
  struct Use final {
    uint64_t loads = 0;
    uint64_t residentLoads = 0;
    uint64_t routed = 0;
    uint64_t read = 0;
    uint64_t prefetched = 0;
    uint64_t readAhead = 0;
    uint64_t readBytes = 0;
    LatencyStats pickup, work, resume;
  };
  Use uses[2];
  // Why a load failed, which fails every later load too.
  std::string failure;
};

} // namespace splash::model
