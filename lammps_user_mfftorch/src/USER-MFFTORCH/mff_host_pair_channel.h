#ifndef MFF_HOST_PAIR_CHANNEL_H
#define MFF_HOST_PAIR_CHANNEL_H

// Integer-only allocation admission for the optional transport audit. This
// does not select a precision, alter a packet, or reserve model workspaces.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace mfftorch {

struct HostPairAuditBytes {
  std::uint64_t device = 0, host = 0;
  bool valid = false;
};

struct DevicePairByteBudget {
  std::uint64_t snapshot = 0, peak = 0, increment = 0;
  bool valid = false, index_fits = true;
};

inline bool host_pair_add(std::uint64_t &sum, std::uint64_t value) {
  if (value > std::numeric_limits<std::uint64_t>::max()-sum) return false;
  sum += value;
  return true;
}

inline bool host_pair_product(std::uint64_t a, std::uint64_t b, std::uint64_t &value) {
  if (b && a > std::numeric_limits<std::uint64_t>::max()/b) return false;
  value = a*b;
  return true;
}

inline bool host_pair_term(std::uint64_t &sum, std::uint64_t count, std::uint64_t bytes) {
  std::uint64_t term;
  return host_pair_product(count,bytes,term) && host_pair_add(sum,term);
}

inline bool host_pair_round(std::uint64_t count, std::uint64_t quantum,
                            std::uint64_t &rounded) {
  const auto tail = count%quantum;
  rounded = count;
  return !tail || host_pair_add(rounded,quantum-tail);
}

inline DevicePairByteBudget device_pair_byte_budget(std::uint64_t rows,std::uint64_t width,
    bool packed_forward,bool snapshot_known,std::uint64_t capacity,
    std::uint64_t send_bytes,std::uint64_t recv_bytes) {
  DevicePairByteBudget result;
  constexpr std::uint64_t limit = std::numeric_limits<int>::max();
  std::uint64_t forward,reverse;
  if (!width || width > limit || !host_pair_product(rows,packed_forward ? width/2+width%2 : width,forward)
      || !host_pair_product(rows,width,reverse) || capacity > limit) return result;
  if (snapshot_known) {
    std::uint64_t declared_bytes;
    if (!host_pair_product(capacity,8,declared_bytes) || send_bytes%8 || recv_bytes%8
        || send_bytes > limit*8 || recv_bytes > limit*8
        || send_bytes < declared_bytes || recv_bytes < declared_bytes
        || !host_pair_add(result.snapshot,send_bytes) || !host_pair_add(result.snapshot,recv_bytes))
      return result;
    result.peak = result.snapshot;
    for (const auto required : {forward,reverse}) {
      if (required > limit || (required > capacity && required*3/2 > limit)) {
        result.valid = true;
        result.index_fits = false;
        return result;
      }
      if (required <= capacity) continue;
      capacity = required*3/2;  // Matched grow_buf_pair's exact 1.5 truncation.
      const std::uint64_t fresh = capacity*8;
      // DualView::resize allocates/remaps/fences before replacing its old
      // device view. send.resize precedes recv.resize in grow_buf_pair.
      result.peak = std::max(result.peak,std::max(send_bytes+recv_bytes+fresh,2*fresh+recv_bytes));
      send_bytes = recv_bytes = fresh;
    }
    result.peak = std::max(result.peak,send_bytes+recv_bytes);
    result.increment = result.peak-result.snapshot;
  } else {
    if (forward > limit || reverse > limit || forward*3/2 > limit || reverse*3/2 > limit) {
      result.valid = true;
      result.index_fits = false;
      return result;
    }
    const std::uint64_t cf = forward*3/2, cr = reverse*3/2;
    // Unknown hot caches are already charged in the driver's snapshot. The
    // possible *additional* peak is bounded without guessing their capacity.
    // Include a potential reverse grow even when a fresh odd-width F cache
    // would be large enough: an older smaller cache can avoid F's grow first.
    result.increment = rows ? std::max(16*cf,16*cr+8*cf)+16 : 0;
    result.peak = result.increment;
  }
  result.valid = true;
  return result;
}

inline HostPairAuditBytes host_pair_audit_bytes(std::uint64_t nodes, std::uint64_t width,
    std::uint64_t packet_max, std::uint64_t send_rows, std::uint64_t receive_rows,
    std::uint64_t packets) {
  HostPairAuditBytes result;
  if (!width) return result;
  std::uint64_t field_words, packet_words, rounded_packet, rounded_rows, rounded_nodes;
  if (!host_pair_product(nodes,width,field_words)
      || width == std::numeric_limits<std::uint64_t>::max()
      || !host_pair_product(packet_max,width+1,packet_words)
      || !host_pair_round(packet_words,65536,rounded_packet)
      || !host_pair_round(packet_max,4096,rounded_rows)
      || !host_pair_round(nodes,4096,rounded_nodes)) return result;
  // Six FP32 full fields cover nested staging/wire audits and a possible
  // contiguous input copy. The FP64 reverse bank has at most N*W entries;
  // 512 KiB covers its rounding above the corresponding two FP32 fields.
  // Row IDs, two reverse index arrays, per-swap plans, actual packet scratch
  // and both private Kokkos packet views are accounted separately.
  if (!host_pair_term(result.device,field_words,24)
      // Boundary IDs stay live across the recursive baseline while its
      // current gather can upload another independent int64 row list.
      || !host_pair_term(result.device,nodes,16)
      || !host_pair_add(result.device,512u<<10)
      || !host_pair_term(result.device,rounded_nodes,8)
      || !host_pair_term(result.device,send_rows,12)
      // Every packet's (2*groups+1+rows) int32 metadata is independently
      // rounded to 4096 entries. Include both its scalar and 4095-entry tail.
      || !host_pair_term(result.device,packets,16384)
      || !host_pair_term(result.device,receive_rows,8)
      || !host_pair_term(result.device,rounded_packet,8)
      || !host_pair_term(result.device,rounded_rows,4)
      || !host_pair_term(result.device,packet_words,24)
      || !host_pair_add(result.device,16)) return result;
  // Legacy ordered host sums (8NW), gather/cast (12NW), two pinned stages
  // (8NW), compact reverse partials (8NW) can overlap during a nested audit.
  // Forty bytes/word includes these 36 plus the CPU full-field result copy.
  // The remaining terms cover row lists/plans and host/private packet views.
  if (!host_pair_term(result.host,field_words,40)
      || !host_pair_term(result.host,nodes,64)
      || !host_pair_term(result.host,send_rows,16)
      || !host_pair_term(result.host,receive_rows,16)
      || !host_pair_term(result.host,packets,16)
      || !host_pair_term(result.host,packet_words,40)
      || !host_pair_add(result.host,2u<<20)) return result;
  result.valid = true;
  return result;
}

}  // namespace mfftorch
#endif
