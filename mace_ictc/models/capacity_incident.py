# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional temporary CPU incidence index for exact capacity-page construction.

The caller supplies a per-process byte allowance and owns this index only while
constructing one graph's pages. No feature, force, coupling, or CUDA arithmetic
runs here. A missing index leaves the established streamed builder available.
"""

from functools import lru_cache
import os

import numpy as np
import torch


_INT64_MAX = (1 << 63)-1


def incident_index_bytes(nodes, edges):
    """Peak CSR build bytes: int64 offsets/cursors plus two edge incidences.

    Both incidences of one half edge are retained, including a self edge.
    Cursors retire before page extraction. Page outputs replace the same outputs
    of the streamed builder and are outside this additional-index allowance.
    Parallel count/fill atomics reuse these arrays without N-by-worker copies.
    """
    if any(type(value) is not int or value < 0 for value in (nodes, edges)):
        raise ValueError("Incidence dimensions must be nonnegative integers")
    if nodes >= _INT64_MAX or edges > _INT64_MAX//2:
        raise OverflowError("Incidence cardinality exceeds signed int64 indexing")
    edge_bytes = 4 if edges <= 1 << 31 else 8
    return 8*(nodes+1)+8*nodes+2*edges*edge_bytes


_SOURCE = r'''
#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

using torch::Tensor;

// State: limit, live, peak, held outputs, attempts, successful allocations,
// refusals, largest successful request. Python retains this tiny CPU tensor
// until every output in a batch has been converted and all workers joined.
struct PayloadBudget {
  Tensor state;
  int64_t* values;
  explicit PayloadBudget(Tensor input) : state(input) {
    TORCH_CHECK(state.device().is_cpu() && state.scalar_type() == torch::kInt64 &&
                state.is_contiguous() && state.dim() == 1 && state.numel() == 8,
                "Invalid incidence payload budget state");
    values=state.data_ptr<int64_t>();
    TORCH_CHECK(values[0] >= 0 && values[1] == 0 && values[3] == 0,
                "Incidence payload budget must start without live charges");
  }
  static void maximum(int64_t* target,int64_t value) {
    auto previous=__atomic_load_n(target,__ATOMIC_RELAXED);
    while (previous < value && !__atomic_compare_exchange_n(target,&previous,value,false,
            __ATOMIC_RELAXED,__ATOMIC_RELAXED)) {}
  }
  void acquire(size_t requested) {
    __atomic_fetch_add(values+4,int64_t(1),__ATOMIC_RELAXED);
    auto live=__atomic_load_n(values+1,__ATOMIC_RELAXED);
    while (true) {
      if (requested > static_cast<size_t>(values[0]-live)) {
        __atomic_fetch_add(values+6,int64_t(1),__ATOMIC_RELAXED);
        throw std::runtime_error("Incidence payload budget exhausted before allocation");
      }
      const auto next=live+static_cast<int64_t>(requested);
      if (__atomic_compare_exchange_n(values+1,&live,next,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED)) {
        maximum(values+2,next);
        return;
      }
    }
  }
  void release(size_t bytes) noexcept {
    __atomic_fetch_sub(values+1,static_cast<int64_t>(bytes),__ATOMIC_RELAXED);
  }
  void success(size_t bytes) noexcept {
    __atomic_fetch_add(values+5,int64_t(1),__ATOMIC_RELAXED);
    maximum(values+7,static_cast<int64_t>(bytes));
  }
};

template <typename T> struct PayloadAllocator {
  using value_type=T;
  using propagate_on_container_move_assignment=std::true_type;
  std::shared_ptr<PayloadBudget> budget;
  PayloadAllocator() noexcept = default;
  explicit PayloadAllocator(std::shared_ptr<PayloadBudget> value) noexcept : budget(std::move(value)) {}
  template <typename U> PayloadAllocator(const PayloadAllocator<U>& value) noexcept : budget(value.budget) {}
  T* allocate(size_t count) {
    TORCH_CHECK(budget != nullptr,"Missing incidence allocation budget");
    if (count > static_cast<size_t>(std::numeric_limits<int64_t>::max())/sizeof(T))
      throw std::runtime_error("Incidence payload budget exhausted before allocation");
    const auto bytes=count*sizeof(T);
    budget->acquire(bytes);
    try {
      auto* output=std::allocator<T>{}.allocate(count);
      budget->success(bytes);
      return output;
    } catch (...) { budget->release(bytes); throw; }
  }
  void deallocate(T* value,size_t count) noexcept {
    std::allocator<T>{}.deallocate(value,count);
    budget->release(count*sizeof(T));
  }
  template <typename U> bool operator==(const PayloadAllocator<U>& other) const noexcept {
    return budget == other.budget;
  }
  template <typename U> bool operator!=(const PayloadAllocator<U>& other) const noexcept {
    return !(*this == other);
  }
};

template <typename T> using PayloadVector=std::vector<T,PayloadAllocator<T>>;

// A page needs membership during BFS and the final local row afterwards.
// Reuse one quota-accounted flat key table, rather than allocating one node
// for every insertion into both a visited set and a local-index map.
class PageNodes {
  PayloadVector<int64_t> keys,indices;
  size_t used=0;
  static constexpr int64_t empty=-1;
  static uint64_t mixed(int64_t key) noexcept {
    auto value=static_cast<uint64_t>(key)+UINT64_C(0x9e3779b97f4a7c15);
    value=(value^(value>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    value=(value^(value>>27))*UINT64_C(0x94d049bb133111eb);
    return value^(value>>31);
  }
  static size_t capacity_for(size_t expected) {
    const auto maximum=static_cast<size_t>(std::numeric_limits<int64_t>::max())/sizeof(int64_t);
    size_t capacity=8;
    while (expected > capacity/2) {
      if (capacity > maximum/2)
        throw std::runtime_error("Incidence payload budget exhausted before allocation");
      capacity*=2;
    }
    return capacity;
  }
  static size_t slot(const PayloadVector<int64_t>& table,int64_t node) {
    TORCH_CHECK(!table.empty(),"Missing incidence page node table");
    const auto mask=table.size()-1;
    auto position=static_cast<size_t>(mixed(node))&mask;
    for (size_t probes=0; probes<table.size(); ++probes) {
      if (table[position] == empty || table[position] == node) return position;
      position=(position+1)&mask;
    }
    throw std::runtime_error("Invalid incidence page node-table occupancy");
  }
  void grow() {
    TORCH_CHECK(indices.empty(),"Incidence membership changed after local rows were assigned");
    const auto maximum=static_cast<size_t>(std::numeric_limits<int64_t>::max())/sizeof(int64_t);
    if (keys.size() > maximum/2)
      throw std::runtime_error("Incidence payload budget exhausted before allocation");
    PayloadVector<int64_t> following(keys.get_allocator());
    following.assign(keys.empty() ? 8 : 2*keys.size(),empty);
    for (const auto node : keys) if (node != empty) following[slot(following,node)]=node;
    // The old and new arrays coexist, with both live quota charges, until swap
    // and destruction. Table iteration is never used to emit output rows.
    keys.swap(following);
  }
 public:
  PageNodes(size_t expected,std::shared_ptr<PayloadBudget> budget)
      : keys(PayloadAllocator<int64_t>(budget)),indices(PayloadAllocator<int64_t>(budget)) {
    if (expected) keys.assign(capacity_for(expected),empty);
  }
  // -1 means a new node would exceed the exact halo limit; no growth is then
  // attempted. Duplicate visits do not allocate or alter local row ordering.
  int insert(int64_t node,int64_t limit) {
    TORCH_CHECK(node >= 0,"Negative incidence page node");
    if (keys.empty()) {
      if (!limit) return -1;
      grow();
    }
    auto position=slot(keys,node);
    if (keys[position] == node) return 0;
    if (used >= static_cast<uint64_t>(limit)) return -1;
    if (used == keys.size()/2) {
      grow();
      position=slot(keys,node);
    }
    keys[position]=node;
    ++used;
    return 1;
  }
  void prepare_local() { indices.assign(keys.size(),empty); }
  void set_local(int64_t node,int64_t index) {
    const auto position=slot(keys,node);
    TORCH_CHECK(keys[position] == node && indices.size() == keys.size() && index >= 0,
                "Missing incidence page node during local indexing");
    indices[position]=index;
  }
  int64_t local(int64_t node) const {
    const auto position=slot(keys,node);
    TORCH_CHECK(keys[position] == node && !indices.empty() && indices[position] >= 0,
                "Page omitted an incident edge endpoint");
    return indices[position];
  }
};

struct OutputCharge {
  std::shared_ptr<PayloadBudget> budget;
  size_t bytes;
  bool committed=false;
  OutputCharge(std::shared_ptr<PayloadBudget> value,size_t amount) : budget(std::move(value)),bytes(amount) {
    budget->acquire(bytes);
  }
  void commit() noexcept {
    __atomic_fetch_add(budget->values+3,static_cast<int64_t>(bytes),__ATOMIC_RELAXED);
    budget->success(bytes);
    committed=true;
  }
  ~OutputCharge() { if (!committed) budget->release(bytes); }
};

void release_payload_outputs(Tensor state) {
  TORCH_CHECK(state.device().is_cpu() && state.scalar_type() == torch::kInt64 &&
              state.is_contiguous() && state.numel() == 8,"Invalid incidence payload budget state");
  auto* values=state.data_ptr<int64_t>();
  const auto held=__atomic_exchange_n(values+3,int64_t(0),__ATOMIC_RELAXED);
  const auto live=__atomic_fetch_sub(values+1,held,__ATOMIC_RELAXED);
  TORCH_CHECK(live == held,"Incidence batch returned with live temporary payload charges");
}

static void validate_workers(int64_t workers) {
  TORCH_CHECK(workers >= 1, "Incidence workers must be positive");
#ifdef __linux__
  cpu_set_t available;
  if (sched_getaffinity(0,sizeof(available),&available) == 0)
    TORCH_CHECK(workers <= CPU_COUNT(&available), "Incidence workers exceed process CPU affinity");
#endif
}

template <typename Function>
static void parallel_ranges(int64_t items, int64_t workers, Function function) {
  validate_workers(workers);
  if (!items) return;
  const auto count=std::min(items,workers);
  std::atomic<bool> cancelled{false};
  if (count == 1) {
    function(0,items,cancelled);
    return;
  }
  std::vector<std::exception_ptr> failures(count);
  std::vector<std::thread> threads;
  threads.reserve(count-1);
  auto execute = [&](int64_t worker) {
    try {
      // Divide without items*worker, which can overflow on wide edge domains.
      const auto quotient=items/count, remainder=items%count;
      const auto begin=quotient*worker+std::min(worker,remainder);
      const auto end=begin+quotient+(worker < remainder);
      if (!cancelled.load(std::memory_order_relaxed)) function(begin,end,cancelled);
    } catch (...) {
      failures[worker]=std::current_exception();
      cancelled.store(true,std::memory_order_relaxed);
    }
  };
  std::exception_ptr launch_failure;
  try {
    for (int64_t worker=1; worker<count; ++worker) threads.emplace_back(execute,worker);
  } catch (...) {
    launch_failure=std::current_exception();
    cancelled.store(true,std::memory_order_relaxed);
  }
  if (!launch_failure) execute(0);
  for (auto& thread : threads) if (thread.joinable()) thread.join();
  if (launch_failure) {
    try { std::rethrow_exception(launch_failure); }
    catch (const std::system_error& error) {
      TORCH_CHECK(false,"Incidence worker resource unavailable: ",error.what());
    }
  }
  for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
}

static void endpoints(const Tensor& source, const Tensor& receiver, int64_t nodes) {
  TORCH_CHECK(nodes >= 0 && nodes < std::numeric_limits<int64_t>::max(),
              "Invalid incidence node cardinality");
  TORCH_CHECK(source.device().is_cpu() && receiver.device().is_cpu() &&
              source.scalar_type() == torch::kInt64 && receiver.scalar_type() == torch::kInt64 &&
              source.dim() == 1 && receiver.sizes() == source.sizes() &&
              source.is_contiguous() && receiver.is_contiguous(),
              "Incidence endpoints require contiguous CPU int64 vectors");
  TORCH_CHECK(source.numel() <= std::numeric_limits<int64_t>::max()/2,
              "Incidence edge cardinality exceeds signed int64");
}

template <typename Edge>
static void fill_edges(const int64_t* source, const int64_t* receiver, int64_t edges,
                       int64_t* cursor, Edge* incidences) {
  for (int64_t edge=0; edge<edges; ++edge) {
    incidences[cursor[source[edge]]++] = static_cast<Edge>(edge);
    incidences[cursor[receiver[edge]]++] = static_cast<Edge>(edge);
  }
}

template <typename Edge>
static void fill_edges_parallel(const int64_t* source, const int64_t* receiver, int64_t edges,
                                int64_t* cursor, Edge* incidences, int64_t workers) {
  parallel_ranges(edges,workers,[&](int64_t begin,int64_t end,std::atomic<bool>& cancelled) {
    for (int64_t begin_run=begin; begin_run<end;) {
      const auto node=source[begin_run];
      auto end_run=begin_run+1;
      while (end_run<end && source[end_run] == node) {
        if (!(end_run&4095) && cancelled.load(std::memory_order_relaxed)) return;
        ++end_run;
      }
      // Each reservation occupies a disjoint interval in this row, even if a
      // run is cut by a worker boundary or receivers include the same node.
      const auto base=__atomic_fetch_add(cursor+node,end_run-begin_run,__ATOMIC_RELAXED);
      for (int64_t edge=begin_run; edge<end_run; ++edge) {
        if (!(edge&4095) && cancelled.load(std::memory_order_relaxed)) return;
        const auto target=__atomic_fetch_add(cursor+receiver[edge],int64_t(1),__ATOMIC_RELAXED);
        incidences[base+(edge-begin_run)]=static_cast<Edge>(edge);
        incidences[target]=static_cast<Edge>(edge);
      }
      begin_run=end_run;
    }
  });
}

std::vector<Tensor> build_index(Tensor source, Tensor receiver, int64_t nodes, int64_t workers) {
  endpoints(source, receiver, nodes);
  validate_workers(workers);
  const auto edges = source.numel();
  auto options = torch::TensorOptions().device(torch::kCPU);
  auto offsets = torch::zeros({nodes+1}, options.dtype(torch::kInt64));
  auto* pointer = offsets.data_ptr<int64_t>();
  const auto* left = source.data_ptr<int64_t>();
  const auto* right = receiver.data_ptr<int64_t>();
  if (workers == 1) {
    for (int64_t edge=0; edge<edges; ++edge) {
      TORCH_CHECK(left[edge] >= 0 && left[edge] < nodes && right[edge] >= 0 && right[edge] < nodes,
                  "Incidence endpoint lies outside the node domain at edge ", edge);
      ++pointer[left[edge]+1];
      ++pointer[right[edge]+1];
    }
  } else {
    parallel_ranges(edges,workers,[&](int64_t begin,int64_t end,std::atomic<bool>& cancelled) {
      for (int64_t begin_run=begin; begin_run<end;) {
        const auto node=left[begin_run];
        TORCH_CHECK(node >= 0 && node < nodes,
                    "Incidence endpoint lies outside the node domain at edge ",begin_run);
        auto end_run=begin_run;
        while (end_run<end && left[end_run] == node) {
          if (!(end_run&4095) && cancelled.load(std::memory_order_relaxed)) return;
          TORCH_CHECK(right[end_run] >= 0 && right[end_run] < nodes,
                      "Incidence endpoint lies outside the node domain at edge ",end_run);
          __atomic_fetch_add(pointer+right[end_run]+1,int64_t(1),__ATOMIC_RELAXED);
          ++end_run;
        }
        __atomic_fetch_add(pointer+node+1,end_run-begin_run,__ATOMIC_RELAXED);
        begin_run=end_run;
      }
    });
  }
  // Count workers have all joined before prefix, cursor initialization or fill.
  for (int64_t node=0; node<nodes; ++node) pointer[node+1] += pointer[node];
  auto cursor = offsets.narrow(0,0,nodes).clone();
  const bool narrow = edges <= int64_t(std::numeric_limits<int32_t>::max())+1;
  auto incidences = torch::empty({2*edges}, options.dtype(narrow ? torch::kInt32 : torch::kInt64));
  if (workers == 1) {
    if (narrow) fill_edges(left,right,edges,cursor.data_ptr<int64_t>(),incidences.data_ptr<int32_t>());
    else fill_edges(left,right,edges,cursor.data_ptr<int64_t>(),incidences.data_ptr<int64_t>());
  } else {
    if (narrow) fill_edges_parallel(left,right,edges,cursor.data_ptr<int64_t>(),incidences.data_ptr<int32_t>(),workers);
    else fill_edges_parallel(left,right,edges,cursor.data_ptr<int64_t>(),incidences.data_ptr<int64_t>(),workers);
  }
  return {offsets,incidences};
}

struct CoreMarks {
  int64_t* pointer;
  const std::vector<Tensor>& cores;
  size_t begin,end;
  int64_t touched=0;
  ~CoreMarks() noexcept {
    auto remaining=touched;
    for (auto i=begin; i<end && remaining; ++i) {
      const auto* data=cores[i].data_ptr<int64_t>();
      const auto count=std::min(remaining,cores[i].numel());
      for (int64_t j=0; j<count; ++j) pointer[data[j]]=-(pointer[data[j]]+1);
      remaining-=count;
    }
  }
};

static bool offset_storage_overlap(const Tensor& core,const Tensor& offsets) {
  if (!core.numel() || !offsets.numel()) return false;
  const auto core_start=reinterpret_cast<uintptr_t>(core.data_ptr<int64_t>());
  const auto offset_start=reinterpret_cast<uintptr_t>(offsets.data_ptr<int64_t>());
  const auto maximum=std::numeric_limits<uintptr_t>::max();
  TORCH_CHECK(static_cast<uint64_t>(core.numel()) <= maximum/sizeof(int64_t) &&
              static_cast<uint64_t>(offsets.numel()) <= maximum/sizeof(int64_t),
              "Incidence validation byte span overflows address range");
  const auto core_bytes=static_cast<uintptr_t>(core.numel())*sizeof(int64_t);
  const auto offset_bytes=static_cast<uintptr_t>(offsets.numel())*sizeof(int64_t);
  TORCH_CHECK(core_start <= maximum-core_bytes && offset_start <= maximum-offset_bytes,
              "Incidence validation byte span overflows address range");
  return core_start < offset_start+offset_bytes && offset_start < core_start+core_bytes;
}

void validate_cores(std::vector<Tensor> cores, int64_t nodes, Tensor payload_state,Tensor offsets) {
  PayloadBudget budget(payload_state);
  TORCH_CHECK(nodes >= 0 && nodes < std::numeric_limits<int64_t>::max() &&
              offsets.device().is_cpu() && offsets.scalar_type() == torch::kInt64 &&
              offsets.is_contiguous() && offsets.dim() == 1 && offsets.numel() == nodes+1,
              "Invalid incidence pointer shape for core validation");
  // Check every core before any pack is marked. Tensor and NumPy views can
  // share the offset allocation even when their Python/storage owners differ.
  for (const auto& core : cores) {
    TORCH_CHECK(core.device().is_cpu() && core.scalar_type() == torch::kInt64 &&
                core.dim() == 1 && core.is_contiguous(),
                "Incidence cores require contiguous CPU int64 vectors");
    TORCH_CHECK(!offset_storage_overlap(core,offsets),
                "Incidence core storage overlaps private CSR offsets");
  }
  auto* pointer=offsets.data_ptr<int64_t>();
  // No workspace or quota reservation can hide invalid overlapping cores.
  // Private nonnegative CSR offsets supply reversible signs while no extractor
  // runs. The touched prefix is restored on success and every exception.
  for (size_t begin=0; begin<cores.size(); begin+=64) {
    const auto end = std::min(cores.size(),begin+64);
    int64_t count = 0;
    for (auto i=begin; i<end; ++i) {
      const auto& core = cores[i];
      TORCH_CHECK(core.device().is_cpu() && core.scalar_type() == torch::kInt64 &&
                  core.dim() == 1 && core.is_contiguous(),
                  "Incidence cores require contiguous CPU int64 vectors");
      TORCH_CHECK(core.numel() <= nodes-count, "Incidence core pack overlaps or exceeds the node domain");
      const auto* data=core.data_ptr<int64_t>();
      for (int64_t j=0; j<core.numel(); ++j)
        TORCH_CHECK(data[j] >= 0 && data[j] < nodes,"Incidence core node lies outside the node domain");
      count += core.numel();
    }
    CoreMarks marks{pointer,cores,begin,end};
    for (auto i=begin; i<end; ++i) {
      const auto* data = cores[i].data_ptr<int64_t>();
      for (int64_t j=0; j<cores[i].numel(); ++j) {
        TORCH_CHECK(pointer[data[j]] >= 0,
                    "Incidence cores must be disjoint within each 64-page pack");
        pointer[data[j]]=-pointer[data[j]]-1;
        ++marks.touched;
      }
    }
  }
}

template <typename Edge>
static std::vector<Tensor> page(const Tensor& source, const Tensor& receiver, const Tensor& lattice,
                               const Tensor& offsets, const Tensor& incidences, const Tensor& core,
                               int64_t nodes, int64_t depth, int64_t limit, bool prefixes,
                               std::shared_ptr<PayloadBudget> budget) {
  const auto* left = source.data_ptr<int64_t>();
  const auto* right = receiver.data_ptr<int64_t>();
  const auto* pointer = offsets.data_ptr<int64_t>();
  const auto* ids = incidences.data_ptr<Edge>();
  const auto edges = source.numel();
  const auto* input_core = core.data_ptr<int64_t>();
  using NodeVector=PayloadVector<int64_t>;
  PayloadVector<NodeVector> shells{PayloadAllocator<NodeVector>(budget)};
  shells.reserve(depth+1);
  shells.emplace_back(PayloadAllocator<int64_t>(budget));
  if (core.numel()) shells[0].assign(input_core,input_core+core.numel());
  std::sort(shells[0].begin(),shells[0].end());
  TORCH_CHECK(std::adjacent_find(shells[0].begin(),shells[0].end()) == shells[0].end(),
              "Incidence core contains duplicate nodes");
  if (core.numel() > limit) return {};
  PageNodes seen(shells[0].size(),budget);
  for (auto node : shells[0]) {
    TORCH_CHECK(node >= 0 && node < nodes, "Incidence core node lies outside the node domain");
    TORCH_CHECK(seen.insert(node,limit) == 1,"Incidence core contains duplicate nodes");
  }
  for (int64_t hop=0; hop<depth; ++hop) {
    NodeVector following{PayloadAllocator<int64_t>(budget)};
    for (auto node : shells.back()) {
      const auto start=pointer[node], stop=pointer[node+1];
      TORCH_CHECK(start >= 0 && stop >= start && stop <= incidences.numel(),
                  "Invalid incidence offsets for a page node");
      for (auto p=start; p<stop; ++p) {
        const auto edge=static_cast<int64_t>(ids[p]);
        TORCH_CHECK(edge >= 0 && edge < edges, "Incidence edge ID lies outside the edge domain");
        TORCH_CHECK(left[edge] == node || right[edge] == node,
                    "Incidence row does not contain its endpoint");
        const auto neighbor = left[edge] == node ? right[edge] : left[edge];
        TORCH_CHECK(neighbor >= 0 && neighbor < nodes, "Incidence neighbor lies outside the node domain");
        const auto inserted=seen.insert(neighbor,limit);
        if (inserted < 0) return {};
        if (inserted) {
          following.push_back(neighbor);
        }
      }
    }
    std::sort(following.begin(),following.end());
    shells.push_back(std::move(following));
  }
  NodeVector ordered(shells[0].begin(),shells[0].end(),PayloadAllocator<int64_t>(budget));
  for (int64_t hop=1; hop<=depth; ++hop)
    ordered.insert(ordered.end(),shells[hop].begin(),shells[hop].end());
  if (!prefixes) std::sort(ordered.begin()+core.numel(),ordered.end());
  int64_t incident_count=0;
  for (int64_t hop=0; hop<depth; ++hop) for (auto node : shells[hop]) {
    const auto count=pointer[node+1]-pointer[node];
    TORCH_CHECK(count >= 0 && incident_count <= std::numeric_limits<int64_t>::max()-count,
                "Page incidence cardinality exceeds signed int64");
    incident_count += count;
  }
  PayloadVector<Edge> bonds{PayloadAllocator<Edge>(budget)};
  bonds.reserve(incident_count);
  for (int64_t hop=0; hop<depth; ++hop) for (auto node : shells[hop])
    for (auto p=pointer[node]; p<pointer[node+1]; ++p) bonds.push_back(ids[p]);
  std::sort(bonds.begin(),bonds.end());
  bonds.erase(std::unique(bonds.begin(),bonds.end()),bonds.end());
  seen.prepare_local();
  for (size_t i=0; i<ordered.size(); ++i) seen.set_local(ordered[i],static_cast<int64_t>(i));
  const auto count=static_cast<int64_t>(ordered.size());
  const auto selected=static_cast<int64_t>(bonds.size());
  const bool narrow=count < (int64_t(1)<<31);
  const auto edge_bytes=static_cast<size_t>(narrow ? 20 : 28);
  TORCH_CHECK(static_cast<uint64_t>(count) <= std::numeric_limits<size_t>::max()/8 &&
              static_cast<uint64_t>(selected) <= std::numeric_limits<size_t>::max()/edge_bytes,
              "Incidence output byte cardinality overflow");
  const auto node_bytes=static_cast<size_t>(count)*8;
  const auto bond_bytes=static_cast<size_t>(selected)*edge_bytes;
  TORCH_CHECK(node_bytes <= std::numeric_limits<size_t>::max()-16 &&
              bond_bytes <= std::numeric_limits<size_t>::max()-16-node_bytes,
              "Incidence output byte cardinality overflow");
  OutputCharge output_charge(budget,node_bytes+bond_bytes+16);
  auto cpu=torch::TensorOptions().device(torch::kCPU);
  auto output_nodes=torch::empty({count},cpu.dtype(torch::kInt64));
  if (count) std::copy(ordered.begin(),ordered.end(),output_nodes.data_ptr<int64_t>());
  auto output_source=torch::empty({selected},cpu.dtype(narrow ? torch::kInt32 : torch::kInt64));
  auto output_receiver=torch::empty_like(output_source);
  auto output_lattice=torch::empty({selected,3},cpu.dtype(torch::kInt32));
  const auto* shifts=lattice.data_ptr<int32_t>();
  auto* output_shifts=output_lattice.data_ptr<int32_t>();
  auto* left32=narrow ? output_source.data_ptr<int32_t>() : nullptr;
  auto* right32=narrow ? output_receiver.data_ptr<int32_t>() : nullptr;
  auto* left64=narrow ? nullptr : output_source.data_ptr<int64_t>();
  auto* right64=narrow ? nullptr : output_receiver.data_ptr<int64_t>();
  for (int64_t i=0; i<selected; ++i) {
    const auto edge=static_cast<int64_t>(bonds[i]);
    const auto a=seen.local(left[edge]), b=seen.local(right[edge]);
    if (narrow) {
      left32[i]=static_cast<int32_t>(a);
      right32[i]=static_cast<int32_t>(b);
    } else {
      left64[i]=a;
      right64[i]=b;
    }
    for (int component=0; component<3; ++component)
      output_shifts[3*i+component]=shifts[3*edge+component];
  }
  auto sizes=torch::empty({2},cpu.dtype(torch::kInt64));
  sizes.data_ptr<int64_t>()[0]=core.numel()+(depth ? shells[1].size() : 0);
  sizes.data_ptr<int64_t>()[1]=core.numel();
  output_charge.commit();
  return {output_nodes,output_source,output_receiver,output_lattice,sizes};
}

static std::vector<Tensor> extract_page_shared(Tensor source, Tensor receiver, Tensor lattice,
                                Tensor offsets, Tensor incidences, Tensor core,
                                int64_t nodes, int64_t depth, int64_t limit, bool prefixes,
                                std::shared_ptr<PayloadBudget> budget) {
  endpoints(source,receiver,nodes);
  TORCH_CHECK(depth >= 1 && depth < std::numeric_limits<int64_t>::max() && limit >= 0 &&
              (!prefixes || depth == 2), "Invalid incidence page depth or limit");
  TORCH_CHECK(lattice.device().is_cpu() && lattice.scalar_type() == torch::kInt32 &&
              lattice.is_contiguous() && lattice.dim() == 2 &&
              lattice.size(0) == source.numel() && lattice.size(1) == 3,
              "Incidence lattice requires contiguous CPU int32 [E,3]");
  TORCH_CHECK(offsets.device().is_cpu() && offsets.scalar_type() == torch::kInt64 &&
              offsets.is_contiguous() && offsets.dim() == 1 && offsets.numel() == nodes+1 &&
              offsets.data_ptr<int64_t>()[0] == 0 &&
              offsets.data_ptr<int64_t>()[nodes] == 2*source.numel(), "Invalid incidence pointer shape");
  TORCH_CHECK(incidences.device().is_cpu() && incidences.is_contiguous() && incidences.dim() == 1 &&
              incidences.numel() == 2*source.numel() &&
              (incidences.scalar_type() == torch::kInt32 || incidences.scalar_type() == torch::kInt64),
              "Invalid incidence edge-ID bank");
  TORCH_CHECK(source.numel() <= (int64_t(1)<<31) || incidences.scalar_type() == torch::kInt64,
              "Incidence edge IDs require int64 for this graph");
  TORCH_CHECK(core.device().is_cpu() && core.scalar_type() == torch::kInt64 &&
              core.is_contiguous() && core.dim() == 1, "Invalid incidence core vector");
  const auto* core_data=core.data_ptr<int64_t>();
  for (int64_t index=0; index<core.numel(); ++index)
    TORCH_CHECK(core_data[index] >= 0 && core_data[index] < nodes,
                "Incidence core node lies outside the node domain");
  if (incidences.scalar_type() == torch::kInt32)
    return page<int32_t>(source,receiver,lattice,offsets,incidences,core,nodes,depth,limit,prefixes,budget);
  return page<int64_t>(source,receiver,lattice,offsets,incidences,core,nodes,depth,limit,prefixes,budget);
}

std::vector<Tensor> extract_page(Tensor source, Tensor receiver, Tensor lattice,
    Tensor offsets, Tensor incidences, Tensor core,int64_t nodes,int64_t depth,int64_t limit,
    bool prefixes,Tensor payload_state) {
  return extract_page_shared(source,receiver,lattice,offsets,incidences,core,nodes,depth,limit,
                              prefixes,std::make_shared<PayloadBudget>(payload_state));
}

std::vector<std::vector<Tensor>> extract_pages(Tensor source, Tensor receiver, Tensor lattice,
    Tensor offsets, Tensor incidences, std::vector<Tensor> cores,
    int64_t nodes, int64_t depth, int64_t limit, bool prefixes, int64_t workers,Tensor payload_state) {
  validate_workers(workers);
  TORCH_CHECK(cores.size() <= static_cast<size_t>(workers),
              "Incidence page batches must not exceed the worker limit");
  std::vector<std::vector<Tensor>> result(cores.size());
  auto budget=std::make_shared<PayloadBudget>(payload_state);
  parallel_ranges(static_cast<int64_t>(cores.size()),workers,
      [&](int64_t begin,int64_t end,std::atomic<bool>& cancelled) {
    for (auto index=begin; index<end; ++index) {
      if (cancelled.load(std::memory_order_relaxed)) return;
      // Each worker owns exactly its output slot. No completion-order append.
      result[index]=extract_page_shared(source,receiver,lattice,offsets,incidences,cores[index],
                                        nodes,depth,limit,prefixes,budget);
    }
  });
  return result;
}

std::vector<Tensor> full_page(Tensor source,Tensor receiver,Tensor lattice,int64_t nodes,Tensor payload_state) {
  endpoints(source,receiver,nodes);
  auto budget=std::make_shared<PayloadBudget>(payload_state);
  const bool narrow=nodes < (int64_t(1)<<31);
  TORCH_CHECK(static_cast<uint64_t>(nodes) <= std::numeric_limits<size_t>::max()/8,
              "Incidence output byte cardinality overflow");
  const auto node_bytes=static_cast<uint64_t>(nodes)*8;
  const auto conversion_bytes=narrow ? static_cast<uint64_t>(source.numel())*8 : uint64_t(0);
  TORCH_CHECK(node_bytes <= std::numeric_limits<size_t>::max()-conversion_bytes,
              "Incidence output byte cardinality overflow");
  OutputCharge charge(budget,node_bytes+conversion_bytes);
  auto dtype=narrow ? torch::kInt32 : torch::kInt64;
  auto ordered=torch::arange(nodes,source.options());
  auto left=source.to(dtype),right=receiver.to(dtype);
  charge.commit();
  return {ordered,left,right,lattice};
}
'''


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline

    return load_inline(name="ictc_capacity_incident_cpu_v6", cpp_sources=_SOURCE,
        functions=["build_index", "validate_cores", "extract_page", "extract_pages",
                   "full_page", "release_payload_outputs"], with_cuda=False,
        extra_cflags=["-O3", "-std=c++17", "-pthread"], extra_ldflags=["-pthread"], verbose=False)


def _allocation_failure(error):
    if isinstance(error, MemoryError):
        return True
    return isinstance(error, RuntimeError) and any(text in str(error).lower() for text in (
        "defaultcpuallocator", "can't allocate memory", "cannot allocate memory",
        "not enough memory", "std::bad_alloc", "out of memory", "incidence worker resource unavailable",
        "incidence payload budget exhausted"))


def _payload_state(limit):
    if type(limit) is not int or not 0 <= limit <= _INT64_MAX:
        raise ValueError("The incidence payload allowance must be a nonnegative int64 byte count")
    return torch.tensor([limit,0,0,0,0,0,0,0],dtype=torch.int64,device="cpu")


def _checked_workers(workers):
    if type(workers) is not int or workers < 1:
        raise ValueError("Incidence workers must be a positive integer")
    available = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    if workers > available:
        raise ValueError("Incidence workers exceed process CPU affinity")
    return workers


def _signature(value):
    return (value.data_ptr(), tuple(value.shape), value.dtype, value.device, value._version)


class HostIncidentIndex:
    """One-construction index; use ``close``/``with`` before graph evaluation.

    The canonical endpoint tensors must remain immutable. Core partitions must
    be contiguous CPU int64 NumPy/Tensor vectors and disjoint within each
    64-page pack, as required by the streamed labels. No normalization copies
    are made. Core validation restores private CSR marks before any extractor.
    """

    def __init__(self, source, receiver, nodes, offsets, incidences, extension, *, workers=1,
                 scratch_guard=None,memory_budget_bytes=None):
        self.source, self.receiver, self.nodes = source, receiver, nodes
        self.offsets, self.incidences, self.extension = offsets, incidences, extension
        self.workers = _checked_workers(workers)
        if scratch_guard is not None and not callable(scratch_guard):
            raise ValueError("The incidence scratch guard must be callable")
        self.scratch_guard = scratch_guard
        self.memory_budget_bytes = memory_budget_bytes
        self.last_payload_state = None
        self._inputs = (_signature(source), _signature(receiver))
        self._index = (_signature(offsets), _signature(incidences))
        self.closed = False
        self.fallback_reason = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError("The temporary incidence index is closed")
        return self

    def __exit__(self, *unused):
        self.close()

    def close(self):
        self.source = self.receiver = self.offsets = self.incidences = None
        self.scratch_guard = None
        self.closed = True

    def _scratch_ready(self):
        return self.scratch_guard is None or bool(self.scratch_guard())

    def _retire(self, reason):
        self.fallback_reason = reason
        self.close()
        return None

    def _payload_quota(self, produced_bytes=0):
        reader = getattr(self.scratch_guard,"remaining_bytes",None)
        if reader is not None:
            if not callable(reader):
                raise ValueError("Incidence remaining_bytes must be callable")
            remaining = reader()
        else:
            resident = (self.offsets.numel()*self.offsets.element_size()
                        +self.incidences.numel()*self.incidences.element_size())
            remaining = max(0,(self.memory_budget_bytes or 0)-resident-produced_bytes)
        state = _payload_state(remaining)
        self.last_payload_state = state
        return state

    def try_build_tiles(self, source, receiver, lattice, cores, nodes, depth, limit, *, layer_prefixes=False):
        """Return exact tiles, or ``None`` only after retiring unavailable scratch."""
        if self.closed:
            return None
        if nodes != self.nodes or (_signature(source), _signature(receiver)) != self._inputs:
            raise ValueError("Incidence index does not match the immutable endpoint graph")
        if (_signature(self.offsets), _signature(self.incidences)) != self._index:
            raise ValueError("The temporary incidence index was modified")
        if (lattice.device.type != "cpu" or lattice.dtype != torch.int32
                or not lattice.is_contiguous() or lattice.shape != (source.numel(),3)):
            raise ValueError("Incidence lattice requires contiguous CPU int32 [E,3]")
        if type(depth) is not int or depth < 1 or layer_prefixes and depth != 2:
            raise ValueError("Invalid incidence depth or layer prefixes")
        if type(limit) is not int or limit < 0:
            raise ValueError("Incidence page limit must be a nonnegative integer")
        _checked_workers(self.workers)
        result, batch = [], []
        try:
            normalized = []
            for core in cores:
                if isinstance(core,torch.Tensor):
                    if (core.device.type != "cpu" or core.ndim != 1 or core.dtype != torch.int64
                            or not core.is_contiguous()):
                        raise ValueError("Incidence cores require contiguous CPU int64 NumPy/Tensor vectors")
                    normalized.append(core)
                elif isinstance(core,np.ndarray):
                    if core.ndim != 1 or core.dtype != np.dtype(np.int64) or not core.flags.c_contiguous:
                        raise ValueError("Incidence cores require contiguous CPU int64 NumPy/Tensor vectors")
                    normalized.append(torch.from_numpy(core))
                else:
                    raise ValueError("Incidence cores require contiguous CPU int64 NumPy/Tensor vectors")
            quota = self._payload_quota()
            try:
                self.extension.validate_cores(normalized,nodes,quota,self.offsets)
            finally:
                self.extension.release_payload_outputs(quota)
            if not self._scratch_ready():
                return self._retire("incidence_scratch_guard")
            if len(normalized) == 1 and normalized[0].numel() == nodes:
                quota = self._payload_quota()
                try:
                    ordered,left,right,shift = self.extension.full_page(source,receiver,lattice,nodes,quota)
                    batch = [(ordered,nodes,left,right,shift)]
                    if not self._scratch_ready():
                        batch.clear()
                        return self._retire("incidence_scratch_guard")
                    return batch, []
                finally:
                    self.extension.release_payload_outputs(quota)
            result, oversized = [None]*len(normalized), []
            produced_bytes = 0
            for begin in range(0,len(normalized),self.workers):
                if not self._scratch_ready():
                    result.clear()
                    return self._retire("incidence_scratch_guard")
                batch_cores = normalized[begin:begin+self.workers]
                # C++ owns at most this many page temporaries simultaneously.
                quota = self._payload_quota(produced_bytes)
                try:
                    batch = self.extension.extract_pages(source,receiver,lattice,self.offsets,
                        self.incidences,batch_cores,nodes,depth,limit,layer_prefixes,self.workers,quota)
                    if not self._scratch_ready():
                        batch.clear()
                        result.clear()
                        return self._retire("incidence_scratch_guard")
                    for offset,values in enumerate(batch):
                        index = begin+offset
                        if not values:
                            oversized.append(index)
                            continue
                        ordered,left,right,shift,prefixes = values
                        tile = (ordered,batch_cores[offset].numel(),left,right,shift)
                        result[index] = tile+(tuple(prefixes.tolist()),) if layer_prefixes else tile
                        produced_bytes += sum(value.numel()*value.element_size() for value in values[:4])
                    batch.clear()
                finally:
                    # Held output reservations survive all worker joins and
                    # Python tensor/tuple conversion, including exceptional exits.
                    self.extension.release_payload_outputs(quota)
            return result, oversized
        except (MemoryError,RuntimeError) as error:
            if not _allocation_failure(error):
                raise
            batch.clear()
            result.clear()
            return self._retire(str(error))


def try_build_incident_index(source, receiver, nodes, *, memory_budget_bytes=None, diagnostics=None,
                             workers=1, scratch_guard=None):
    """Attempt the optional index using an explicit, process-local RAM allowance.

    No default allocation or MPI/environment inference is made. Missing budget,
    insufficient allowance, unavailable compilation, or CPU allocation failure
    returns ``None``. Invalid graph dimensions/endpoints always raise.
    Workers never exceed this process's CPU affinity or change global thread
    settings. Page extraction is bounded to that many simultaneous temporaries;
    an optional zero-argument RAM guard can retire them before streamed replay.
    """
    if (not isinstance(source,torch.Tensor) or not isinstance(receiver,torch.Tensor)
            or source.device.type != "cpu" or receiver.device.type != "cpu"
            or source.dtype != torch.int64 or receiver.dtype != torch.int64
            or source.ndim != 1 or receiver.shape != source.shape
            or not source.is_contiguous() or not receiver.is_contiguous()):
        raise ValueError("Incidence endpoints require contiguous CPU int64 vectors")
    workers = _checked_workers(workers)
    if scratch_guard is not None and not callable(scratch_guard):
        raise ValueError("The incidence scratch guard must be callable")
    required = incident_index_bytes(nodes,source.numel())
    if memory_budget_bytes is not None and (type(memory_budget_bytes) is not int or memory_budget_bytes < 0):
        raise ValueError("The incidence RAM allowance must be a nonnegative integer")
    def unavailable(reason):
        # Even an unavailable optional implementation must not hide malformed
        # endpoints. Scalar CPU reductions use bounded views, not E-sized masks.
        # Successful construction checks these ranges in its counting pass.
        for value in (source,receiver):
            for begin in range(0,value.numel(),1<<20):
                part = value[begin:begin+(1<<20)]
                if int(part.min()) < 0 or int(part.max()) >= nodes:
                    raise ValueError("Incidence endpoint lies outside the node domain")
        if diagnostics is not None:
            diagnostics.update(status="stream_fallback",reason=reason,required_bytes=required,
                               memory_budget_bytes=memory_budget_bytes,workers=workers)
        return None
    if memory_budget_bytes is None or required > memory_budget_bytes:
        return unavailable("incidence_memory_budget")
    if scratch_guard is not None and not bool(scratch_guard()):
        return unavailable("incidence_scratch_guard")
    try:
        extension = _extension()
    except Exception as error:
        return unavailable("incidence_compilation_unavailable: "+str(error))
    try:
        offsets,incidences = extension.build_index(source,receiver,nodes,workers)
    except (MemoryError,RuntimeError) as error:
        if not _allocation_failure(error):
            raise
        return unavailable("incidence_allocation_unavailable: "+str(error))
    if scratch_guard is not None and not bool(scratch_guard()):
        del offsets,incidences
        return unavailable("incidence_scratch_guard")
    index = HostIncidentIndex(source,receiver,nodes,offsets,incidences,extension,
                              workers=workers,scratch_guard=scratch_guard,memory_budget_bytes=memory_budget_bytes)
    if diagnostics is not None:
        diagnostics.update(status="ready",required_bytes=required,memory_budget_bytes=memory_budget_bytes,
                           incidence_dtype=str(incidences.dtype),persistent=False,workers=workers)
    return index
