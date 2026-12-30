#include "pair_mff_torch_kokkos.h"

#ifdef LMP_KOKKOS

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "comm_brick.h"
#include "comm_kokkos.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "neigh_list.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "neighbor_kokkos.h"
#include "update.h"
#include "utils.h"

#include "mff_torch_engine.h"
#include "mff_reciprocal_solver.h"
#include "mff_tree_fmm_solver.h"
#include "mff_host_pair_channel.h"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <cstring>
#include <fstream>
#include <vector>
#include <unistd.h>

using namespace LAMMPS_NS;

namespace {

static_assert(sizeof(float) == 4 && sizeof(double) == 8
              && std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);

template <class T> struct ScopedHostPairValue {
  T &value;
  T prior;
  explicit ScopedHostPairValue(T &entry) : value(entry), prior(entry) {}
  ScopedHostPairValue(T &entry,T selected) : value(entry), prior(entry) { value = selected; }
  ~ScopedHostPairValue() { value = prior; }
};

bool read_unsigned_environment(const char *name,uint64_t &value) {
  const char *text = std::getenv(name);
  if (!text || !*text) return false;
  uint64_t parsed = 0;
  for (const char *p=text; *p; ++p) {
    if (*p < '0' || *p > '9' || parsed > (UINT64_MAX-static_cast<unsigned>(*p-'0'))/10) return false;
    parsed = 10*parsed+static_cast<unsigned>(*p-'0');
  }
  value = parsed;
  return parsed != 0;
}

bool native_audit_host_remaining(int ranks,uint64_t &remaining) {
  // Audit-only admission. Unknown job limits are a clear refusal, rather
  // than permitting an optional full-field reference to overrun a large job.
  uint64_t job_mib = 0;
  if (!read_unsigned_environment("SLURM_MEM_PER_NODE",job_mib)) {
    uint64_t per_cpu,cpus;
    if (!read_unsigned_environment("SLURM_MEM_PER_CPU",per_cpu)
        || !read_unsigned_environment("SLURM_CPUS_ON_NODE",cpus)
        || !mfftorch::host_pair_product(per_cpu,cpus,job_mib)) return false;
  }
  uint64_t job_bytes;
  if (ranks <= 0 || !mfftorch::host_pair_product(job_mib,1u<<20,job_bytes)) return false;
  std::ifstream process("/proc/self/statm");
  uint64_t virtual_pages,resident_pages;
  const long page_size = sysconf(_SC_PAGESIZE);
  uint64_t rss;
  if (!(process >> virtual_pages >> resident_pages) || page_size <= 0
      || !mfftorch::host_pair_product(resident_pages,static_cast<uint64_t>(page_size),rss)) return false;
  std::ifstream memory("/proc/meminfo");
  std::string line;
  uint64_t available = 0;
  while (std::getline(memory,line)) {
    if (line.rfind("MemAvailable:",0) != 0) continue;
    const char *text = line.c_str()+13;
    char *end;
    const auto kib = std::strtoull(text,&end,10);
    if (end == text || !mfftorch::host_pair_product(kib,1024,available)) return false;
    break;
  }
  constexpr uint64_t headroom = 64u<<20;
  const uint64_t share = job_bytes/static_cast<uint64_t>(ranks);
  if (share <= rss || share-rss <= headroom || available/static_cast<uint64_t>(ranks) <= headroom)
    return false;
  remaining = std::min(share-rss-headroom,available/static_cast<uint64_t>(ranks)-headroom);
  return true;
}

bool native_adjacency_host_candidate(bool default_activation, bool explicit_host,
                                     bool automatic_storage, int current_owned) {
  // Empty evaluation has not replaced Python's previous domain graph yet.
  // Default admission must use the current native count, including for host.
  if (default_activation && current_owned <= 0) return false;
  return explicit_host || (automatic_storage && current_owned > 0);
}

// Forward packets carry two unchanged FP32 bit patterns per MPI double.
// There is no floating-point arithmetic on the carrier. Reverse sums retain
// FP64 values and order. Reverse packing serializes pristine
// FP32 source rows as bit pairs and retains FP64 partial rows as doubles.
KOKKOS_INLINE_FUNCTION
double pack_feature_pair(float low, float high) {
  uint32_t lo, hi;
#if defined(__CUDA_ARCH__)
  lo = __float_as_uint(low);
  hi = __float_as_uint(high);
#else
  std::memcpy(&lo, &low, sizeof(lo));
  std::memcpy(&hi, &high, sizeof(hi));
#endif
  const uint64_t bits = uint64_t(lo) | (uint64_t(hi) << 32);
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(bits));
#else
  double result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

KOKKOS_INLINE_FUNCTION
float unpack_feature_pair(double packet, bool high) {
  uint64_t bits;
#if defined(__CUDA_ARCH__)
  bits = static_cast<uint64_t>(__double_as_longlong(packet));
#else
  std::memcpy(&bits, &packet, sizeof(bits));
#endif
  const uint32_t part = static_cast<uint32_t>(high ? bits >> 32 : bits);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(part);
#else
  float result;
  std::memcpy(&result, &part, sizeof(result));
  return result;
#endif
}

KOKKOS_INLINE_FUNCTION
double reverse_wire_descriptor(uint64_t bits) {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(bits));
#else
  double result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

KOKKOS_INLINE_FUNCTION
uint64_t reverse_wire_bits(double carrier) {
#if defined(__CUDA_ARCH__)
  return static_cast<uint64_t>(__double_as_longlong(carrier));
#else
  uint64_t result;
  std::memcpy(&result, &carrier, sizeof(result));
  return result;
#endif
}

// Kokkos supports host-staged packets in its device Pair callbacks. Select
// those callbacks locally without asking MPI to accept device pointers and
// without changing communication policy for other pair styles or atom data.
struct ScopedPairDeviceStaging {
  CommKokkos *communication = nullptr;
  bool forward = true, reverse = true;
  bool device = false;
  ScopedPairDeviceStaging(Comm *base, bool enabled) {
    communication = dynamic_cast<CommKokkos*>(base);
    if (communication) {
      device = enabled;
#ifdef MFF_KOKKOS_COMM_LEGACY
      forward = communication->forward_pair_comm_legacy;
      reverse = communication->reverse_pair_comm_legacy;
      communication->forward_pair_comm_legacy = !enabled;
      communication->reverse_pair_comm_legacy = !enabled;
#elif defined(MFF_KOKKOS_COMM_CLASSIC)
      forward = communication->forward_pair_comm_classic;
      reverse = communication->reverse_pair_comm_classic;
      communication->forward_pair_comm_classic = !enabled;
      communication->reverse_pair_comm_classic = !enabled;
#endif
    }
  }
  ~ScopedPairDeviceStaging() {
    if (communication) {
#ifdef MFF_KOKKOS_COMM_LEGACY
      communication->forward_pair_comm_legacy = forward;
      communication->reverse_pair_comm_legacy = reverse;
#elif defined(MFF_KOKKOS_COMM_CLASSIC)
      communication->forward_pair_comm_classic = forward;
      communication->reverse_pair_comm_classic = reverse;
#endif
    }
  }
};

struct CellGeom {
  float cell[3][3];
  float inv[3][3];
  int pbc[3];
};

CellGeom build_cell_geom(const LAMMPS_NS::Domain* domain) {
  CellGeom g{};
  g.cell[0][0] = static_cast<float>(domain->xprd);
  g.cell[0][1] = 0.0f;
  g.cell[0][2] = 0.0f;
  g.cell[1][0] = static_cast<float>(domain->xy);
  g.cell[1][1] = static_cast<float>(domain->yprd);
  g.cell[1][2] = 0.0f;
  g.cell[2][0] = static_cast<float>(domain->xz);
  g.cell[2][1] = static_cast<float>(domain->yz);
  g.cell[2][2] = static_cast<float>(domain->zprd);
  g.pbc[0] = domain->xperiodic;
  g.pbc[1] = domain->yperiodic;
  g.pbc[2] = domain->zperiodic;

  const double a = g.cell[0][0], b = g.cell[0][1], c = g.cell[0][2];
  const double d = g.cell[1][0], e = g.cell[1][1], f = g.cell[1][2];
  const double h = g.cell[2][0], i = g.cell[2][1], j = g.cell[2][2];
  const double det = a * (e * j - f * i) - b * (d * j - f * h) + c * (d * i - e * h);
  if (std::abs(det) < 1e-12) {
    throw std::runtime_error("mff/torch/kk encountered a singular cell matrix");
  }
  const double inv_det = 1.0 / det;
  g.inv[0][0] = static_cast<float>((e * j - f * i) * inv_det);
  g.inv[0][1] = static_cast<float>((c * i - b * j) * inv_det);
  g.inv[0][2] = static_cast<float>((b * f - c * e) * inv_det);
  g.inv[1][0] = static_cast<float>((f * h - d * j) * inv_det);
  g.inv[1][1] = static_cast<float>((a * j - c * h) * inv_det);
  g.inv[1][2] = static_cast<float>((c * d - a * f) * inv_det);
  g.inv[2][0] = static_cast<float>((d * i - e * h) * inv_det);
  g.inv[2][1] = static_cast<float>((b * h - a * i) * inv_det);
  g.inv[2][2] = static_cast<float>((a * e - b * d) * inv_det);
  return g;
}

KOKKOS_INLINE_FUNCTION
int nearest_int_device(const float x) {
  return (x >= 0.0f) ? static_cast<int>(x + 0.5f) : static_cast<int>(x - 0.5f);
}

KOKKOS_INLINE_FUNCTION
bool lexicographic_positive_shift(const int sx, const int sy, const int sz) {
  return sx > 0 || (sx == 0 && sy > 0) || (sx == 0 && sy == 0 && sz > 0);
}

#ifdef MFF_ENABLE_PERIODIC_HP
// Capacity plans retain the global topology on the CPU. Export the existing
// Kokkos skin list through bounded device/pinned stages instead of allocating
// another full set of source, receiver and lattice arrays on the GPU.
class HostTopologyExporter {
 public:
  static constexpr int64_t max_chunk_bonds = 1 << 20;

  HostTopologyExporter(int64_t bonds, const torch::TensorOptions& device_options)
      : bonds_(bonds), chunk_bonds_(std::min(bonds, max_chunk_bonds)) {
    const auto host_options = device_options.device(torch::kCPU).pinned_memory(false);
    source = torch::empty({bonds}, host_options);
    receiver = torch::empty_like(source);
    lattice = torch::empty({bonds, 3}, host_options.dtype(torch::kInt32));
    source_stage_ = torch::empty({chunk_bonds_}, device_options);
    receiver_stage_ = torch::empty_like(source_stage_);
    lattice_stage_ = torch::empty({chunk_bonds_, 3}, device_options.dtype(torch::kInt32));
    try {
      const auto pinned = host_options.pinned_memory(true);
      source_host_stage_ = torch::empty({chunk_bonds_}, pinned);
      receiver_host_stage_ = torch::empty({chunk_bonds_}, pinned);
      lattice_host_stage_ = torch::empty({chunk_bonds_, 3}, pinned.dtype(torch::kInt32));
    } catch (const c10::Error&) {
      source_host_stage_ = receiver_host_stage_ = lattice_host_stage_ = torch::Tensor();
      source_host_stage_ = torch::empty({chunk_bonds_}, host_options);
      receiver_host_stage_ = torch::empty({chunk_bonds_}, host_options);
      lattice_host_stage_ = torch::empty({chunk_bonds_, 3}, host_options.dtype(torch::kInt32));
    }
  }

  struct Chunk {
    int first, last;
    int64_t end;
  };

  Chunk chunk(const int64_t* offsets, int inum, int64_t begin) const {
    const int64_t end = begin+std::min(chunk_bonds_, bonds_-begin);
    // Include only rows intersecting [begin,end). Repeated offsets are rows
    // without half-bonds. Clipping in the fill kernel also handles a single
    // row longer than a stage without imposing any degree or edge cap.
    const int first = static_cast<int>(std::upper_bound(offsets, offsets+inum, begin)-offsets)-1;
    const int last = static_cast<int>(std::lower_bound(offsets+first, offsets+inum, end)-offsets);
    return {first, last, end};
  }

  int64_t* source_stage_data() { return source_stage_.data_ptr<int64_t>(); }
  int64_t* receiver_stage_data() { return receiver_stage_.data_ptr<int64_t>(); }
  int32_t* lattice_stage_data() { return lattice_stage_.data_ptr<int32_t>(); }

  void download(int64_t begin, int64_t end) {
    const int64_t count = end-begin;
    Kokkos::fence();
    source_host_stage_.narrow(0, 0, count).copy_(source_stage_.narrow(0, 0, count));
    receiver_host_stage_.narrow(0, 0, count).copy_(receiver_stage_.narrow(0, 0, count));
    lattice_host_stage_.narrow(0, 0, count).copy_(lattice_stage_.narrow(0, 0, count));
    std::copy_n(source_host_stage_.data_ptr<int64_t>(), count, source.data_ptr<int64_t>()+begin);
    std::copy_n(receiver_host_stage_.data_ptr<int64_t>(), count, receiver.data_ptr<int64_t>()+begin);
    std::copy_n(lattice_host_stage_.data_ptr<int32_t>(), 3*count, lattice.data_ptr<int32_t>()+3*begin);
  }

  torch::Tensor source, receiver, lattice;

 private:
  int64_t bonds_, chunk_bonds_;
  torch::Tensor source_stage_, receiver_stage_, lattice_stage_;
  torch::Tensor source_host_stage_, receiver_host_stage_, lattice_host_stage_;
};
#endif

KOKKOS_INLINE_FUNCTION
bool keep_canonical_mbd_edge(const int src, const int dst, const int sx, const int sy, const int sz) {
  return src < dst || (src == dst && lexicographic_positive_shift(sx, sy, sz));
}

double norm3_host(double x, double y, double z) {
  return std::sqrt(x * x + y * y + z * z);
}

double periodic_face_height(const CellGeom& geom, int axis) {
  const double ax = geom.cell[0][0], ay = geom.cell[0][1], az = geom.cell[0][2];
  const double bx = geom.cell[1][0], by = geom.cell[1][1], bz = geom.cell[1][2];
  const double cx = geom.cell[2][0], cy = geom.cell[2][1], cz = geom.cell[2][2];
  const double det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  const double volume = std::abs(det);
  if (axis == 0) return volume / std::max(norm3_host(by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx), 1.0e-12);
  if (axis == 1) return volume / std::max(norm3_host(cy * az - cz * ay, cz * ax - cx * az, cx * ay - cy * ax), 1.0e-12);
  return volume / std::max(norm3_host(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), 1.0e-12);
}

void validate_mbd_dispersion_single_image_cutoff(
    Error *error, const CellGeom& geom, double dispersion_cutoff, const char *style_name) {
  const double tol = 1.0e-9 * std::max(1.0, dispersion_cutoff);
  for (int axis = 0; axis < 3; ++axis) {
    if (!geom.pbc[axis]) continue;
    const double height = periodic_face_height(geom, axis);
    if (2.0 * dispersion_cutoff > height + tol) {
      error->all(
          FLERR,
          (std::string(style_name) +
           " MBD dispersion cutoff is too large for the runtime nearest-image dispersion graph: "
           "2*dispersion_cutoff=" + std::to_string(2.0 * dispersion_cutoff) +
           " exceeds periodic face height " + std::to_string(height) +
           ". LAMMPS mff/torch deployment cannot represent the exact multi-image/self-image "
           "MBD graph used by the Python brute-force small-cell path; use a larger cell, a smaller "
           "dispersion cutoff, or train/deploy with mbd_operator_backend=pme_fft.")
              .c_str());
    }
  }
}

void sort_edge_vectors(std::vector<int64_t>& src, std::vector<int64_t>& dst, std::vector<float>& shifts) {
  const size_t n = src.size();
  if (n <= 1) return;
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (dst[a] != dst[b]) return dst[a] < dst[b];
    if (src[a] != src[b]) return src[a] < src[b];
    for (int k = 0; k < 3; ++k) {
      const float sa = shifts[3 * a + static_cast<size_t>(k)];
      const float sb = shifts[3 * b + static_cast<size_t>(k)];
      if (sa != sb) return sa < sb;
    }
    return a < b;
  });
  std::vector<int64_t> src_sorted;
  std::vector<int64_t> dst_sorted;
  std::vector<float> shifts_sorted;
  src_sorted.reserve(n);
  dst_sorted.reserve(n);
  shifts_sorted.reserve(3 * n);
  for (size_t idx : order) {
    src_sorted.push_back(src[idx]);
    dst_sorted.push_back(dst[idx]);
    shifts_sorted.push_back(shifts[3 * idx + 0]);
    shifts_sorted.push_back(shifts[3 * idx + 1]);
    shifts_sorted.push_back(shifts[3 * idx + 2]);
  }
  src.swap(src_sorted);
  dst.swap(dst_sorted);
  shifts.swap(shifts_sorted);
}

mfftorch::ReciprocalInputs make_reciprocal_inputs(
    MPI_Comm world,
    const torch::Tensor& local_pos,
    const torch::Tensor& local_source,
    const torch::Tensor& cell,
    const CellGeom& geom,
    bool need_energy,
    const torch::Device& preferred_device) {
  mfftorch::ReciprocalInputs inputs;
  int world_rank = 0;
  int world_size = 1;
  MPI_Comm_rank(world, &world_rank);
  MPI_Comm_size(world, &world_size);
  int64_t local_n = local_pos.defined() ? local_pos.size(0) : 0;
  int64_t global_offset = 0;
  MPI_Exscan(&local_n, &global_offset, 1, MPI_LONG_LONG, MPI_SUM, world);
  if (world_rank == 0) global_offset = 0;
  inputs.world = world;
  inputs.local_pos = local_pos;
  inputs.local_source = local_source;
  inputs.local_global_ids =
      torch::arange(global_offset, global_offset + local_n, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
  inputs.cell = cell;
  inputs.pbc = {geom.pbc[0], geom.pbc[1], geom.pbc[2]};
  inputs.need_energy = need_energy;
  inputs.preferred_device = preferred_device;
  inputs.world_rank = world_rank;
  inputs.world_size = world_size;
  return inputs;
}

}  // namespace

template <class DeviceType>
PairMFFTorchKokkos<DeviceType>::PairMFFTorchKokkos(LAMMPS *lmp) : PairMFFTorch(lmp) {
  kokkosable = 1;
  atomKK = (AtomKokkos *)atom;
  kernel_execution_space_ = ExecutionSpaceFromDevice<DeviceType>::space;
  // The integrator inspects Pair::execution_space. Keep it distinct from
  // the neighbor/kernel space used by optional host-staged force routes.
  Pair::execution_space = kernel_execution_space_;
#if defined(MFF_ENABLE_PERIODIC_HP) && defined(MFF_KOKKOS_HOST_PAIR_CHANNEL)
  native_host_pair_channel_.owner = this;
#endif
}

template <class DeviceType>
void *PairMFFTorchKokkos<DeviceType>::extract(const char *name,int &dimension) {
#if defined(MFF_ENABLE_PERIODIC_HP) && defined(MFF_KOKKOS_HOST_PAIR_CHANNEL)
  if (name && std::strcmp(name,"hpx_native_host_pair_channel_v1") == 0) {
    dimension = 0;
    return &native_host_pair_channel_;
  }
#endif
  return PairMFFTorch::extract(name,dimension);
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::settings(int narg, char **arg) {
  const auto periodic_option = [](std::string_view option) {
    return option == "radial_lower" || option == "degree_workspace" || option == "model_kind" ||
           option == "head" || option == "radial_mode" || option == "radial_bank" || option == "mpi_mode" ||
           option == "mpi_staging" || option == "receiver_workspace" || option == "mpi_forward_pack" ||
           option == "mpi_reverse_pack" ||
           option == "channel_projection" || option == "execution_profile" ||
           option == "capacity_multilayer_schedule" || option == "capacity_state_storage" ||
           option == "capacity_tile_atoms" || option == "capacity_max_tile_atoms";
  };
  int option_start = narg;
  while (option_start > 2 && periodic_option(arg[option_start - 2])) option_start -= 2;
  const bool enable_periodic = option_start > 1 && std::string_view(arg[option_start - 1]) == "native_periodic";
  std::optional<double> radial_lower;
  int degree_workspace = -1;
  native_model_kind_ = native_radial_mode_ = native_radial_bank_ = "auto";
  native_receiver_workspace_ = "auto";
  native_channel_projection_ = "auto";
  native_execution_profile_.clear();
  native_capacity_schedule_.clear();
  native_capacity_storage_.clear();
  native_capacity_tile_atoms_.reset();
  native_capacity_max_tile_atoms_.reset();
  native_head_ = "omat_pbe";
  native_mpi_mode_ = "layer";
  native_gpu_staging_ = true;
  native_forward_packing_ = true;
  const char *reverse_pack = std::getenv("MFF_NATIVE_REVERSE_PACK");
  const char *reverse_check = std::getenv("MFF_CHECK_NATIVE_REVERSE_PACK");
  native_reverse_packing_ = !reverse_pack || std::string_view(reverse_pack) == "1";
  native_reverse_pack_selection_ = reverse_pack ? reverse_pack : "auto";
  native_reverse_pack_source_ = reverse_pack ? "environment" : "default";
  native_reverse_pack_check_ = reverse_check && std::string_view(reverse_check) == "1";
  native_kokkos_staging_ = false;
  comm_forward = 0;
  comm_reverse = comm_reverse_off = 3;
  if (enable_periodic) {
    for (int i = option_start; i < narg; i += 2) {
      if (std::string_view(arg[i]) == "radial_lower")
        radial_lower = utils::numeric(FLERR, arg[i + 1], false, lmp);
      else if (std::string_view(arg[i]) == "degree_workspace") {
        const std::string_view value = arg[i + 1];
        degree_workspace = value == "auto" ? -1 :
            (utils::logical(FLERR, arg[i + 1], false, lmp) ? 1 : 0);
      }
      else if (std::string_view(arg[i]) == "model_kind") native_model_kind_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "head") native_head_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "radial_mode") native_radial_mode_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "radial_bank") native_radial_bank_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "receiver_workspace") native_receiver_workspace_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "channel_projection") native_channel_projection_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "execution_profile") native_execution_profile_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "capacity_multilayer_schedule") native_capacity_schedule_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "capacity_state_storage") native_capacity_storage_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "capacity_tile_atoms")
        native_capacity_tile_atoms_ = utils::bnumeric(FLERR, arg[i + 1], false, lmp);
      else if (std::string_view(arg[i]) == "capacity_max_tile_atoms")
        native_capacity_max_tile_atoms_ = utils::bnumeric(FLERR, arg[i + 1], false, lmp);
      else if (std::string_view(arg[i]) == "mpi_forward_pack") {
        const std::string_view value = arg[i + 1];
        if (value != "yes" && value != "no")
          error->all(FLERR, "mff/torch/kk mpi_forward_pack must be yes or no");
        native_forward_packing_ = value == "yes";
      }
      else if (std::string_view(arg[i]) == "mpi_reverse_pack") {
        const std::string_view value = arg[i + 1];
        if (value != "auto" && value != "yes" && value != "no")
          error->all(FLERR, "mff/torch/kk mpi_reverse_pack must be auto, yes or no");
        // An explicit CLI selection, including auto, takes precedence over the environment.
        native_reverse_packing_ = value != "no";
        native_reverse_pack_selection_ = value;
        native_reverse_pack_source_ = "cli";
      }
      else if (std::string_view(arg[i]) == "mpi_mode") native_mpi_mode_ = arg[i + 1];
      else if (std::string_view(arg[i]) == "mpi_staging") {
        const std::string_view value = arg[i + 1];
        if (value != "gpu" && value != "kokkos" && value != "host")
          error->all(FLERR, "mff/torch/kk mpi_staging must be gpu, kokkos or host");
        native_gpu_staging_ = value != "host";
        native_kokkos_staging_ = value == "kokkos";
      }
    }
  } else if (narg > 2 && std::string_view(arg[narg - 2]) == "native_periodic" &&
             periodic_option(arg[narg - 1])) {
    error->all(FLERR, (std::string("mff/torch/kk ") + arg[narg - 1] + " expects a value").c_str());
  }
  PairMFFTorch::settings(enable_periodic ? option_start - 1 : narg, arg);
  if (radial_lower && (!std::isfinite(*radial_lower) || *radial_lower <= 0.0 || *radial_lower >= cut_global_))
    error->all(FLERR, "mff/torch/kk radial_lower must be positive and smaller than the model cutoff");
  if (enable_periodic || native_periodic_) engine_loaded_ = false;
  native_periodic_ = enable_periodic;
  if (native_receiver_workspace_ != "auto" && native_receiver_workspace_ != "compact"
      && native_receiver_workspace_ != "full")
    error->all(FLERR, "mff/torch/kk receiver_workspace must be auto, compact or full");
  if (native_channel_projection_ != "auto" && native_channel_projection_ != "triton"
      && native_channel_projection_ != "cublas" && native_channel_projection_ != "legacy")
    error->all(FLERR, "mff/torch/kk channel_projection must be auto, triton, cublas or legacy");
  if (native_mpi_mode_ != "layer" && native_mpi_mode_ != "halo")
    error->all(FLERR, "mff/torch/kk mpi_mode must be layer or halo");
#ifndef MFF_KOKKOS_PAIR_COMM
  if (enable_periodic && native_kokkos_staging_)
    error->all(FLERR, "mff/torch/kk mpi_staging kokkos requires Kokkos Pair communication callbacks; "
                      "use mpi_staging gpu or host with this LAMMPS build");
#endif
  degree_workspace_ = degree_workspace;
  // Keep unrelated Kokkos atom views clean for the integrator and thermo output.
  datamask_read = native_periodic_ ? (X_MASK | F_MASK | TYPE_MASK | TAG_MASK) : ALL_MASK;
  datamask_modify = native_periodic_ ? F_MASK : ALL_MASK;
  respa_enable = !native_periodic_;
#ifdef MFF_ENABLE_PERIODIC_HP
  periodic_hp_.reset();
  radial_lower_ = radial_lower;
#else
  if (native_periodic_)
    error->all(FLERR, "mff/torch/kk native_periodic requires a build with MFF_ENABLE_PERIODIC_HP");
#endif
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::init_style() {
  const bool debug_bundle = std::getenv("MFF_DEBUG_BUNDLE") != nullptr;
  Pair::execution_space = kernel_execution_space_;
  if (core_pt_path_.empty()) error->all(FLERR, "pair_coeff for mff/torch must specify core.pt path");
  configure_message_depth();

#ifdef MFF_ENABLE_PERIODIC_HP
  const char *host_channel = std::getenv("HPX_NATIVE_HOST_PAIR_CHANNEL");
  if (host_channel && std::strcmp(host_channel,"0") != 0 && std::strcmp(host_channel,"1") != 0)
    error->one(FLERR,"HPX_NATIVE_HOST_PAIR_CHANNEL must be 0 or 1");
  native_host_pair_channel_requested_ = host_channel && std::strcmp(host_channel,"1") == 0;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  native_host_pair_channel_.enabled = 0;
  native_host_pair_channel_.audit_reference_active = 0;
  native_host_pair_channel_.retire_device_packets = 0;
#else
  if (native_host_pair_channel_requested_)
    error->one(FLERR,"HPX_NATIVE_HOST_PAIR_CHANNEL=1 requires the matched Host Pair channel core patch and rebuild");
#endif
  if (native_host_pair_channel_requested_ && !native_periodic_)
    error->one(FLERR,"HPX_NATIVE_HOST_PAIR_CHANNEL=1 requires native_periodic");
  if (native_periodic_) {
    native_layer_exchange_ = comm->nprocs > 1 && native_mpi_mode_ == "layer";
    const char *adjacency = std::getenv("HPX_NATIVE_RETIRE_ADJACENCY");
    if (adjacency && std::strcmp(adjacency, "0") != 0 && std::strcmp(adjacency, "1") != 0)
      error->one(FLERR, "HPX_NATIVE_RETIRE_ADJACENCY must be 0 or 1");
    native_adjacency_default_ = adjacency == nullptr;
    native_adjacency_requested_ = native_adjacency_default_ || std::strcmp(adjacency, "1") == 0;
    native_adjacency_retired_ = false;
    if (kernel_execution_space_ != Device || device_str_ != "cuda")
      error->all(FLERR, "mff/torch/kk native_periodic requires the Kokkos CUDA device");
    if (force->newton_pair)
      error->all(FLERR, "mff/torch/kk native_periodic requires newton pair off");
    if (std::string(update->unit_style) != "metal" || dispersion_cut_global_ > 0.0 ||
        use_external_field_ || use_fidelity_input_)
      error->all(FLERR, "mff/torch/kk native_periodic requires metal units and a short-range field-free model");
    if (!engine_loaded_) {
      const auto dev = torch::Device(torch::kCUDA, Kokkos::Cuda().cuda_device());
      try {
        mfftorch::MFFPeriodicHP::FeatureExchange exchange;
        if (native_layer_exchange_)
          exchange = [this](const torch::Tensor& values, bool adjoint) {
            return exchange_native_features(values, adjoint);
          };
        periodic_hp_ = std::make_unique<mfftorch::MFFPeriodicHP>(core_pt_path_, dev.str(), type2Z_, cut_global_,
            radial_lower_, degree_workspace_, native_model_kind_, native_head_, native_radial_mode_, native_radial_bank_,
            exchange, native_receiver_workspace_, native_channel_projection_,
            native_execution_profile_, native_capacity_schedule_, native_capacity_storage_,
            native_capacity_tile_atoms_, native_capacity_max_tile_atoms_);
        type2Z_cuda_ = torch::tensor(type2Z_, torch::kInt64).to(dev);
        engine_loaded_ = true;
      } catch (const std::exception &e) {
        error->one(FLERR, (std::string("Failed to prepare native periodic HPX: ") + e.what()).c_str());
      }
    }
    const int depth = periodic_hp_->message_depth();
    if (depth < 1 || (mp_depth_explicit_ && mp_depth_ != depth))
      error->all(FLERR, "mff/torch/kk depth disagrees with the native checkpoint");
    mp_depth_ = depth;
    native_multilayer_boundary_capable_ = periodic_hp_->multilayer_boundary_capable();
    if (!native_multilayer_boundary_capable_) native_multilayer_boundary_active_host_ = false;
    if (debug_bundle)
      std::fprintf(stderr, "[HPX_REVERSE_WIRE_CONFIG] rank=%d requested=%d selection=%s source=%s check=%d\n",
                   comm->me, static_cast<int>(native_reverse_packing_),
                   native_reverse_pack_selection_.c_str(), native_reverse_pack_source_.c_str(),
                   static_cast<int>(native_reverse_pack_check_));
    if (comm->nprocs > 1) {
      // This startup collective is unconditional for native MPI ranks,
      // including when packing is off. A mismatched launcher must fail
      // before any rank enters a different reverse-wire/debug sequence.
      const int protocol = (native_reverse_packing_ ? 1 : 0)
                           | (native_reverse_pack_check_ ? 2 : 0)
                           | (native_gpu_staging_ ? 4 : 0)
                           | (native_kokkos_staging_ ? 8 : 0)
                           | (native_layer_exchange_ ? 16 : 0)
                           | (std::getenv("MFF_CHECK_FEATURE_STAGING") ? 32 : 0)
                           | (std::getenv("MFF_CHECK_BOUNDARY_TRANSPORT") ? 64 : 0)
                           | (native_adjacency_requested_ ? 128 : 0)
                           | (native_host_pair_channel_requested_ ? 256 : 0)
                           | (native_forward_packing_ ? 512 : 0)
                           | (dynamic_cast<CommKokkos*>(comm) ? 1024 : 0)
                           | (force->pair == this ? 2048 : 0)
                           | (native_multilayer_boundary_capable_ ? 4096 : 0);
      const int maximum_width = periodic_hp_->max_feature_width();
      const int local_protocol[6] = {protocol, -protocol, depth, -depth, maximum_width, -maximum_width};
      int agreed_protocol[6];
      MPI_Allreduce(local_protocol, agreed_protocol, 6, MPI_INT, MPI_MIN, world);
      TORCH_CHECK(agreed_protocol[0] == -agreed_protocol[1]
                  && agreed_protocol[2] == -agreed_protocol[3]
                  && agreed_protocol[4] == -agreed_protocol[5],
                  "HPX reverse-wire flags/staging/boundary-audit/adjacency/depth must agree on every rank (including host-channel, forward packing and feature width)");
      if (native_multilayer_boundary_capable_) {
        const auto widths = periodic_hp_->feature_widths();
        TORCH_CHECK(widths.size() == static_cast<size_t>(depth-1)
                    && widths.size() <= static_cast<size_t>(std::numeric_limits<int>::max()/2),
                    "Invalid native multilayer exchange-width vector");
        std::vector<int> local_widths, agreed_widths(2*widths.size());
        local_widths.reserve(2*widths.size());
        for (int width : widths) {
          TORCH_CHECK(width > 0,"Invalid native multilayer exchange width");
          local_widths.push_back(width);
          local_widths.push_back(-width);
        }
        MPI_Allreduce(local_widths.data(),agreed_widths.data(),static_cast<int>(local_widths.size()),
                      MPI_INT,MPI_MIN,world);
        for (size_t index = 0; index < widths.size(); ++index)
          TORCH_CHECK(agreed_widths[2*index] == -agreed_widths[2*index+1],
                      "Native multilayer projected widths differ across MPI ranks");
      }
    }
    if (native_layer_exchange_) {
      comm_forward = periodic_hp_->max_feature_width();
      comm_reverse_off = comm_reverse = std::max(3, comm_forward);
      if (native_gpu_staging_ && !native_kokkos_staging_
          && (native_reverse_packing_ || native_reverse_pack_check_)) {
        TORCH_CHECK(comm_forward < std::numeric_limits<int>::max(),
                    "HPX reverse-wire width exceeds MPI int ABI");
        // CommBrick allocates buffers from this declared maximum in borders().
        // Passing width+1 to reverse_comm alone changes only the Irecv limit.
        comm_reverse_off = comm_reverse = std::max(3, comm_forward+1);
      }
    }
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
    // Deep active-host negotiation occurs after borders and its budget. Keep
    // shared GPU mirrors until a qualified dynamic re-budget API exists.
    native_host_pair_channel_.enabled = native_host_pair_channel_requested_ && native_layer_exchange_
        && depth == 2 && force->pair == this && dynamic_cast<CommKokkos*>(comm) != nullptr;
    native_host_pair_channel_.keep_shared_for_audit = std::getenv("MFF_CHECK_BOUNDARY_TRANSPORT")
        || std::getenv("MFF_CHECK_FEATURE_STAGING") || native_reverse_pack_check_;
    if (native_host_pair_channel_requested_ && !native_host_pair_channel_.enabled)
      std::fprintf(stderr,"[HPX_HOST_PAIR_CHANNEL_INACTIVE] rank=%d depth=%d native_layer_exchange=%d current_force_pair=%d comm_kokkos=%d shared_pair_widths_preserved=1\n",
          comm->me,depth,static_cast<int>(native_layer_exchange_),static_cast<int>(force->pair == this),
          static_cast<int>(dynamic_cast<CommKokkos*>(comm) != nullptr));
#endif
    periodic_neighbor_calls_ = -1;
    periodic_owned_ = -1;
  }
#endif

  fold_mode_ = (comm->nprocs == 1);
  if (fold_mode_) {
    if (atom->map_style == Atom::MAP_NONE)
      error->all(FLERR, "pair_style mff/torch/kk (single-rank) needs an atom map to fold periodic ghosts "
                        "to local atoms; add 'atom_modify map yes' (or array/hash) to your input.");
    neighbor->add_request(this, NeighConst::REQ_FULL);
  } else {
    bool layer_exchange = false;
#ifdef MFF_ENABLE_PERIODIC_HP
    layer_exchange = native_periodic_ && native_layer_exchange_;
#endif
    neighbor->add_request(this, layer_exchange ? NeighConst::REQ_FULL : NeighConst::REQ_FULL | NeighConst::REQ_GHOST);
    // Native plans keep the skin graph until the next neighbor rebuild.
    const double radius = cut_global_ + (native_periodic_ ? neighbor->skin : 0.0);
    const double halo = std::max(static_cast<double>(layer_exchange ? 1 : mp_depth_) * radius, request_cut_global_);
    if (comm->cutghostuser < halo) comm->cutghostuser = halo;
  }

  neighflag = lmp->kokkos->neighflag;
  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType, LMPHostType> && !std::is_same_v<DeviceType, LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
  if (neighflag == FULL) request->enable_full();

#ifdef MFF_ENABLE_PERIODIC_HP
  if (native_periodic_) {
    request->enable_full();
    return;
  }
#endif

  if (!engine_) engine_ = std::make_unique<mfftorch::MFFTorchEngine>();
  if (!engine_loaded_) {
    // Kokkos resolves MPI/launcher affinity. Use its actual device, since rank
    // modulo ngpus can disagree with SLURM_LOCALID or an explicit -k device.
    std::string dev = device_str_;
    if (dev == "cuda") {
      const int gpu_id=Kokkos::Cuda().cuda_device();
      dev = "cuda:" + std::to_string(gpu_id);
    }
    if(debug_bundle)std::fprintf(stderr,"[USER-MFFTORCH] rank=%d Kokkos device=%d Torch device=%s\n",
        comm->me,Kokkos::Cuda().cuda_device(),dev.c_str());
    try {
      if (!reciprocal_solver_) reciprocal_solver_ = std::make_unique<mfftorch::MFFReciprocalSolver>();
      if (!tree_fmm_solver_) tree_fmm_solver_ = std::make_unique<mfftorch::MFFTreeFmmSolver>();
      if (debug_bundle) std::fprintf(stderr, "[USER-MFFTORCH] kk init_style before load_core\n");
      engine_->load_core(core_pt_path_, dev);
      if (debug_bundle) std::fprintf(stderr, "[USER-MFFTORCH] kk init_style after load_core\n");
      if (reciprocal_solver_) {
        auto cfg = reciprocal_solver_->config();
        // Mirror the non-Kokkos PairMFFTorch reciprocal config so the GPU path decodes the packed
        // latent-multipole source correctly (source_channels/max_multipole_l) at the trained mesh.
        cfg.mesh_size = static_cast<int>(engine_->long_range_mesh_size());
        cfg.max_multipole_l = static_cast<int>(engine_->long_range_max_multipole_l());
        cfg.source_channels = static_cast<int>(engine_->reciprocal_source_channels());
        cfg.slab_padding_factor = static_cast<int>(engine_->reciprocal_source_slab_padding_factor());
        cfg.green_mode = (engine_->long_range_green_mode() == "learned_poisson")
                             ? mfftorch::ReciprocalGreenMode::LearnedPoisson
                             : mfftorch::ReciprocalGreenMode::Poisson;
        // Latent-multipole alignment with the in-model multipole_energy (screening + energy scale).
        cfg.full_ewald = engine_->long_range_mesh_fft_full_ewald();
        cfg.ewald_alpha_prefactor = engine_->long_range_ewald_alpha_prefactor();
        cfg.energy_scale = engine_->long_range_energy_scale();
        cfg.assignment = (engine_->long_range_assignment() == "pcs") ? 1 : 0;  // match in-model PME
        reciprocal_solver_->set_config(cfg);
      }
      if (tree_fmm_solver_) {
        mfftorch::TreeFmmConfig cfg;
        cfg.theta = engine_->long_range_theta();
        cfg.leaf_size = static_cast<int>(engine_->long_range_leaf_size());
        cfg.multipole_order = static_cast<int>(engine_->long_range_multipole_order());
        cfg.neutralize = engine_->long_range_neutralize();
        cfg.screening = engine_->long_range_screening();
        cfg.softening = engine_->long_range_softening();
        cfg.energy_scale = engine_->long_range_energy_scale();
        cfg.boundary = engine_->long_range_boundary();
        cfg.energy_partition = engine_->long_range_energy_partition();
        tree_fmm_solver_->set_config(cfg);
      }
      validate_external_field_configuration();
      if (debug_bundle) std::fprintf(stderr, "[USER-MFFTORCH] kk init_style after validate\n");
      engine_loaded_ = true;
    } catch (const std::exception &e) {
      error->all(FLERR, (std::string("Failed to load TorchScript core: ") + e.what()).c_str());
    }
  }

  if (!engine_->is_cuda() || (fold_mode_ && engine_->is_aoti_mode() &&
      engine_->aoti_takes_dispersion_edges() && dispersion_cut_global_ > 0.0))
    Pair::execution_space = Host;

  if (engine_->is_cuda()) {
    if (debug_bundle) std::fprintf(stderr, "[USER-MFFTORCH] kk init_style before initial warmup\n");
    auto t = torch::from_blob(type2Z_.data(), {(int64_t)type2Z_.size()},
                              torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU))
                 .clone();
    type2Z_cuda_ = t.to(engine_->device());

    engine_->warmup(32, 256);
    if (debug_bundle) std::fprintf(stderr, "[USER-MFFTORCH] kk init_style after initial warmup\n");
  }
}

#ifdef MFF_ENABLE_PERIODIC_HP
template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::reserve_native_device_stage(
    torch::Tensor& stage, int64_t count, torch::ScalarType dtype, const torch::Tensor& exemplar) {
  if (stage.defined() && stage.device() == exemplar.device() && stage.scalar_type() == dtype &&
      stage.numel() >= count) return;
  const int64_t quantum = dtype == torch::kFloat64 ? 65536 : 4096;
  const int64_t capacity = count ? ((count+quantum-1)/quantum)*quantum : 0;
  stage = torch::Tensor();
  stage = torch::empty({capacity}, exemplar.options().dtype(dtype));
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::record_native_forward_packet(int n, const int *indices) {
  if (!n) return;
  if (feature_forward_packet_ == static_cast<int>(feature_packets_.size())) {
    feature_packets_.emplace_back();
    feature_plan_valid_ = false;
  }
  auto& plan = feature_packets_[feature_forward_packet_++];
  if (plan.rows.size() != static_cast<size_t>(n) ||
      std::memcmp(plan.rows.data(), indices, static_cast<size_t>(n)*sizeof(int)) != 0) {
    plan.rows.assign(indices, indices+n);
    feature_plan_valid_ = false;
  }
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::finish_native_forward_plan(const torch::Tensor& features) {
  if (feature_packets_.size() != static_cast<size_t>(feature_forward_packet_)) {
    feature_packets_.resize(feature_forward_packet_);
    feature_plan_valid_ = false;
  }
  if (feature_plan_valid_) return;
  feature_reverse_wire_plans_.clear();
  const int total = static_cast<int>(features.size(0));
  feature_reverse_slots_.assign(total, -1);
  feature_reverse_rows_.clear();
  std::vector<int> packets_per_row(total, 0), last_packet(total, -1);
  int packet_index = 0;
  for (const auto& packet : feature_packets_) {
    for (int row : packet.rows) {
      TORCH_CHECK(row >= 0 && row < total, "Native HPX halo send row outside field");
      if (last_packet[row] != packet_index) {
        ++packets_per_row[row];
        last_packet[row] = packet_index;
      }
    }
    ++packet_index;
  }
  // Only relay ghosts and owners updated by several packets need persistent
  // FP64 partials. An owner touched by one packet is summed in FP64 registers
  // and cast once directly into the separate result. No value-based gating.
  for (int row = 0; row < total; ++row)
    if (packets_per_row[row] && (row >= atom->nlocal || packets_per_row[row] > 1)) {
      feature_reverse_slots_[row] = static_cast<int>(feature_reverse_rows_.size());
      feature_reverse_rows_.push_back(row);
    }
  const auto options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32);
  const auto upload = [&](torch::Tensor& dst, const std::vector<int>& values) {
    reserve_native_device_stage(dst, values.size(), torch::kInt32, features);
    if (!values.empty())
      dst.narrow(0, 0, values.size()).copy_(
          torch::from_blob(const_cast<int*>(values.data()), {static_cast<int64_t>(values.size())}, options));
  };
  upload(feature_reverse_map_, feature_reverse_slots_);
  upload(feature_reverse_nodes_, feature_reverse_rows_);
  // A row can occur repeatedly in a send list (periodic images/relays).
  // Preserve its original packet order; parallelize only distinct row/column
  // sums, never the additions contributing to the same FP64 scalar.
  for (auto& packet : feature_packets_) {
    std::vector<int> counts(total, 0), groups;
    for (int row : packet.rows) {
      if (counts[row]++ == 0) groups.push_back(row);
    }
    std::vector<int> pointer(groups.size()+1, 0), cursor(counts.size(), -1);
    for (size_t group = 0; group < groups.size(); ++group) {
      pointer[group+1] = pointer[group]+counts[groups[group]];
      cursor[groups[group]] = pointer[group];
    }
    std::vector<int> positions(packet.rows.size());
    for (size_t word = 0; word < packet.rows.size(); ++word)
      positions[cursor[packet.rows[word]]++] = static_cast<int>(word);
    std::vector<int> metadata;
    metadata.reserve(groups.size()+pointer.size()+positions.size());
    metadata.insert(metadata.end(), groups.begin(), groups.end());
    metadata.insert(metadata.end(), pointer.begin(), pointer.end());
    metadata.insert(metadata.end(), positions.begin(), positions.end());
    packet.groups = static_cast<int>(groups.size());
    upload(packet.metadata, metadata);
  }
  feature_plan_valid_ = true;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::initialize_native_reverse_device(const torch::Tensor& features) {
  const int width = feature_exchange_width_;
  const int64_t words = static_cast<int64_t>(feature_reverse_rows_.size())*width;
  reserve_native_device_stage(feature_reverse_values_, words, torch::kFloat64, features);
  const int *rows = feature_reverse_nodes_.data_ptr<int>();
  const float *source = features.data_ptr<float>();
  double *values = feature_reverse_values_.data_ptr<double>();
  Kokkos::parallel_for("mfftorch::init_native_reverse",
    Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(0, words), KOKKOS_LAMBDA(int64_t word) {
      values[word] = static_cast<double>(source[static_cast<int64_t>(rows[word/width])*width+word%width]);
    });
  feature_reverse_output_ = torch::empty_like(features);
  float *output = feature_reverse_output_.data_ptr<float>();
  const int owned = atom->nlocal;
  const int64_t full_words = features.numel();
  Kokkos::parallel_for("mfftorch::init_native_reverse_output",
    Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(0, full_words), KOKKOS_LAMBDA(int64_t word) {
      output[word] = word/width < owned ? source[word] : 0.0f;
    });
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::pack_native_reverse_values(int n, int first, double *packet) {
  const int width = feature_exchange_width_, words = n*width;
  const int *slots = feature_reverse_map_.data_ptr<int>();
  const float *source = feature_exchange_source_.data_ptr<float>();
  const double *values = feature_reverse_values_.data_ptr<double>();
  Kokkos::parallel_for("mfftorch::pack_native_reverse", words, KOKKOS_LAMBDA(int word) {
    const int row = first+word/width, slot = slots[row], column = word%width;
    packet[word] = slot < 0 ? static_cast<double>(source[static_cast<int64_t>(row)*width+column])
                           : values[static_cast<int64_t>(slot)*width+column];
  });
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::add_native_reverse_values(int n, const double *packet) {
  TORCH_CHECK(feature_reverse_packet_ > 0, "Unexpected native HPX reverse packet");
  const auto& plan = feature_packets_[--feature_reverse_packet_];
  TORCH_CHECK(plan.rows.size() == static_cast<size_t>(n), "Native HPX reverse packet order changed");
  const int width = feature_exchange_width_, groups = plan.groups;
  const int *rows = plan.metadata.template data_ptr<int>();
  const int *pointer = rows+groups, *positions = pointer+groups+1;
  const int *slots = feature_reverse_map_.data_ptr<int>();
  const float *source = feature_exchange_source_.data_ptr<float>();
  float *output = feature_reverse_output_.data_ptr<float>();
  double *values = feature_reverse_values_.data_ptr<double>();
  Kokkos::parallel_for("mfftorch::sum_native_reverse", groups*width, KOKKOS_LAMBDA(int word) {
    const int group = word/width, column = word%width;
    const int row = rows[group], slot = slots[row];
    const int64_t dst = static_cast<int64_t>(row)*width+column;
    double value = slot < 0 ? static_cast<double>(source[dst])
                           : values[static_cast<int64_t>(slot)*width+column];
    for (int index = pointer[group]; index < pointer[group+1]; ++index) {
      const double add = packet[static_cast<int64_t>(positions[index])*width+column];
#if defined(__CUDA_ARCH__)
      value = __dadd_rn(value, add);
#else
      value += add;
#endif
    }
    if (slot < 0) output[dst] = static_cast<float>(value);
    else values[static_cast<int64_t>(slot)*width+column] = value;
  });
}

template <class DeviceType>
const typename PairMFFTorchKokkos<DeviceType>::NativeReverseWirePlan&
PairMFFTorchKokkos<DeviceType>::native_reverse_wire_plan(int n, int first) {
  const int64_t rows = n, width = feature_exchange_width_;
  TORCH_CHECK(rows > 0 && first >= 0 && static_cast<int64_t>(first)+rows <= feature_plan_nodes_,
              "Invalid HPX reverse-wire row range");
  TORCH_CHECK(width > 0 && width < std::numeric_limits<int>::max()
              && rows <= std::numeric_limits<int>::max()/(width+1),
              "HPX reverse-wire packet exceeds MPI int ABI");
  for (const auto& plan : feature_reverse_wire_plans_)
    if (plan.first == first && plan.rows == rows && plan.width == width
        && plan.descriptors.device() == feature_exchange_source_.device()) return plan;
  std::vector<int64_t> descriptors(static_cast<size_t>(rows));
  int64_t payload = 0, pure_rows = 0;
  for (int64_t row = 0; row < rows; ++row) {
    const bool pure = feature_reverse_slots_[static_cast<size_t>(first+row)] < 0;
    pure_rows += pure ? 1 : 0;
    descriptors[static_cast<size_t>(row)] = static_cast<int64_t>(
        (static_cast<uint64_t>(payload)<<1) | static_cast<uint64_t>(pure));
    payload += pure ? (width/2+width%2) : width;
  }
  const int64_t count = rows+payload;
  TORCH_CHECK(count <= std::numeric_limits<int>::max(), "HPX reverse-wire count overflow");
  if (std::getenv("MFF_DEBUG_BUNDLE"))
    std::fprintf(stderr, "[HPX_REVERSE_WIRE_PLAN] rank=%d owned=%d first=%d rows=%lld width=%lld pure_rows=%lld partial_rows=%lld wire_words=%lld flat_words=%lld\n",
                 comm->me, atom->nlocal, first, static_cast<long long>(rows),
                 static_cast<long long>(width), static_cast<long long>(pure_rows),
                 static_cast<long long>(rows-pure_rows), static_cast<long long>(count),
                 static_cast<long long>(rows*width));
  NativeReverseWirePlan plan;
  plan.first = first;
  plan.rows = rows;
  plan.width = width;
  plan.count = count;
  plan.descriptors = torch::empty({rows}, feature_exchange_source_.options().dtype(torch::kInt64));
  plan.descriptors.copy_(torch::from_blob(descriptors.data(), {rows},
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64)), false);
  c10::cuda::getCurrentCUDAStream(feature_exchange_source_.device().index()).synchronize();
  feature_reverse_wire_plans_.push_back(std::move(plan));
  return feature_reverse_wire_plans_.back();
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_native_reverse_wire(int n, int first, double *buffer) {
  const auto& plan = native_reverse_wire_plan(n, first);
  const int64_t rows = n, width = feature_exchange_width_, paired = width/2+width%2;
  const int64_t count = plan.count, words = rows*width;
  const int64_t *descriptors = plan.descriptors.template data_ptr<int64_t>();
  const int *slots = feature_reverse_map_.data_ptr<int>();
  const float *source = feature_exchange_source_.data_ptr<float>();
  const double *partials = feature_reverse_values_.data_ptr<double>();
  reserve_native_device_stage(feature_device_packet_, count, torch::kFloat64, feature_exchange_source_);
  auto packet = feature_device_packet_.narrow(0, 0, count);
  double *wire = packet.data_ptr<double>();
  Kokkos::parallel_for("mfftorch::pack_native_reverse_wire",
    Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(0, words), KOKKOS_LAMBDA(int64_t word) {
      const int64_t row = word/width, column = word%width;
      const uint64_t descriptor = static_cast<uint64_t>(descriptors[row]);
      const int64_t offset = rows+static_cast<int64_t>(descriptor>>1);
      const bool pure = (descriptor & 1u) != 0;
      if (!column) wire[row] = reverse_wire_descriptor(descriptor);
      if (pure) {
        if (column < paired) {
          const int64_t start = (static_cast<int64_t>(first)+row)*width+2*column;
          wire[offset+column] = pack_feature_pair(source[start],
              2*column+1 < width ? source[start+1] : 0.0f);
        }
      } else {
        const int slot = slots[static_cast<int64_t>(first)+row];
        wire[offset+column] = partials[static_cast<int64_t>(slot)*width+column];
      }
    });
  Kokkos::fence();
  torch::from_blob(buffer, {count},
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64)).copy_(packet, false);
  return static_cast<int>(count);
}

template <class DeviceType>
int64_t PairMFFTorchKokkos<DeviceType>::native_reverse_wire_count(int n, const double *buffer) const {
  const int64_t rows = n, width = feature_exchange_width_, paired = width/2+width%2;
  TORCH_CHECK(rows > 0 && width > 0 && width < std::numeric_limits<int>::max()
              && rows <= std::numeric_limits<int>::max()/(width+1),
              "HPX reverse-wire receive capacity exceeds MPI int ABI");
  const int64_t maximum = rows*(width+1);
  // The header is raw bits. Derive the actual receive length from its last
  // descriptor, never from the full MPI receive capacity.
  const uint64_t last = reverse_wire_bits(buffer[rows-1]);
  const uint64_t last_offset = last>>1;
  const int64_t last_width = (last & 1u) ? paired : width;
  TORCH_CHECK(last_offset <= static_cast<uint64_t>(maximum-rows-last_width),
              "Invalid HPX reverse-wire last descriptor");
  const int64_t count = rows+static_cast<int64_t>(last_offset)+last_width;
  int64_t expected = 0;
  for (int64_t row = 0; row < rows; ++row) {
    const uint64_t descriptor = reverse_wire_bits(buffer[row]);
    TORCH_CHECK((descriptor>>1) == static_cast<uint64_t>(expected),
                "Invalid HPX reverse-wire descriptor offset");
    const int64_t row_width = (descriptor & 1u) ? paired : width;
    TORCH_CHECK(row_width <= count-rows-expected, "Invalid HPX reverse-wire payload length");
    expected += row_width;
  }
  TORCH_CHECK(rows+expected == count, "Invalid HPX reverse-wire final count");
  return count;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::add_native_reverse_wire_values(int n, const double *packet) {
  TORCH_CHECK(feature_reverse_packet_ > 0, "Unexpected native HPX reverse-wire packet");
  const auto& plan = feature_packets_[--feature_reverse_packet_];
  TORCH_CHECK(plan.rows.size() == static_cast<size_t>(n), "Native HPX reverse-wire packet order changed");
  const int64_t width = feature_exchange_width_, groups = plan.groups, header = n;
  const int *rows = plan.metadata.template data_ptr<int>();
  const int *pointer = rows+groups, *positions = pointer+groups+1;
  const int *slots = feature_reverse_map_.data_ptr<int>();
  const float *source = feature_exchange_source_.data_ptr<float>();
  float *output = feature_reverse_output_.data_ptr<float>();
  double *values = feature_reverse_values_.data_ptr<double>();
  Kokkos::parallel_for("mfftorch::sum_native_reverse_wire",
    Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(0, groups*width), KOKKOS_LAMBDA(int64_t word) {
      const int64_t group = word/width, column = word%width;
      const int row = rows[group], slot = slots[row];
      const int64_t dst = static_cast<int64_t>(row)*width+column;
      double value = slot < 0 ? static_cast<double>(source[dst])
                             : values[static_cast<int64_t>(slot)*width+column];
      // Preserve the exact original positions[] loop and FP64 addition order.
      for (int64_t index = pointer[group]; index < pointer[group+1]; ++index) {
        const int64_t position = positions[index];
        const uint64_t descriptor = reverse_wire_bits(packet[position]);
        const int64_t offset = header+static_cast<int64_t>(descriptor>>1);
        const double add = (descriptor & 1u)
            ? static_cast<double>(unpack_feature_pair(packet[offset+column/2], column%2 != 0))
            : packet[offset+column];
#if defined(__CUDA_ARCH__)
        value = __dadd_rn(value, add);
#else
        value += add;
#endif
      }
      if (slot < 0) output[dst] = static_cast<float>(value);
      else values[static_cast<int64_t>(slot)*width+column] = value;
    });
}

template <class DeviceType>
torch::Tensor PairMFFTorchKokkos<DeviceType>::finish_native_reverse_device(const torch::Tensor& features) {
  TORCH_CHECK(feature_reverse_packet_ == 0, "Missing native HPX reverse packets");
  auto result = feature_reverse_output_;
  const int width = feature_exchange_width_, owned = atom->nlocal;
  const int64_t words = static_cast<int64_t>(feature_reverse_rows_.size())*width;
  const int *rows = feature_reverse_nodes_.data_ptr<int>();
  const double *values = feature_reverse_values_.data_ptr<double>();
  float *target = result.data_ptr<float>();
  Kokkos::parallel_for("mfftorch::export_native_reverse",
    Kokkos::RangePolicy<Kokkos::IndexType<int64_t>>(0, words), KOKKOS_LAMBDA(int64_t word) {
      const int row = rows[word/width];
      if (row < owned) target[static_cast<int64_t>(row)*width+word%width] = static_cast<float>(values[word]);
    });
  Kokkos::fence();
  feature_reverse_output_ = torch::Tensor();
  return result;
}

#ifdef MFF_KOKKOS_PAIR_COMM
template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_forward_comm_kokkos(
    int n, DAT::tdual_int_1d list, DAT::tdual_double_1d& buffer, int, int*) {
  TORCH_CHECK(feature_forward_device_active_, "Unexpected native HPX device forward");
  if (!n) return 0;
  const int packet_width = native_forward_packet_width();
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width, "HPX forward packet exceeds MPI int ABI");
  const auto rows = list.template view<DeviceType>();
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
      Kokkos::subview(rows, Kokkos::pair<int,int>(0,n)));
  record_native_forward_packet(n, host.data());
  const float *source = feature_forward_field_.data_ptr<float>();
  double *packet = buffer.template view<DeviceType>().data();
  const int width = feature_exchange_width_;
  const bool packed = native_forward_packing_;
  Kokkos::parallel_for("mfftorch::pack_native_forward_kokkos", n*packet_width, KOKKOS_LAMBDA(int word) {
    const int row = word/packet_width, column = word%packet_width;
    const int64_t start = static_cast<int64_t>(rows(row))*width;
    packet[word] = packed ? pack_feature_pair(source[start+2*column],
        2*column+1 < width ? source[start+2*column+1] : 0.0f)
        : static_cast<double>(source[start+column]);
  });
  return n*packet_width;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_forward_comm_kokkos(int n, int first, DAT::tdual_double_1d& buffer) {
  TORCH_CHECK(feature_forward_device_active_, "Unexpected native HPX device forward import");
  if (!n) return;
  const int packet_width = native_forward_packet_width();
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width, "HPX forward packet exceeds MPI int ABI");
  const int width = feature_exchange_width_;
  const double *packet = buffer.template view<DeviceType>().data();
  float *target = feature_forward_field_.data_ptr<float>();
  const bool packed = native_forward_packing_;
  Kokkos::parallel_for("mfftorch::unpack_native_forward_kokkos", n*packet_width, KOKKOS_LAMBDA(int word) {
    const int row = word/packet_width, column = word%packet_width;
    const int64_t start = static_cast<int64_t>(first+row)*width;
    if (packed) {
      target[start+2*column] = unpack_feature_pair(packet[word], false);
      if (2*column+1 < width) target[start+2*column+1] = unpack_feature_pair(packet[word], true);
    } else target[start+column] = static_cast<float>(packet[word]);
  });
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_reverse_comm_kokkos(int n, int first, DAT::tdual_double_1d& buffer) {
  TORCH_CHECK(feature_reverse_device_active_, "Unexpected native HPX device reverse");
  TORCH_CHECK(!feature_reverse_wire_active_, "HPX reverse wire requires legacy host MPI callbacks");
  if (!n) return 0;
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/feature_exchange_width_, "HPX reverse packet exceeds MPI int ABI");
  pack_native_reverse_values(n, first, buffer.template view<DeviceType>().data());
  return n*feature_exchange_width_;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_reverse_comm_kokkos(
    int n, DAT::tdual_int_1d, DAT::tdual_double_1d& buffer) {
  TORCH_CHECK(feature_reverse_device_active_, "Unexpected native HPX device reverse import");
  TORCH_CHECK(!feature_reverse_wire_active_, "HPX reverse wire requires legacy host MPI callbacks");
  if (!n) return;
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/feature_exchange_width_, "HPX reverse packet exceeds MPI int ABI");
  // LAMMPS visits the exact reverse of the forward swap sequence. The cached
  // metadata came from those send lists and is checked for changes each forward.
  add_native_reverse_values(n, buffer.template view<DeviceType>().data());
}

#endif

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::reserve_native_host_stage(torch::Tensor& stage, int64_t count) {
  if (stage.defined() && stage.numel() >= count) return;
  auto options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
  if (feature_pinned_available_) {
    try {
      stage = torch::empty({count}, options.pinned_memory(true));
      return;
    } catch (const c10::Error&) {
      feature_pinned_available_ = false;
      std::fprintf(stderr, "[USER-MFFTORCH] pinned halo staging unavailable; using pageable host buffers\n");
    }
  }
  stage = torch::empty({count}, options);
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_native_forward_device(int n, int *indices, double *buffer) {
  const int width = feature_exchange_width_, packet_width = native_forward_packet_width();
  const int count = n*packet_width;
  reserve_native_device_stage(feature_device_indices_, n, torch::kInt32, feature_forward_field_);
  auto ids = feature_device_indices_.narrow(0, 0, n);
  ids.copy_(torch::from_blob(indices, {n}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32)));
  reserve_native_device_stage(feature_device_packet_, count, torch::kFloat64, feature_forward_field_);
  auto packet = feature_device_packet_.narrow(0, 0, count);
  const int *rows = ids.data_ptr<int>();
  const float *field = feature_forward_field_.data_ptr<float>();
  double *values = packet.data_ptr<double>();
  const bool packed = native_forward_packing_;
  Kokkos::parallel_for("mfftorch::pack_native_forward", count, KOKKOS_LAMBDA(int word) {
    const int row = word/packet_width, column = word%packet_width;
    const int64_t start = static_cast<int64_t>(rows[row])*width;
    values[word] = packed ? pack_feature_pair(field[start+2*column],
        2*column+1 < width ? field[start+2*column+1] : 0.0f)
        : static_cast<double>(field[start+column]);
  });
  Kokkos::fence();
  // Copy carriers as bytes through the existing LAMMPS double MPI ABI.
  torch::from_blob(buffer, {count}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64))
      .copy_(packet);
  return count;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_native_forward_device(int n, int first, double *buffer) {
  const int width = feature_exchange_width_, packet_width = native_forward_packet_width();
  const int count = n*packet_width;
  reserve_native_device_stage(feature_device_packet_, count, torch::kFloat64, feature_forward_field_);
  auto packet = feature_device_packet_.narrow(0, 0, count);
  packet.copy_(torch::from_blob(buffer, {count}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64)));
  const double *values = packet.data_ptr<double>();
  float *field = feature_forward_field_.data_ptr<float>();
  const bool packed = native_forward_packing_;
  Kokkos::parallel_for("mfftorch::unpack_native_forward", count, KOKKOS_LAMBDA(int word) {
    const int row = word/packet_width, column = word%packet_width;
    const int64_t start = static_cast<int64_t>(first+row)*width;
    if (packed) {
      field[start+2*column] = unpack_feature_pair(values[word], false);
      if (2*column+1 < width) field[start+2*column+1] = unpack_feature_pair(values[word], true);
    } else field[start+column] = static_cast<float>(values[word]);
  });
  Kokkos::fence();
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::stage_native_feature_rows(int n, const int *indices, int first) {
  // A later spatial swap can relay a ghost received by an earlier swap.
  // Keep that row in the host FP64 packet buffer; never overwrite or round
  // a partially accumulated reverse row by reloading its GPU primal.
  std::vector<int64_t> missing;
  missing.reserve(n);
  for (int row = 0; row < n; ++row) {
    const int index = indices ? indices[row] : first+row;
    TORCH_CHECK(index >= 0 && static_cast<size_t>(index) < feature_exchange_valid_.size(),
                "Native HPX halo row is outside the node field");
    if (!feature_exchange_valid_[index]) {
      missing.push_back(index);
      feature_exchange_valid_[index] = 1;
    }
  }
  if (missing.empty()) return;
  auto ids = torch::from_blob(missing.data(), {static_cast<int64_t>(missing.size())}, torch::kInt64)
                 .to(feature_exchange_source_.device());
  auto selected = feature_exchange_source_.index_select(0, ids);
  torch::Tensor host;
  if (native_gpu_staging_) {
    const int64_t count = static_cast<int64_t>(missing.size())*feature_exchange_width_;
    reserve_native_host_stage(feature_download_stage_, count);
    host = feature_download_stage_.narrow(0, 0, count).view(selected.sizes());
    // Synchronous DMA makes these pinned rows safe for immediate CPU reads
    // and makes buffer reuse safe across layers and spatial swaps.
    host.copy_(selected, false);
  } else {
    host = selected.to(torch::kCPU).contiguous();
  }
  const float *values = host.data_ptr<float>();
  for (size_t row = 0; row < missing.size(); ++row) {
    const size_t start = row*feature_exchange_width_;
    std::copy(values+start, values+start+feature_exchange_width_,
              feature_exchange_buffer_.begin()+static_cast<size_t>(missing[row])*feature_exchange_width_);
  }
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_forward_comm(int n, int *indices, double *buffer,
                                                      int, int*) {
  if (feature_boundary_query_active_) {
    if (native_multilayer_boundary_capable_) {
      TORCH_CHECK(n >= 0 && feature_boundary_total_send_rows_ <= std::numeric_limits<int64_t>::max()-n,
                  "Native multilayer send metadata overflows int64");
      feature_boundary_total_send_rows_ += n;
      if (n) {
        TORCH_CHECK(feature_boundary_send_packets_ < std::numeric_limits<int64_t>::max(),
                    "Native multilayer packet metadata overflows int64");
        ++feature_boundary_send_packets_;
      }
    }
    feature_boundary_packet_max_ = std::max(feature_boundary_packet_max_, n);
    for (int row = 0; row < n; ++row) {
      TORCH_CHECK(indices[row] >= 0 && static_cast<size_t>(indices[row]) < feature_boundary_seen_.size(),
                  "Native HPX boundary send row outside local domain");
      feature_boundary_seen_[indices[row]] |= 1u;
      buffer[row] = 0.0;
    }
    return n;
  }
  if (feature_boundary_exchange_active_) return pack_native_boundary_forward(n, indices, buffer);
  if (!feature_exchange_active_ || n == 0) return 0;
  const int packet_width = feature_forward_device_active_ ? native_forward_packet_width() : feature_exchange_width_;
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width,
              "HPX forward halo packet exceeds the MPI int count ABI");
  record_native_forward_packet(n, indices);
  if (feature_forward_device_active_) return pack_native_forward_device(n, indices, buffer);
  stage_native_feature_rows(n, indices);
  int offset = 0;
  for (int row = 0; row < n; ++row)
    for (int col = 0; col < feature_exchange_width_; ++col)
      buffer[offset++] = feature_exchange_buffer_[static_cast<size_t>(indices[row])*feature_exchange_width_+col];
  return offset;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_forward_comm(int n, int first, double *buffer) {
  if (feature_boundary_query_active_) {
    if (native_multilayer_boundary_capable_) {
      TORCH_CHECK(n >= 0 && feature_boundary_total_receive_rows_ <= std::numeric_limits<int64_t>::max()-n,
                  "Native multilayer receive metadata overflows int64");
      feature_boundary_total_receive_rows_ += n;
    }
    feature_boundary_packet_max_ = std::max(feature_boundary_packet_max_, n);
    TORCH_CHECK(first >= 0 && static_cast<size_t>(first)+n <= feature_boundary_seen_.size(),
                "Native HPX boundary receive rows outside local domain");
    for (int row = 0; row < n; ++row) feature_boundary_seen_[first+row] |= 2u;
    return;
  }
  if (feature_boundary_exchange_active_) {
    unpack_native_boundary_forward(n, first, buffer);
    return;
  }
  if (!feature_exchange_active_ || n == 0) return;
  feature_forward_receive_max_ = std::max(feature_forward_receive_max_, n);
  const int packet_width = feature_forward_device_active_ ? native_forward_packet_width() : feature_exchange_width_;
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width,
              "HPX forward halo packet exceeds the MPI int count ABI");
  if (feature_forward_device_active_) {
    unpack_native_forward_device(n, first, buffer);
    return;
  }
  std::copy(buffer, buffer+static_cast<size_t>(n)*feature_exchange_width_,
            feature_exchange_buffer_.begin()+static_cast<size_t>(first)*feature_exchange_width_);
  std::fill_n(feature_exchange_valid_.begin()+first, n, 1);
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_reverse_comm(int n, int first, double *buffer) {
  if (feature_boundary_exchange_active_) return pack_native_boundary_reverse(n, first, buffer);
  if (!feature_exchange_active_) return PairMFFTorch::pack_reverse_comm(n, first, buffer);
  if (n == 0) return 0;
  if (feature_reverse_device_active_ && feature_reverse_wire_active_)
    return pack_native_reverse_wire(n, first, buffer);
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/feature_exchange_width_,
              "HPX reverse halo packet exceeds the MPI int count ABI");
  if (feature_reverse_device_active_) {
    const int count = n*feature_exchange_width_;
    reserve_native_device_stage(feature_device_packet_, count, torch::kFloat64, feature_exchange_source_);
    auto packet = feature_device_packet_.narrow(0, 0, count);
    pack_native_reverse_values(n, first, packet.data_ptr<double>());
    Kokkos::fence();
    torch::from_blob(buffer, {count}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64)).copy_(packet);
    return count;
  }
  stage_native_feature_rows(n, nullptr, first);
  const size_t begin = static_cast<size_t>(first)*feature_exchange_width_;
  const int count = n*feature_exchange_width_;
  std::copy(feature_exchange_buffer_.begin()+begin, feature_exchange_buffer_.begin()+begin+count, buffer);
  return count;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_reverse_comm(int n, int *indices, double *buffer) {
  if (feature_boundary_exchange_active_) {
    unpack_native_boundary_reverse(n, indices, buffer);
    return;
  }
  if (!feature_exchange_active_) {
    PairMFFTorch::unpack_reverse_comm(n, indices, buffer);
    return;
  }
  if (n == 0) return;
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/feature_exchange_width_,
              "HPX reverse halo packet exceeds the MPI int count ABI");
  if (feature_reverse_device_active_) {
    TORCH_CHECK(feature_reverse_packet_ > 0, "Unexpected native HPX reverse packet");
    const auto& plan = feature_packets_[feature_reverse_packet_-1];
    TORCH_CHECK(plan.rows.size() == static_cast<size_t>(n) &&
                std::memcmp(plan.rows.data(), indices, static_cast<size_t>(n)*sizeof(int)) == 0,
                "Native HPX reverse send list changed after its forward");
    const int64_t count = feature_reverse_wire_active_
        ? native_reverse_wire_count(n, buffer) : static_cast<int64_t>(n)*feature_exchange_width_;
    reserve_native_device_stage(feature_device_packet_, count, torch::kFloat64, feature_exchange_source_);
    auto packet = feature_device_packet_.narrow(0, 0, count);
    packet.copy_(torch::from_blob(buffer, {count}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64)));
    if (feature_reverse_wire_active_) add_native_reverse_wire_values(n, packet.data_ptr<double>());
    else add_native_reverse_values(n, packet.data_ptr<double>());
    Kokkos::fence();
    return;
  }
  stage_native_feature_rows(n, indices);
  int offset = 0;
  for (int row = 0; row < n; ++row)
    for (int col = 0; col < feature_exchange_width_; ++col)
      feature_exchange_buffer_[static_cast<size_t>(indices[row])*feature_exchange_width_+col] += buffer[offset++];
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::retire_native_pair_packets(bool preserve_audit_plan) {
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  if (!native_host_pair_channel_.enabled) return;
  TORCH_CHECK(!feature_exchange_active_ && !feature_boundary_exchange_active_
              && !feature_boundary_query_active_,"Cannot retire an active HPX Pair packet");
  // A new native halo query marks a real topology boundary. None of the old
  // GPU packet plans describes the new send list; release them before the
  // capacity policy snapshots free VRAM. This does not release neural pages.
  Kokkos::fence();
  if (!preserve_audit_plan) {
    feature_device_packet_ = feature_device_indices_ = torch::Tensor();
    feature_reverse_map_ = feature_reverse_nodes_ = torch::Tensor();
    feature_reverse_values_ = feature_reverse_output_ = torch::Tensor();
    feature_reverse_wire_plans_.clear();
    feature_packets_.clear();
    feature_reverse_slots_.clear();
    feature_reverse_rows_.clear();
    feature_plan_valid_ = false;
    feature_plan_nodes_ = feature_plan_owned_ = -1;
  }
  auto *communication = dynamic_cast<CommKokkos*>(comm);
  TORCH_CHECK(communication,"HPX independent Host Pair channel requires CommKokkos");
  communication->hpx_retire_pair_device_scratch(this);
#else
  (void)preserve_audit_plan;
#endif
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::report_native_pair_buffers(const char *phase) {
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  if (!std::getenv("MFF_DEBUG_BUNDLE") || force->pair != this) return;
  auto *communication = dynamic_cast<CommKokkos*>(comm);
  if (!communication) {
    std::fprintf(stderr,"[HPX_HOST_PAIR_CHANNEL_INACTIVE] rank=%d phase=%s reason=non_kokkos_comm shared_pair_widths_preserved=1\n",
        comm->me,phase);
    return;
  }
  const auto stats = communication->hpx_host_pair_buffer_stats(this);
  std::fprintf(stderr,"[HPX_HOST_PAIR_CHANNEL] rank=%d phase=%s logical_forward=%d logical_reverse=%d pair_forward=%d pair_reverse=%d shared_forward=%d shared_reverse=%d generic_send_gpu_bytes=%llu generic_recv_gpu_bytes=%llu pair_send_gpu_bytes=%llu pair_recv_gpu_bytes=%llu host_send_bytes=%llu host_recv_bytes=%llu audit_reserved=%d enabled=%d pair_capacity_words=%d pair_send_has_data=%d pair_recv_has_data=%d\n",
      comm->me,phase,stats.logical_forward,stats.logical_reverse,comm_forward,
      std::max(comm_reverse,comm_reverse_off),stats.shared_forward,stats.shared_reverse,
      static_cast<unsigned long long>(stats.send_device_bytes),static_cast<unsigned long long>(stats.recv_device_bytes),
      static_cast<unsigned long long>(stats.pair_send_device_bytes),static_cast<unsigned long long>(stats.pair_recv_device_bytes),
      static_cast<unsigned long long>(stats.host_send_bytes),static_cast<unsigned long long>(stats.host_recv_bytes),
      native_host_pair_channel_.keep_shared_for_audit,native_host_pair_channel_.enabled,
      stats.pair_capacity_words,stats.pair_send_has_data,stats.pair_recv_has_data);
#else
  (void)phase;
#endif
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::admit_native_device_pair_growth(int packet_width) {
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  if (!(mp_depth_ == 2 || native_multilayer_boundary_active_host_)
      || !native_layer_exchange_ || !native_gpu_staging_ || !native_kokkos_staging_
      || Pair::execution_space != Device || force->pair != this) return;
  auto *communication = dynamic_cast<CommKokkos*>(comm);
  if (!communication) return;
  const auto buffers = communication->hpx_host_pair_buffer_stats(this);
  uint64_t words = 0;
  TORCH_CHECK(packet_width > 0 && buffers.pair_capacity_words >= 0
      && mfftorch::host_pair_product(buffers.packet_max,static_cast<uint64_t>(packet_width),words),
      "Invalid native Device Pair allocation request");
  if (words <= static_cast<uint64_t>(buffers.pair_capacity_words)) return;
  const auto reserve = mfftorch::device_pair_byte_budget(buffers.packet_max,packet_width,false,true,
      buffers.pair_capacity_words,buffers.pair_send_device_bytes,buffers.pair_recv_device_bytes);
  TORCH_CHECK(reserve.valid,"Invalid native Device Pair cached storage");
  TORCH_CHECK(reserve.index_fits,"HPX Device Pair packet exceeds MPI int ABI before allocation");
  const c10::cuda::CUDAGuard device_guard(type2Z_cuda_.device());
  size_t available = 0,total = 0;
  C10_CUDA_CHECK(cudaMemGetInfo(&available,&total));
  const uint64_t before = available;
  // Reuse the policy's minimum native/library margin. Kokkos cudaMalloc
  // cannot consume PyTorch's inactive cache until it is returned to CUDA.
  const uint64_t required = reserve.increment+(64u<<20);
  int64_t unused = 0;
  bool handoff = false;
  if (available < required) {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(type2Z_cuda_.get_device());
    unused = std::max<int64_t>(0,stats.reserved_bytes[0].current-stats.allocated_bytes[0].current);
    if (unused) {
      // Callers already completed their Torch producer. A self-swap or reverse
      // initialization may still have Kokkos consumers, so finish those too.
      Kokkos::fence();
      c10::cuda::CUDACachingAllocator::emptyCache();
      C10_CUDA_CHECK(cudaMemGetInfo(&available,&total));
      handoff = true;
    }
  }
  TORCH_CHECK(available >= required,"native capacity budget exhausted: Kokkos Device Pair grow requires ",
      required," driver bytes, has ",available," after inactive-cache handoff; cached_unused=",unused);
  if (std::getenv("MFF_DEBUG_BUNDLE"))
    std::fprintf(stderr,"[HPX_DEVICE_PAIR_GROWTH_ADMISSION] rank=%d width=%d rows=%llu capacity_words=%d snapshot_pair_bytes=%llu additional_peak_bytes=%llu driver_required=%llu driver_before=%llu driver_after=%llu inactive_cache_bytes=%lld handoff=%d\n",
        comm->me,packet_width,static_cast<unsigned long long>(buffers.packet_max),buffers.pair_capacity_words,
        static_cast<unsigned long long>(reserve.snapshot),static_cast<unsigned long long>(reserve.increment),
        static_cast<unsigned long long>(required),static_cast<unsigned long long>(before),
        static_cast<unsigned long long>(available),static_cast<long long>(unused),static_cast<int>(handoff));
#else
  (void)packet_width;
#endif
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::admit_native_transport_audit(int64_t nodes,int64_t width) {
  const bool deep = native_multilayer_boundary_capable_ && native_multilayer_boundary_active_host_;
  if (!(deep || (native_host_pair_channel_requested_ && mp_depth_ == 2))
      || !native_layer_exchange_ || force->pair != this) return;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  if (!deep && !native_host_pair_channel_.enabled) return;
#endif
  const c10::cuda::CUDAGuard device_guard(type2Z_cuda_.device());
  uint64_t field_words = 0, free_device = 0, total_device = 0, free_host = 0;
  int refused = nodes < 0 || width <= 0, configuration_error = 0, device_query_error = 0;
  cudaError_t query_status = cudaSuccess;
  mfftorch::HostPairAuditBytes bytes;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  configuration_error = !deep && (!native_host_pair_channel_.enabled || !native_host_pair_channel_.keep_shared_for_audit);
  if (!refused && !configuration_error) {
    auto *communication = dynamic_cast<CommKokkos*>(comm);
    if (!communication) refused = 1;
    const auto stats = communication ? communication->hpx_host_pair_buffer_stats(this) : HpxHostPairBufferStatsV1{};
    bytes = mfftorch::host_pair_audit_bytes(static_cast<uint64_t>(nodes),static_cast<uint64_t>(width),
        stats.packet_max,stats.send_rows,stats.receive_rows,stats.packets);
    // The deep milestone retains generic mirrors at their original logical
    // widths, with all physical and other-Comm-consumer demands unchanged.
    configuration_error |= deep
        ? stats.shared_forward < stats.logical_forward || stats.shared_reverse < stats.logical_reverse
        : !stats.audit_shared_ready;
    refused |= !bytes.valid || !mfftorch::host_pair_product(nodes,width,field_words)
        || field_words > (64u<<20);  // Original 256 MiB full-field audit cap.
    size_t available = 0,total = 0;
    query_status = cudaMemGetInfo(&available,&total);
    device_query_error = query_status != cudaSuccess;
    free_device = available;
    total_device = total;
    constexpr uint64_t headroom = 64u<<20;
    refused |= free_device <= headroom
        || bytes.device > free_device-headroom;
    refused |= !native_audit_host_remaining(comm->nprocs,free_host) || bytes.host > free_host;
  }
#else
  configuration_error = 1;
#endif
  const int local[3] = {refused,configuration_error,device_query_error};
  int agreed[3];
  // Debug audits only: every rank admits the complete reference allocation
  // before any rank constructs a full field or enters its MPI swap sequence.
  MPI_Allreduce(local,agreed,3,MPI_INT,MPI_MAX,world);
  TORCH_CHECK(!agreed[1],"HPX host Pair audit requires its startup shared-buffer reservation before reference allocation");
  TORCH_CHECK(!agreed[2],"HPX host Pair audit CUDA memory query failed before reference allocation: ",
              device_query_error ? cudaGetErrorString(query_status) : "another MPI rank failed its CUDA query");
  TORCH_CHECK(!agreed[0],"HPX host Pair audit resource admission exhausted before reference allocation");
  if (std::getenv("MFF_DEBUG_BUNDLE"))
    std::fprintf(stderr,"[HPX_HOST_PAIR_AUDIT_ADMISSION] rank=%d nodes=%lld width=%lld gpu_required=%llu gpu_free=%llu gpu_total=%llu host_required=%llu host_remaining=%llu admitted=1\n",
        comm->me,static_cast<long long>(nodes),static_cast<long long>(width),
        static_cast<unsigned long long>(bytes.device),static_cast<unsigned long long>(free_device),
        static_cast<unsigned long long>(total_device),static_cast<unsigned long long>(bytes.host),
        static_cast<unsigned long long>(free_host));
}

template <class DeviceType>
torch::Tensor PairMFFTorchKokkos<DeviceType>::query_native_boundary_rows() {
  const int total = atom->nlocal+atom->nghost;
  retire_native_pair_packets();
  feature_boundary_seen_.assign(static_cast<size_t>(total), 0);
  feature_boundary_packet_max_ = 0;
  feature_boundary_total_send_rows_ = feature_boundary_total_receive_rows_ = feature_boundary_send_packets_ = 0;
  // A one-word carrier discovers the exact native swap lists, including relay
  // ghosts and repeated periodic sends, without uploading feature storage.
  ScopedPairDeviceStaging transport(comm, false);
  const auto prior_execution_space = Pair::execution_space;
  Pair::execution_space = Host;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  ScopedHostPairValue<int> retire_packets(native_host_pair_channel_.retire_device_packets,1);
#endif
  feature_boundary_query_active_ = true;
  try {
    comm->forward_comm(this, 1);
  } catch (...) {
    feature_boundary_query_active_ = false;
    Pair::execution_space = prior_execution_space;
    throw;
  }
  feature_boundary_query_active_ = false;
  Pair::execution_space = prior_execution_space;
  report_native_pair_buffers("boundary-query");
  feature_boundary_rows_.clear();
  feature_boundary_send_rows_ = 0;
  feature_boundary_slots_.assign(static_cast<size_t>(total), -1);
  for (int row = 0; row < total; ++row) {
    if (!feature_boundary_seen_[row]) continue;
    if (feature_boundary_seen_[row] & 1u) ++feature_boundary_send_rows_;
    feature_boundary_slots_[row] = static_cast<int>(feature_boundary_rows_.size());
    feature_boundary_rows_.push_back(row);
  }
  const int64_t count = static_cast<int64_t>(feature_boundary_rows_.size());
  auto result = torch::empty({count}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64));
  if (count) std::copy(feature_boundary_rows_.begin(), feature_boundary_rows_.end(), result.data_ptr<int64_t>());
  return result;
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::native_boundary_slot(int row) const {
  TORCH_CHECK(row >= 0 && static_cast<size_t>(row) < feature_boundary_slots_.size(),
              "Native HPX boundary row outside prepared domain");
  const int slot = feature_boundary_slots_[row];
  TORCH_CHECK(slot >= 0, "Native HPX halo row missing from compact boundary plan");
  return slot;
}

template <class DeviceType>
double* PairMFFTorchKokkos<DeviceType>::native_boundary_partial(int slot) {
  int partial = feature_boundary_partial_slots_[slot];
  const size_t width = static_cast<size_t>(feature_exchange_width_);
  if (partial < 0) {
    partial = static_cast<int>(feature_boundary_partial_rows_.size());
    TORCH_CHECK(partial < feature_boundary_send_rows_,
                "Native HPX reverse target count exceeds the captured forward send rows");
    feature_boundary_partial_slots_[slot] = partial;
    feature_boundary_partial_rows_.push_back(slot);
    const size_t start = static_cast<size_t>(partial)*width;
    feature_boundary_partials_.resize(start+width);
    const float *source = feature_boundary_field_.data_ptr<float>()+static_cast<size_t>(slot)*width;
    std::copy(source, source+width, feature_boundary_partials_.data()+start);
  }
  return feature_boundary_partials_.data()+static_cast<size_t>(partial)*width;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::release_native_boundary_partials() {
  feature_boundary_partials_.clear();
  // Small packet banks can be reused across timesteps. A large domain must
  // return its FP64 scratch instead of retaining a previous graph's peak.
  constexpr size_t retained_words = (64u<<20)/sizeof(double);
  if (feature_boundary_partials_.capacity() > retained_words)
    std::vector<double>().swap(feature_boundary_partials_);
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_native_boundary_forward(int n, const int *indices, double *buffer) {
  const int width = feature_exchange_width_, packet_width = native_forward_packet_width();
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width,
              "HPX compact forward packet exceeds MPI int ABI");
  const float *field = feature_boundary_field_.data_ptr<float>();
  for (int row = 0; row < n; ++row) {
    const float *source = field+static_cast<int64_t>(native_boundary_slot(indices[row]))*width;
    for (int column = 0; column < packet_width; ++column)
      buffer[static_cast<int64_t>(row)*packet_width+column] = native_forward_packing_
          ? pack_feature_pair(source[2*column], 2*column+1 < width ? source[2*column+1] : 0.0f)
          : static_cast<double>(source[column]);
  }
  return n*packet_width;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_native_boundary_forward(int n, int first, const double *buffer) {
  const int width = feature_exchange_width_, packet_width = native_forward_packet_width();
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width,
              "HPX compact forward receive exceeds MPI int ABI");
  float *field = feature_boundary_field_.data_ptr<float>();
  for (int row = 0; row < n; ++row) {
    float *target = field+static_cast<int64_t>(native_boundary_slot(first+row))*width;
    const double *packet = buffer+static_cast<int64_t>(row)*packet_width;
    for (int column = 0; column < width; ++column)
      target[column] = native_forward_packing_
          ? unpack_feature_pair(packet[column/2], column%2 != 0) : static_cast<float>(packet[column]);
  }
}

template <class DeviceType>
int PairMFFTorchKokkos<DeviceType>::pack_native_boundary_reverse(int n, int first, double *buffer) {
  if (!n) return 0;
  const int64_t width = feature_exchange_width_, paired = width/2+width%2;
  const int64_t packet_width = width+(feature_boundary_reverse_wire_active_ ? 1 : 0);
  TORCH_CHECK(n <= std::numeric_limits<int>::max()/packet_width,
              "HPX compact reverse packet exceeds MPI int ABI");
  const float *field = feature_boundary_field_.data_ptr<float>();
  int64_t offset = feature_boundary_reverse_wire_active_ ? n : 0;
  for (int row = 0; row < n; ++row) {
    const int slot = native_boundary_slot(first+row), partial = feature_boundary_partial_slots_[slot];
    const bool pure = partial < 0;
    if (feature_boundary_reverse_wire_active_) {
      buffer[row] = reverse_wire_descriptor((static_cast<uint64_t>(offset-n)<<1) | static_cast<uint64_t>(pure));
      if (pure) {
        const float *source = field+static_cast<int64_t>(slot)*width;
        for (int64_t column = 0; column < paired; ++column)
          buffer[offset++] = pack_feature_pair(source[2*column],
              2*column+1 < width ? source[2*column+1] : 0.0f);
        continue;
      }
    }
    if (pure) {
      const float *source = field+static_cast<int64_t>(slot)*width;
      std::copy(source, source+width, buffer+offset);
    } else {
      const double *source = feature_boundary_partials_.data()+static_cast<int64_t>(partial)*width;
      std::copy(source, source+width, buffer+offset);
    }
    offset += width;
  }
  return static_cast<int>(offset);
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::unpack_native_boundary_reverse(int n, const int *indices,
                                                                  const double *buffer) {
  if (!n) return;
  const int64_t width = feature_exchange_width_;
  if (feature_boundary_reverse_wire_active_) native_reverse_wire_count(n, buffer);
  else TORCH_CHECK(n <= std::numeric_limits<int>::max()/width,
                   "HPX compact reverse receive exceeds MPI int ABI");
  // Native swaps arrive in their original reverse order. Repeated rows are
  // visited in the packet's original order, retaining FP64 until all swaps end.
  for (int row = 0; row < n; ++row) {
    const int slot = native_boundary_slot(indices[row]);
    double *target = native_boundary_partial(slot);
    const uint64_t descriptor = feature_boundary_reverse_wire_active_ ? reverse_wire_bits(buffer[row]) : 0;
    const bool packed = feature_boundary_reverse_wire_active_ && (descriptor & 1u);
    const int64_t offset = feature_boundary_reverse_wire_active_
        ? n+static_cast<int64_t>(descriptor>>1) : static_cast<int64_t>(row)*width;
    for (int64_t column = 0; column < width; ++column) {
      const double add = packed ? static_cast<double>(unpack_feature_pair(buffer[offset+column/2], column%2 != 0))
                                : buffer[offset+column];
      target[column] += add;
    }
  }
}

template <class DeviceType>
torch::Tensor PairMFFTorchKokkos<DeviceType>::exchange_native_boundary(const torch::Tensor& features,
                                                                     bool adjoint) {
  TORCH_CHECK(mp_depth_ == 2 || (native_multilayer_boundary_capable_ && native_multilayer_boundary_active_host_),
              "Native multilayer CPU boundary fields require active-host negotiation");
  TORCH_CHECK(features.device().is_cpu() && features.is_contiguous() && features.dim() == 2
              && features.scalar_type() == torch::kFloat32
              && features.size(0) == static_cast<int64_t>(feature_boundary_rows_.size())
              && feature_boundary_slots_.size() == static_cast<size_t>(atom->nlocal+atom->nghost)
              && features.size(1) > 0 && features.size(1) <= comm_forward,
              "Invalid native HPX compact host-boundary field");
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  // A live short-bond fallback can return to paging without a new halo query.
  // Its full GPU plans no longer serve the compact carrier. Audit forward
  // plans are retained until their independent reverse reference completes.
  if (!adjoint) retire_native_pair_packets(native_host_pair_channel_.keep_shared_for_audit != 0);
#endif
  feature_exchange_width_ = static_cast<int>(features.size(1));
  feature_boundary_field_ = features;
  feature_boundary_partial_slots_.assign(feature_boundary_rows_.size(), -1);
  feature_boundary_partial_rows_.clear();
  feature_boundary_partials_.clear();
  feature_boundary_exchange_active_ = true;
  // This path deliberately uses CPU callbacks and existing LAMMPS host packet
  // storage. Page transfers are the only device feature allocations.
  ScopedPairDeviceStaging transport(comm, false);
  const auto prior_execution_space = Pair::execution_space;
  Pair::execution_space = Host;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  ScopedHostPairValue<int> retire_packets(native_host_pair_channel_.retire_device_packets,1);
#endif
  feature_boundary_reverse_wire_active_ = false;
  try {
    if (adjoint) {
      const size_t width = static_cast<size_t>(feature_exchange_width_);
      TORCH_CHECK(static_cast<uint64_t>(feature_boundary_send_rows_)
                      <= static_cast<uint64_t>(feature_boundary_partials_.max_size()/width),
                  "Native HPX compact reverse scratch size overflows host allocation limits");
      const size_t words = static_cast<size_t>(feature_boundary_send_rows_)*width;
      if (words > feature_boundary_partials_.capacity()) {
        // No old+new full-bank overlap during vector growth. Only unique
        // forward send rows can receive reverse partials, including relays.
        std::vector<double>().swap(feature_boundary_partials_);
        feature_boundary_partials_.reserve(words);
      }
      if (std::getenv("MFF_DEBUG_BUNDLE"))
        std::fprintf(stderr, "[HPX_BOUNDARY_PARTIAL_RESERVE] rank=%d boundary_rows=%zu target_rows=%lld width=%d bytes=%llu retained_limit_bytes=%u\n",
                     comm->me, feature_boundary_rows_.size(),
                     static_cast<long long>(feature_boundary_send_rows_), feature_exchange_width_,
                     static_cast<unsigned long long>(words)*sizeof(double), 64u<<20);
      // init_style declares the extra reverse header word only for this
      // transport ABI. CLI host or Kokkos staging therefore keeps flat W.
      bool local = native_gpu_staging_ && !native_kokkos_staging_
                 && native_reverse_packing_ && dynamic_cast<CommBrick*>(comm) != nullptr
                 && feature_exchange_width_ < std::numeric_limits<int>::max()
                 && feature_boundary_packet_max_ <= std::numeric_limits<int>::max()/(feature_exchange_width_+1);
#if !defined(MFF_KOKKOS_COMM_LEGACY) && !defined(MFF_KOKKOS_COMM_CLASSIC)
      if (dynamic_cast<CommKokkos*>(comm) != nullptr) local = false;
#endif
      const int selected = local ? 1 : 0;
      int agreed = 0;
      MPI_Allreduce(&selected, &agreed, 1, MPI_INT, MPI_MIN, world);
      feature_boundary_reverse_wire_active_ = agreed != 0;
    }
    const int packet_width = adjoint
        ? feature_exchange_width_+(feature_boundary_reverse_wire_active_ ? 1 : 0) : native_forward_packet_width();
    const int overflow = feature_boundary_packet_max_ > std::numeric_limits<int>::max()/packet_width;
    int any_overflow = 0;
    MPI_Allreduce(&overflow, &any_overflow, 1, MPI_INT, MPI_MAX, world);
    TORCH_CHECK(!any_overflow, "HPX compact halo packet exceeds MPI int ABI before transport");
    if (adjoint) comm->reverse_comm(this, feature_exchange_width_+(feature_boundary_reverse_wire_active_ ? 1 : 0));
    else comm->forward_comm(this, native_forward_packet_width());
    if (adjoint) {
      float *target = features.data_ptr<float>();
      const int64_t width = feature_exchange_width_;
      for (size_t partial = 0; partial < feature_boundary_partial_rows_.size(); ++partial) {
        const int slot = feature_boundary_partial_rows_[partial];
        if (feature_boundary_rows_[slot] >= atom->nlocal) continue;
        const double *source = feature_boundary_partials_.data()+static_cast<int64_t>(partial)*width;
        std::copy(source, source+width, target+static_cast<int64_t>(slot)*width);
      }
      for (size_t slot = 0; slot < feature_boundary_rows_.size(); ++slot)
        if (feature_boundary_rows_[slot] >= atom->nlocal)
          std::fill_n(target+static_cast<int64_t>(slot)*width, width, 0.0f);
    }
  } catch (...) {
    Pair::execution_space = prior_execution_space;
    feature_boundary_exchange_active_ = feature_boundary_reverse_wire_active_ = false;
    feature_boundary_field_ = torch::Tensor();
    release_native_boundary_partials();
    throw;
  }
  Pair::execution_space = prior_execution_space;
  feature_boundary_exchange_active_ = feature_boundary_reverse_wire_active_ = false;
  feature_boundary_field_ = torch::Tensor();
  release_native_boundary_partials();
  report_native_pair_buffers(adjoint ? "boundary-reverse" : "boundary-forward");
  return features;
}

template <class DeviceType>
torch::Tensor PairMFFTorchKokkos<DeviceType>::exchange_native_features(const torch::Tensor& features,
                                                                     bool adjoint) {
  if (features.device().is_cpu() && features.scalar_type() == torch::kInt64) {
    TORCH_CHECK(!adjoint && features.dim() == 1 && features.is_contiguous()
                && features.numel() >= 1 && features.numel() <= 65,
                "Invalid native HPX capacity control request");
    const int64_t operation = features.data_ptr<int64_t>()[0];
    if (operation == -71004) {
      TORCH_CHECK(native_multilayer_boundary_capable_ && mp_depth_ >= 3 && features.numel() == 2,
                  "Native multilayer active-host control requires the new bridge handshake");
      const int64_t selected = features.data_ptr<int64_t>()[1];
      TORCH_CHECK(selected == 0 || selected == 1,"Invalid native multilayer active-host selection");
      const int64_t local[2] = {selected,-selected};
      int64_t agreed[2];
      MPI_Allreduce(local,agreed,2,MPI_INT64_T,MPI_MIN,world);
      TORCH_CHECK(agreed[0] == -agreed[1],"Native multilayer host/device selection differs across MPI ranks");
      native_multilayer_boundary_active_host_ = agreed[0] != 0;
      if (native_multilayer_boundary_active_host_) {
        TORCH_CHECK(!feature_exchange_active_ && !feature_boundary_exchange_active_ && !feature_boundary_query_active_,
                    "Cannot retire active native multilayer feature plans");
        const c10::cuda::CUDAGuard device_guard(type2Z_cuda_.device());
        Kokkos::fence();
        c10::cuda::getCurrentCUDAStream(type2Z_cuda_.get_device()).synchronize();
        feature_forward_field_ = feature_exchange_source_ = torch::Tensor();
        feature_device_packet_ = feature_device_indices_ = torch::Tensor();
        feature_reverse_map_ = feature_reverse_nodes_ = torch::Tensor();
        feature_reverse_values_ = feature_reverse_output_ = torch::Tensor();
        feature_reverse_wire_plans_.clear();
        feature_packets_.clear();
        feature_reverse_slots_.clear();
        feature_reverse_rows_.clear();
        feature_plan_valid_ = false;
        feature_plan_nodes_ = feature_plan_owned_ = -1;
      }
      // Do not claim independent deep buffers: all shared GPU mirrors retain
      // their old physical/other-consumer capacities, also after a device choice.
      std::fprintf(stderr,"[HPX_MULTILAYER_BOUNDARY_CONTROL] rank=%d active_host=%d host_pair_independent=0 shared_pair_widths_preserved=1 reason=dynamic_shared_rebudget_deferred\n",
                   comm->me,static_cast<int>(native_multilayer_boundary_active_host_));
      report_native_pair_buffers("multilayer-host-selection");
      return features.clone();
    }
    if (operation == -71005) {
      const int total = atom->nlocal+atom->nghost;
      TORCH_CHECK(native_multilayer_boundary_capable_ && mp_depth_ >= 3 && features.numel() == 1
                  && feature_boundary_slots_.size() == static_cast<size_t>(total),
                  "Native multilayer packet metadata requires a captured halo plan and the new bridge");
      auto result = torch::empty({3},torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64));
      auto *values = result.data_ptr<int64_t>();
      values[0] = feature_boundary_total_send_rows_;
      values[1] = feature_boundary_total_receive_rows_;
      values[2] = feature_boundary_send_packets_;
      return result;
    }
    if (operation == -71002) {
      TORCH_CHECK(features.numel() == 1, "Boundary-plan request has unexpected payload");
      return query_native_boundary_rows();
    }
    if (operation == -71003) {
      TORCH_CHECK(features.numel() == 1, "Boundary-statistics request has unexpected payload");
      const int64_t owned = atom->nlocal, total = owned+atom->nghost;
      TORCH_CHECK(feature_boundary_slots_.size() == static_cast<size_t>(total),
                  "Native HPX boundary statistics require a current captured halo plan");
      // Read-only admission metadata: largest native packet, unique forward
      // send rows (an upper bound on FP64 reverse partials), union rows, owned
      // rows, and total rows. No halo swap, feature allocation or reduction.
      auto result = torch::empty({10}, torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64));
      auto *statistics = result.data_ptr<int64_t>();
      statistics[0] = feature_boundary_packet_max_;
      statistics[1] = feature_boundary_send_rows_;
      statistics[2] = static_cast<int64_t>(feature_boundary_rows_.size());
      statistics[3] = owned;
      statistics[4] = total;
      // Only the configured Device Pair route can allocate these wide GPU
      // views after Python's free-memory snapshot. CPU compact carriers and
      // the default Torch-packet/Host dispatcher do not allocate them.
      const bool private_device = native_gpu_staging_ && native_kokkos_staging_
          && Pair::execution_space == Device && dynamic_cast<CommKokkos*>(comm) != nullptr;
      bool known = false;
      uint64_t capacity = 0,send_bytes = 0,recv_bytes = 0;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
      if (force->pair == this) {
        if (auto *communication = dynamic_cast<CommKokkos*>(comm)) {
          const auto buffers = communication->hpx_host_pair_buffer_stats(this);
          TORCH_CHECK(buffers.pair_capacity_words >= 0,"Invalid native Device Pair cache capacity");
          known = true;
          capacity = buffers.pair_capacity_words;
          send_bytes = buffers.pair_send_device_bytes;
          recv_bytes = buffers.pair_recv_device_bytes;
        }
      }
#endif
      const auto reserve = mfftorch::device_pair_byte_budget(feature_boundary_packet_max_,comm_forward,
          native_forward_packing_,known,capacity,send_bytes,recv_bytes);
      TORCH_CHECK(reserve.valid,"Invalid native Device Pair allocation metadata");
      statistics[5] = private_device ? 1 : 0;
      statistics[6] = known ? 1 : 0;
      statistics[7] = known ? static_cast<int64_t>(reserve.snapshot) : 0;
      statistics[8] = private_device ? static_cast<int64_t>(reserve.increment) : 0;
      statistics[9] = !private_device || reserve.index_fits ? 1 : 0;
      return result;
    }
    TORCH_CHECK(operation == -71001 && features.numel() >= 2,
                "Unknown native HPX capacity control operation");
    auto result = features.clone();
    MPI_Allreduce(features.data_ptr<int64_t>()+1, result.data_ptr<int64_t>()+1,
                  static_cast<int>(features.numel()-1), MPI_INT64_T, MPI_MAX, world);
    return result;
  }
  ScopedHostPairValue<bool> audit_admitted(native_transport_audit_admitted_);
  bool host_channel_active = false;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  host_channel_active = native_host_pair_channel_.enabled != 0;
  // Only feature callbacks carry this flag. The separate physical force3
  // return keeps private Device packets reusable across steady GPU steps.
  ScopedHostPairValue<int> host_feature_packets(native_host_pair_channel_.retire_device_packets,1);
#endif
  if ((host_channel_active || native_multilayer_boundary_active_host_) && !native_transport_audit_admitted_
      && (std::getenv("MFF_CHECK_BOUNDARY_TRANSPORT") || std::getenv("MFF_CHECK_FEATURE_STAGING")
          || native_reverse_pack_check_)) {
    TORCH_CHECK(features.dim() == 2,"Invalid HPX transport audit field rank");
    admit_native_transport_audit(static_cast<int64_t>(atom->nlocal)+atom->nghost,features.size(1));
    native_transport_audit_admitted_ = true;
  }
  if (features.device().is_cpu()) {
    if (!std::getenv("MFF_CHECK_BOUNDARY_TRANSPORT")) return exchange_native_boundary(features, adjoint);
    // An opt-in smoke audit compares the compact CPU transport with the
    // existing GPU transport at the bit level. Never create full fields in
    // normal execution or permit an audit to change a capacity endpoint.
    const int64_t total = static_cast<int64_t>(atom->nlocal)+atom->nghost;
    TORCH_CHECK(features.dim() == 2 && features.scalar_type() == torch::kFloat32
                && features.size(0) == static_cast<int64_t>(feature_boundary_rows_.size()),
                "Invalid compact boundary field in transport audit");
    const int64_t width = features.size(1);
    const int local_oversized = width <= 0 || total > (64LL<<20)/width;
    int any_oversized = 0;
    MPI_Allreduce(&local_oversized, &any_oversized, 1, MPI_INT, MPI_MAX, world);
    TORCH_CHECK(!any_oversized, "Boundary transport audit is limited to 256 MiB full fields per rank");
    auto rows = torch::empty({static_cast<int64_t>(feature_boundary_rows_.size())},
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64));
    if (!feature_boundary_rows_.empty())
      std::copy(feature_boundary_rows_.begin(), feature_boundary_rows_.end(), rows.data_ptr<int64_t>());
    const auto device = type2Z_cuda_.device();
    auto full = torch::zeros({total, width}, features.options().device(device));
    auto ids = rows.to(device);
    full.index_copy_(0, ids, features.to(device));
    auto baseline = [&] {
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
      ScopedHostPairValue<int> reference(native_host_pair_channel_.audit_reference_active,
                                          native_host_pair_channel_.enabled ? 1 : 0);
#endif
      return exchange_native_features(full, adjoint).index_select(0, ids).to(torch::kCPU);
    }();
    auto result = exchange_native_boundary(features, adjoint);
    const int same = torch::equal(baseline.view(torch::kInt32), result.view(torch::kInt32)) ? 1 : 0;
    int all_same = 0;
    MPI_Allreduce(&same, &all_same, 1, MPI_INT, MPI_MIN, world);
    TORCH_CHECK(all_same, "Native HPX compact CPU/GPU transport differs at the bit level");
    std::fprintf(stderr, "[HPX_BOUNDARY_TRANSPORT_CHECK] rank=%d reverse=%d width=%lld rows=%lld boundary=%zu bitwise_equal=1\n",
                 comm->me, static_cast<int>(adjoint), static_cast<long long>(width),
                 static_cast<long long>(total), feature_boundary_rows_.size());
    return result;
  }
  const int total = atom->nlocal+atom->nghost;
  TORCH_CHECK(features.dim() == 2 && features.size(0) == total && features.scalar_type() == torch::kFloat32 &&
              features.size(1) > 0 && features.size(1) <= comm_forward,
              "Invalid native HPX ghost feature shape or dtype");
  const int width = static_cast<int>(features.size(1));
  // LAMMPS uses signed-int counts per halo packet, not for the complete
  // local-plus-ghost field. Check each packet in pack/unpack callbacks.
  const c10::cuda::CUDAGuard guard(features.device());
  bool wire_eligible = false;
  if (adjoint && native_layer_exchange_ && (native_reverse_packing_ || native_reverse_pack_check_)) {
    bool local_eligible = native_gpu_staging_ && !native_kokkos_staging_
                          && dynamic_cast<CommBrick*>(comm) != nullptr
                          && feature_plan_valid_ && feature_plan_nodes_ == total;
#if !defined(MFF_KOKKOS_COMM_LEGACY) && !defined(MFF_KOKKOS_COMM_CLASSIC)
    // Older manual builds cannot select or verify CommKokkos's Pair dispatcher.
    // Retain their existing flat wire instead of assuming a host callback route.
    if (dynamic_cast<CommKokkos*>(comm) != nullptr) local_eligible = false;
#endif
    const int64_t packet_width = static_cast<int64_t>(width)+1;
    if (feature_forward_receive_max_ > std::numeric_limits<int>::max()/packet_width)
      local_eligible = false;
    for (const auto& plan : feature_packets_)
      if (plan.rows.size() > static_cast<uint64_t>(std::numeric_limits<int>::max()/packet_width))
        local_eligible = false;
    const int local[3] = {local_eligible ? 1 : 0, width, -width};
    int agreed[3];
    MPI_Allreduce(local, agreed, 3, MPI_INT, MPI_MIN, world);
    TORCH_CHECK(agreed[1] == -agreed[2], "HPX reverse feature width differs across ranks");
    wire_eligible = agreed[0] != 0;
  }
  if (native_reverse_pack_check_ && wire_eligible && !feature_reverse_wire_check_active_) {
    const bool selected = native_reverse_packing_;
    feature_reverse_wire_check_active_ = true;
    try {
      native_reverse_packing_ = false;
      auto baseline = [&] {
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
        ScopedHostPairValue<int> reference(native_host_pair_channel_.audit_reference_active,
                                            native_host_pair_channel_.enabled ? 1 : 0);
#endif
        return exchange_native_features(features, true);
      }();
      native_reverse_packing_ = true;
      auto packed = exchange_native_features(features, true);
      native_reverse_packing_ = selected;
      feature_reverse_wire_check_active_ = false;
      const int same = torch::equal(baseline.view(torch::kInt32), packed.view(torch::kInt32)) ? 1 : 0;
      int all_same;
      MPI_Allreduce(&same, &all_same, 1, MPI_INT, MPI_MIN, world);
      TORCH_CHECK(all_same, "Native HPX packed/unpacked reverse differs at the bit level");
      std::fprintf(stderr, "[HPX_REVERSE_WIRE_CHECK] rank=%d width=%d rows=%d owned=%d bitwise_equal=1\n",
                   comm->me, width, total, atom->nlocal);
      return selected ? packed : baseline;
    } catch (...) {
      native_reverse_packing_ = selected;
      feature_reverse_wire_check_active_ = false;
      throw;
    }
  }
  if (std::getenv("MFF_CHECK_FEATURE_STAGING") && !feature_staging_check_active_) {
    const bool selected = native_gpu_staging_;
    feature_staging_check_active_ = true;
    try {
      native_gpu_staging_ = true;
      auto staged = [&] {
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
        ScopedHostPairValue<int> reference(native_host_pair_channel_.audit_reference_active,
                                            native_host_pair_channel_.enabled ? 1 : 0);
#endif
        return exchange_native_features(features, adjoint);
      }();
      native_gpu_staging_ = false;
      auto host = exchange_native_features(features, adjoint);
      native_gpu_staging_ = selected;
      feature_staging_check_active_ = false;
      TORCH_CHECK(torch::equal(staged.view(torch::kInt32), host.view(torch::kInt32)),
                  "Native HPX staged/host feature exchange differs at the bit level");
      std::fprintf(stderr, "[HPX_FEATURE_STAGING_CHECK] rank=%d reverse=%d width=%d rows=%d bitwise_equal=1\n",
                   comm->me, static_cast<int>(adjoint), width, total);
      return selected ? staged : host;
    } catch (...) {
      native_gpu_staging_ = selected;
      feature_staging_check_active_ = false;
      throw;
    }
  }
  if (!adjoint) {
    feature_forward_packet_ = 0;
    feature_forward_receive_max_ = 0;
    if (feature_plan_nodes_ != total || feature_plan_owned_ != atom->nlocal) {
      feature_plan_nodes_ = total;
      feature_plan_owned_ = atom->nlocal;
      feature_plan_valid_ = false;
    }
  }
  ScopedPairDeviceStaging transport(comm, native_gpu_staging_ && native_kokkos_staging_ && Pair::execution_space == Device);
  if (!feature_transport_reported_ && std::getenv("MFF_DEBUG_BUNDLE")) {
    std::fprintf(stderr, "[HPX_PAIR_TRANSPORT] kokkos_device=%d mpi_cuda_aware=%d ordered_reverse_fp64=1 forward_packed=%d\n",
                 transport.communication && transport.device, lmp->kokkos->gpu_aware_flag,
                 native_gpu_staging_ && native_forward_packing_);
    feature_transport_reported_ = true;
  }
  if (!adjoint && native_gpu_staging_) {
    feature_exchange_width_ = width;
    feature_forward_field_ = features.clone();
    // The bridge can be entered from an autograd callback. Complete the
    // producing Torch stream before Kokkos accesses the shared device field.
    c10::cuda::getCurrentCUDAStream(features.device().index()).synchronize();
    feature_exchange_active_ = feature_forward_device_active_ = true;
    try {
      admit_native_device_pair_growth(native_forward_packet_width());
      comm->forward_comm(this, native_forward_packet_width());
      Kokkos::fence();
      finish_native_forward_plan(features);
    } catch (...) {
      feature_exchange_active_ = feature_forward_device_active_ = false;
      feature_forward_field_ = torch::Tensor();
      throw;
    }
    feature_exchange_active_ = feature_forward_device_active_ = false;
    auto result = feature_forward_field_;
    feature_forward_field_ = torch::Tensor();
    // Retain index plans, not packet storage, between model stages. Returning
    // these completed scratch allocations to PyTorch's cache lets the node and
    // message stages reuse them without a device free or empty_cache call.
    feature_device_packet_ = torch::Tensor();
    feature_device_indices_ = torch::Tensor();
    report_native_pair_buffers("feature-forward");
    return result;
  }
  if (adjoint && native_gpu_staging_ && feature_plan_valid_ && feature_plan_nodes_ == total) {
    feature_exchange_width_ = width;
    feature_exchange_source_ = features.detach().contiguous();
    c10::cuda::getCurrentCUDAStream(features.device().index()).synchronize();
    initialize_native_reverse_device(feature_exchange_source_);
    feature_reverse_packet_ = static_cast<int>(feature_packets_.size());
    feature_exchange_active_ = feature_reverse_device_active_ = true;
    feature_reverse_wire_active_ = native_reverse_packing_ && wire_eligible;
    TORCH_CHECK(!feature_reverse_wire_active_ || !(transport.communication && transport.device),
                "HPX reverse-wire consensus selected a Kokkos device callback");
    const unsigned int wire_report = feature_reverse_wire_active_ ? 2u : 1u;
    if (!(feature_reverse_wire_reported_ & wire_report) && (native_reverse_packing_ || native_reverse_pack_check_)
        && std::getenv("MFF_DEBUG_BUNDLE")) {
      std::fprintf(stderr, "[HPX_REVERSE_WIRE] rank=%d active=%d width=%d owned=%d ordered_reverse_fp64=1\n",
                   comm->me, feature_reverse_wire_active_, width, atom->nlocal);
      feature_reverse_wire_reported_ |= wire_report;
    }
    const int prior_reverse_device = reverse_comm_device;
    reverse_comm_device = 1;
    try {
      admit_native_device_pair_growth(width+(feature_reverse_wire_active_ ? 1 : 0));
      comm->reverse_comm(this, width+(feature_reverse_wire_active_ ? 1 : 0));
      auto result = finish_native_reverse_device(features);
      reverse_comm_device = prior_reverse_device;
      feature_exchange_active_ = feature_reverse_device_active_ = false;
      feature_reverse_wire_active_ = false;
      feature_exchange_source_ = torch::Tensor();
      feature_reverse_values_ = torch::Tensor();
      feature_device_packet_ = torch::Tensor();
      report_native_pair_buffers("feature-reverse");
      return result;
    } catch (...) {
      reverse_comm_device = prior_reverse_device;
      feature_exchange_active_ = feature_reverse_device_active_ = false;
      feature_reverse_wire_active_ = false;
      feature_exchange_source_ = torch::Tensor();
      feature_reverse_output_ = torch::Tensor();
      throw;
    }
  }
  // Stage only rows touched by halo packets. Interior features remain on
  // device. Host packets still accumulate reverse contributions in the
  // original FP64 order, with one final FP32 cast at their owner.
  const auto started = std::chrono::steady_clock::now();
  const size_t count = static_cast<size_t>(total)*width;
  feature_exchange_buffer_.resize(count);
  feature_exchange_valid_.assign(total, 0);
  feature_exchange_source_ = features.detach().contiguous();
  feature_exchange_width_ = width;
  feature_exchange_active_ = true;
  // The diagnostic/CLI host route retains the original ordered FP64 host
  // implementation even when the pair also implements device callbacks.
  const auto prior_execution_space = Pair::execution_space;
  Pair::execution_space = Host;
  try {
    if (adjoint) {
      comm->reverse_comm(this, width);
    } else {
      comm->forward_comm(this, width);
    }
    if (!adjoint) finish_native_forward_plan(features);
  } catch (...) {
    Pair::execution_space = prior_execution_space;
    feature_exchange_active_ = false;
    feature_exchange_source_ = torch::Tensor();
    throw;
  }
  Pair::execution_space = prior_execution_space;
  feature_exchange_active_ = false;
  auto result = features.clone();
  std::vector<int64_t> changed;
  const int begin = adjoint ? 0 : atom->nlocal;
  const int end = adjoint ? atom->nlocal : total;
  for (int row = begin; row < end; ++row)
    if (feature_exchange_valid_[row]) changed.push_back(row);
  if (!changed.empty()) {
    auto host_ids = torch::from_blob(changed.data(), {static_cast<int64_t>(changed.size())}, torch::kInt64);
    torch::Tensor host;
    if (native_gpu_staging_) {
      const int64_t words = static_cast<int64_t>(changed.size())*width;
      reserve_native_host_stage(feature_upload_stage_, words);
      host = feature_upload_stage_.narrow(0, 0, words).view({static_cast<int64_t>(changed.size()), width});
      float *destination = host.data_ptr<float>();
      for (size_t row = 0; row < changed.size(); ++row) {
        const double *source = feature_exchange_buffer_.data()+static_cast<size_t>(changed[row])*width;
        // One pass replaces a wide CPU double gather plus a separate cast.
        // The reverse packet sums above keep their original FP64 order.
        std::copy(source, source+width, destination+row*width);
      }
    } else {
      host = torch::from_blob(feature_exchange_buffer_.data(), {total, width}, torch::kFloat64)
                 .index_select(0, host_ids).to(torch::kFloat32);
    }
    result.index_copy_(0, host_ids.to(features.device()), host.to(features.device()));
  }
  if (adjoint) result.narrow(0, atom->nlocal, atom->nghost).zero_();
  feature_exchange_source_ = torch::Tensor();
  if (std::getenv("MFF_FEATURE_PROFILE")) {
    const double elapsed = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-started).count();
    std::fprintf(stderr, "[HPX_FEATURE_EXCHANGE] rank=%d reverse=%d width=%d rows=%d updated=%zu ms=%.6f\n",
                 comm->me, static_cast<int>(adjoint), width, total, changed.size(), elapsed);
  }
  report_native_pair_buffers(adjoint ? "legacy-host-reverse" : "legacy-host-forward");
  return result;
}

template <class DeviceType>
bool PairMFFTorchKokkos<DeviceType>::retire_native_adjacency() {
  if (!native_adjacency_requested_) return false;
  const char *rejection = nullptr;
  const bool automatic_storage = native_capacity_storage_.empty() || native_capacity_storage_ == "auto";
  // Empty evaluation precedes Python's current-domain update. Its previous
  // graph must not qualify default admission or auto storage after migration.
  const bool host_candidate = native_adjacency_host_candidate(native_adjacency_default_,
      native_capacity_storage_ == "host", automatic_storage, atom->nlocal);
  if (!native_layer_exchange_ || !(periodic_hp_->message_depth() == 2 || native_multilayer_boundary_capable_)
      || !host_candidate || !periodic_hp_->prefers_host_topology())
    rejection = "requires_native_d2_host_candidate";
  else if (!std::is_same_v<DeviceType, LMPDeviceType> || kernel_execution_space_ != Device
           || force->pair != this || atom->molecular != Atom::ATOMIC
           || force->bond || force->angle || force->dihedral || force->improper || force->kspace)
    rejection = "requires_standalone_atomic_device_force";
  else if (update->whichflag != 1 || !update->integrate_style
           || std::strcmp(update->integrate_style, "verlet/kk") != 0)
    rejection = "requires_verlet_kokkos_dynamics";
  else if (!list || neighbor->nlist != 1 || neighbor->lists[0] != list
           || list->requestor != this || !list->kokkos || list->execution_space != Device
           || list->occasional || list->copy || list->trim || list->kk2cpu
           || list->listcopy || list->listskip || list->listfull
           || list->history || list->respainner || list->respamiddle || list->respaouter
           || neighbor->style != Neighbor::BIN || neighbor->includegroup
           || list->inum != atom->nlocal || list->gnum != 0)
    rejection = "requires_exclusive_perpetual_full_device_list";
  if (rejection) {
    native_adjacency_retired_ = false;
    if (native_adjacency_rejection_ != rejection) {
      std::fprintf(stderr, "[HPX_NATIVE_ADJACENCY_ROUTE] rank=%d enabled=0 reason=%s\n", comm->me, rejection);
      native_adjacency_rejection_ = rejection;
    }
    return false;
  }
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  if (native_adjacency_retired_ && !k_list->d_neighbors.data()
      && !k_list->d_neighbors_transpose.data()) return true;
  c10::cuda::CUDAGuard guard(type2Z_cuda_.device().index());
  Kokkos::fence();
  c10::cuda::getCurrentCUDAStream(type2Z_cuda_.device().index()).synchronize();
  if ((k_list->d_neighbors.data() && k_list->d_neighbors.use_count() != 1)
      || (k_list->d_neighbors_transpose.data() && k_list->d_neighbors_transpose.use_count() != 1)) {
    native_adjacency_retired_ = false;
    if (native_adjacency_rejection_ != "nonexclusive_view_ownership")
      std::fprintf(stderr, "[HPX_NATIVE_ADJACENCY_ROUTE] rank=%d enabled=0 reason=nonexclusive_view_ownership primary_refs=%d transpose_refs=%d\n",
                   comm->me, k_list->d_neighbors.use_count(), k_list->d_neighbors_transpose.use_count());
    native_adjacency_rejection_ = "nonexclusive_view_ownership";
    return false;
  }
  // The exporter must already have returned: its local View copies would keep
  // these allocations alive.  Ordinary NPairKokkos retains no adjacency View
  // beyond build(); copied/trimmed/derived lists were excluded above.
  using AT = ArrayTypes<DeviceType>;
  const auto span_bytes = [](size_t span) -> int64_t {
    TORCH_CHECK(span <= static_cast<size_t>(std::numeric_limits<int64_t>::max()/sizeof(int)),
                "Native adjacency allocation span exceeds int64 bytes");
    return static_cast<int64_t>(span) * sizeof(int);
  };
  const int64_t primary = span_bytes(k_list->d_neighbors.span());
  const int64_t transpose = span_bytes(k_list->d_neighbors_transpose.span());
  TORCH_CHECK(primary <= std::numeric_limits<int64_t>::max()-transpose,
              "Native adjacency allocation spans exceed int64 bytes");
  native_adjacency_bytes_ = primary + transpose;
  if (!periodic_hp_->configure_native_adjacency_retirement(native_adjacency_bytes_, atom->nmax, comm->me)) {
    native_adjacency_retired_ = false;
    if (native_adjacency_rejection_ != "python_backend_scope")
      std::fprintf(stderr, "[HPX_NATIVE_ADJACENCY_ROUTE] rank=%d enabled=0 reason=python_backend_scope\n", comm->me);
    native_adjacency_rejection_ = "python_backend_scope";
    return false;
  }
  size_t before = 0, after = 0, device_bytes = 0;
  C10_CUDA_CHECK(cudaMemGetInfo(&before, &device_bytes));
  k_list->d_neighbors = typename AT::t_neighbors_2d();
  k_list->d_neighbors_transpose = typename AT::t_neighbors_2d_lr();
  C10_CUDA_CHECK(cudaMemGetInfo(&after, &device_bytes));
  native_adjacency_retired_ = true;
  native_adjacency_rejection_.clear();
  std::fprintf(stderr,
      "[HPX_NATIVE_ADJACENCY_RETIRED] rank=%d adjacency_bytes=%lld primary_bytes=%lld transpose_bytes=%lld "
      "native_rows=%d driver_free_before=%llu driver_free_after=%llu free_delta=%lld neighbor_epoch=%lld\n",
      comm->me, static_cast<long long>(native_adjacency_bytes_), static_cast<long long>(primary),
      static_cast<long long>(transpose), atom->nmax, static_cast<unsigned long long>(before),
      static_cast<unsigned long long>(after), static_cast<long long>(after)-static_cast<long long>(before),
      static_cast<long long>(neighbor->ncalls));
  return true;
}

template <class DeviceType>
int64_t PairMFFTorchKokkos<DeviceType>::set_periodic_topology() {
  if (!fold_mode_) return set_native_domain_topology();
  if (periodic_hp_->prefers_host_topology()) {
    // Retire the previous host graph before allocating its replacement. The
    // completed evaluation must no longer read its CPU or device tile views.
    Kokkos::fence();
    c10::cuda::getCurrentCUDAStream(periodic_numbers_.device().index()).synchronize();
    periodic_hp_->prepare_topology_rebuild();
  }
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  const auto ilist = k_list->d_ilist;
  const auto numneigh = k_list->d_numneigh;
  const auto neighbors = k_list->d_neighbors;
  const auto x = atomKK->k_x.template view<DeviceType>();
  const auto tag = atomKK->k_tag.template view<DeviceType>();
  const int owned = atom->nlocal;
  const int map_style = atom->map_style;
  auto map_array = atomKK->k_map_array;
  auto map_hash = atomKK->k_map_hash;
  if (map_style == Atom::MAP_ARRAY) map_array.template sync<DeviceType>();
  else map_hash.template sync<DeviceType>();

  const double lx = domain->xprd, ly = domain->yprd, lz = domain->zprd;
  const double xy = domain->xy, xz = domain->xz, yz = domain->yz;
  const auto half_bond = KOKKOS_LAMBDA(int receiver, int j, int &source, int &sx, int &sy, int &sz) {
    source = j;
    if (j >= owned) {
      source = AtomKokkos::map_kokkos<DeviceType>(tag(j), map_style, map_array, map_hash);
      if (source < 0 || source >= owned || tag(source) != tag(j)) {
        source = 0;
        while (source < owned && tag(source) != tag(j)) ++source;
        if (source == owned) Kokkos::abort("Native periodic HP could not find a periodic image owner");
      }
    }
    if (source > receiver) return false;
    // The neighbor ghost is already in the selected image. Use integer
    // lattice shifts for source-to-receiver vectors, including triclinic cells.
    const int iz = nearest_int_device((x(j, 2) - x(source, 2)) / lz);
    const int iy = nearest_int_device((x(j, 1) - x(source, 1) - iz * yz) / ly);
    const int ix = nearest_int_device((x(j, 0) - x(source, 0) - iy * xy - iz * xz) / lx);
    sx = -ix;
    sy = -iy;
    sz = -iz;
    return source < receiver || lexicographic_positive_shift(sx, sy, sz);
  };

  // Retain the skin list. The radial kernels mask bonds at the model cutoff
  // from their live distances, so a bond can enter or leave on any step.
  const int inum = list->inum;
  Kokkos::View<int64_t *, DeviceType> offsets("mfftorch::half_offsets", inum);
  int64_t bonds = 0;
  Kokkos::parallel_scan("mfftorch::count_half_bonds", inum,
      KOKKOS_LAMBDA(int ii, int64_t &count, bool final) {
        if (final) offsets(ii) = count;
        const int i = ilist(ii);
        for (int jj = 0; jj < numneigh(i); ++jj) {
          int src, sx, sy, sz;
          count += half_bond(i, neighbors(i, jj) & NEIGHMASK, src, sx, sy, sz);
        }
      }, bonds);

  const bool host_topology = periodic_hp_->select_periodic_host_topology(owned, bonds);
  torch::Tensor source, receiver, lattice;
  if (host_topology) {
    auto host_offsets = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), offsets);
    HostTopologyExporter exporter(bonds, periodic_numbers_.options());
    auto *src_data = exporter.source_stage_data();
    auto *dst_data = exporter.receiver_stage_data();
    auto *shift_data = exporter.lattice_stage_data();
    for (int64_t begin = 0; begin < bonds;) {
      const auto chunk = exporter.chunk(host_offsets.data(), inum, begin);
      const int64_t end = chunk.end;
      Kokkos::parallel_for("mfftorch::export_half_bonds",
          Kokkos::RangePolicy<typename DeviceType::execution_space>(chunk.first, chunk.last), KOKKOS_LAMBDA(int ii) {
        int64_t index = offsets(ii);
        const int i = ilist(ii);
        for (int jj = 0; jj < numneigh(i) && index < end; ++jj) {
          int src, sx, sy, sz;
          if (!half_bond(i, neighbors(i, jj) & NEIGHMASK, src, sx, sy, sz)) continue;
          if (index >= begin) {
            const int64_t local = index-begin;
            src_data[local] = src;
            dst_data[local] = i;
            shift_data[3*local] = sx;
            shift_data[3*local+1] = sy;
            shift_data[3*local+2] = sz;
          }
          ++index;
        }
      });
      exporter.download(begin, end);
      begin = end;
    }
    source = exporter.source;
    receiver = exporter.receiver;
    lattice = exporter.lattice;
  } else {
    source = torch::empty({bonds}, periodic_numbers_.options());
    receiver = torch::empty_like(source);
    lattice = torch::empty({bonds, 3}, source.options().dtype(torch::kInt32));
    auto *src_data = source.data_ptr<int64_t>();
    auto *dst_data = receiver.data_ptr<int64_t>();
    auto *shift_data = lattice.data_ptr<int32_t>();
    Kokkos::parallel_for("mfftorch::fill_half_bonds", inum, KOKKOS_LAMBDA(int ii) {
      int64_t index = offsets(ii);
      const int i = ilist(ii);
      for (int jj = 0; jj < numneigh(i); ++jj) {
        int src, sx, sy, sz;
        if (!half_bond(i, neighbors(i, jj) & NEIGHMASK, src, sx, sy, sz)) continue;
        src_data[index] = src;
        dst_data[index] = i;
        shift_data[3*index] = sx;
        shift_data[3*index+1] = sy;
        shift_data[3*index+2] = sz;
        ++index;
      }
    });
  }
  Kokkos::fence();
  if (host_topology) {
    offsets = Kokkos::View<int64_t *, DeviceType>();
    if (std::getenv("MFF_DEBUG_BUNDLE"))
      std::fprintf(stderr, "[HPX_TOPOLOGY_EXPORT] rank=%d mode=periodic storage=host half_bonds=%lld scratch_bonds=%lld\n",
                   comm->me, static_cast<long long>(bonds),
                   static_cast<long long>(std::min(bonds, HostTopologyExporter::max_chunk_bonds)));
  }
  periodic_hp_->set_topology(periodic_numbers_, source, receiver, lattice, owned);
  periodic_neighbor_calls_ = neighbor->ncalls;
  periodic_owned_ = owned;
  return bonds;
}

template <class DeviceType>
int64_t PairMFFTorchKokkos<DeviceType>::set_native_domain_topology() {
  const bool host_topology = periodic_hp_->prefers_host_topology();
  if (host_topology) {
    Kokkos::fence();
    c10::cuda::getCurrentCUDAStream(periodic_numbers_.device().index()).synchronize();
    periodic_hp_->prepare_topology_rebuild();
  }
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  const auto ilist = k_list->d_ilist;
  const auto numneigh = k_list->d_numneigh;
  const auto neighbors = k_list->d_neighbors;
  const int owned = atom->nlocal, total = owned + atom->nghost;
  const int inum = list->inum + (native_layer_exchange_ ? 0 : list->gnum);
  const int depth = native_layer_exchange_ ? 1 : mp_depth_;
  Kokkos::View<int *, DeviceType> level("mfftorch::native_domain_levels", total);
  Kokkos::parallel_for("mfftorch::init_native_domain", total, KOKKOS_LAMBDA(int i) {
    level(i) = i < owned ? 0 : depth;
  });
  for (int hop = 0; hop < depth - 1; ++hop) {
    Kokkos::parallel_for("mfftorch::expand_native_domain", inum, KOKKOS_LAMBDA(int ii) {
      const int i = ilist(ii);
      if (level(i) != hop) return;
      for (int jj = 0; jj < numneigh(i); ++jj) {
        const int j = neighbors(i, jj) & NEIGHMASK;
        Kokkos::atomic_min(&level(j), hop + 1);
      }
    });
    Kokkos::fence();
  }
  // Keep each required undirected pair once, including a source-only outer
  // halo node whose own incoming neighbor list is intentionally unnecessary.
  Kokkos::View<int64_t *, DeviceType> offsets("mfftorch::native_domain_offsets", inum);
  int64_t bonds = 0;
  Kokkos::parallel_scan("mfftorch::count_native_domain", inum,
      KOKKOS_LAMBDA(int ii, int64_t &count, bool final) {
    if (final) offsets(ii) = count;
    const int i = ilist(ii);
    if (level(i) >= depth) return;
    for (int jj = 0; jj < numneigh(i); ++jj) {
      const int j = neighbors(i, jj) & NEIGHMASK;
      if (i < j || (i != j && level(j) >= depth)) ++count;
    }
  }, bonds);
  torch::Tensor source, receiver, lattice;
  if (host_topology) {
    auto host_offsets = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), offsets);
    HostTopologyExporter exporter(bonds, periodic_numbers_.options());
    auto *src = exporter.source_stage_data(), *dst = exporter.receiver_stage_data();
    auto *shift = exporter.lattice_stage_data();
    for (int64_t begin = 0; begin < bonds;) {
      const auto chunk = exporter.chunk(host_offsets.data(), inum, begin);
      const int64_t end = chunk.end;
      Kokkos::parallel_for("mfftorch::export_native_domain",
          Kokkos::RangePolicy<typename DeviceType::execution_space>(chunk.first, chunk.last), KOKKOS_LAMBDA(int ii) {
        const int i = ilist(ii);
        if (level(i) >= depth) return;
        int64_t index = offsets(ii);
        for (int jj = 0; jj < numneigh(i) && index < end; ++jj) {
          const int j = neighbors(i, jj) & NEIGHMASK;
          if (!(i < j || (i != j && level(j) >= depth))) continue;
          if (index >= begin) {
            const int64_t local = index-begin;
            src[local] = i < j ? i : j;
            dst[local] = i < j ? j : i;
            shift[3*local] = shift[3*local+1] = shift[3*local+2] = 0;
          }
          ++index;
        }
      });
      exporter.download(begin, end);
      begin = end;
    }
    source = std::move(exporter.source);
    receiver = std::move(exporter.receiver);
    lattice = std::move(exporter.lattice);
    offsets = Kokkos::View<int64_t *, DeviceType>();
    level = Kokkos::View<int *, DeviceType>();
    if (std::getenv("MFF_DEBUG_BUNDLE"))
      std::fprintf(stderr, "[HPX_TOPOLOGY_EXPORT] rank=%d mode=domain storage=host half_bonds=%lld scratch_bonds=%lld\n",
                   comm->me, static_cast<long long>(bonds),
                   static_cast<long long>(std::min(bonds, HostTopologyExporter::max_chunk_bonds)));
  } else {
    source = torch::empty({bonds}, periodic_numbers_.options());
    receiver = torch::empty_like(source);
    lattice = torch::zeros({bonds, 3}, source.options().dtype(torch::kInt32));
    auto *src = source.data_ptr<int64_t>(), *dst = receiver.data_ptr<int64_t>();
    Kokkos::parallel_for("mfftorch::fill_native_domain", inum, KOKKOS_LAMBDA(int ii) {
      const int i = ilist(ii);
      if (level(i) >= depth) return;
      int64_t index = offsets(ii);
      for (int jj = 0; jj < numneigh(i); ++jj) {
        const int j = neighbors(i, jj) & NEIGHMASK;
        if (!(i < j || (i != j && level(j) >= depth))) continue;
        src[index] = i < j ? i : j;
        dst[index++] = i < j ? j : i;
      }
    });
  }
  Kokkos::fence();
  periodic_hp_->set_topology(periodic_numbers_, source, receiver, lattice, owned);
  periodic_neighbor_calls_ = neighbor->ncalls;
  periodic_owned_ = owned;
  return bonds;
}

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::compute_native_periodic(int eflag, int vflag) {
  if (!engine_loaded_) init_style();
  no_virial_fdotr_compute = 1;
  ev_init(eflag, vflag);
  if (vflag_atom || physical_cache_requested_)
    error->all(FLERR, "mff/torch/kk native_periodic provides global virial and per-atom energy");
  const int owned = atom->nlocal;
  const int total = fold_mode_ ? owned : owned + atom->nghost;
  const auto retire_position_buffer = [this](const char *phase) {
    const int fields = periodic_positions_.defined() ? 1 : 0;
    const int64_t rows = fields ? periodic_positions_.size(0) : 0;
    const auto bytes = fields ? periodic_positions_.storage().nbytes() : 0;
    // Native x remains authoritative. All users of this force call have
    // completed, so its FP64 input copy need not coexist with restored adjacency.
    periodic_positions_ = torch::Tensor();
    const char *trace = std::getenv("HPX_CAPACITY_BUILD_TRACE");
    if (std::getenv("MFF_DEBUG_BUNDLE") || (trace && std::strcmp(trace, "1") == 0))
      std::fprintf(stderr,
          "[HPX_NATIVE_POSITION_BUFFER_RETIRED] rank=%d phase=%s fields=%d rows=%lld storage_bytes=%llu\n",
          comm->me, phase, fields, static_cast<long long>(rows),
          static_cast<unsigned long long>(bytes));
  };
  if (!owned) {
    try {
      if (native_adjacency_requested_) retire_native_adjacency();
      if (native_layer_exchange_) periodic_hp_->evaluate_empty(total);
      if (!fold_mode_) reverse_ghost_contributions(torch::Tensor(), total, false);
      if (native_adjacency_retired_) {
        const auto dev = type2Z_cuda_.device();
        c10::cuda::CUDAGuard device_guard(dev.index());
        Kokkos::fence();
        if (periodic_positions_.defined())
          c10::cuda::getDefaultCUDAStream(dev.index()).synchronize();
        retire_position_buffer("empty");
        periodic_hp_->finish_native_adjacency_retirement();
      }
    } catch (const std::exception &e) {
      error->one(FLERR, (std::string("Native HPX empty-rank exchange failed: ") + e.what()).c_str());
    }
    return;
  }

  const auto dev = type2Z_cuda_.device();
  c10::cuda::CUDAGuard device_guard(dev.index());
  c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getDefaultCUDAStream(dev.index()));
  atomKK->sync(kernel_execution_space_, X_MASK | F_MASK | TYPE_MASK | TAG_MASK);
  const auto x = atomKK->k_x.template view<DeviceType>();
  const auto f = atomKK->k_f.template view<DeviceType>();
  const auto type = atomKK->k_type.template view<DeviceType>();

  // Keep topology invalidation independent of the disposable coordinate copy.
  // Otherwise a steady step would try to re-export already-retired adjacency.
  const bool new_count = !periodic_numbers_.defined() || periodic_numbers_.size(0) != total;
  if (!periodic_positions_.defined() || periodic_positions_.size(0) != total) {
    periodic_positions_ = torch::empty({total, 3}, type2Z_cuda_.options().dtype(torch::kFloat64));
  }
  if (new_count) {
    periodic_numbers_ = torch::empty({total}, type2Z_cuda_.options());
  }
  auto *position_data = periodic_positions_.data_ptr<double>();
  auto *number_data = periodic_numbers_.data_ptr<int64_t>();
  const auto *number_lookup = type2Z_cuda_.data_ptr<int64_t>();
  Kokkos::parallel_for("mfftorch::periodic_inputs", total, KOKKOS_LAMBDA(int i) {
    for (int k = 0; k < 3; ++k) position_data[3*i+k] = x(i, k);
    number_data[i] = number_lookup[type(i)];
  });
  Kokkos::fence();
  const std::array<double, 9> cell_values = {domain->xprd, 0., 0., domain->xy, domain->yprd, 0.,
                                              domain->xz, domain->yz, domain->zprd};
  if (!periodic_cell_.defined() || cell_values != periodic_cell_values_) {
    periodic_cell_values_ = cell_values;
    periodic_cell_ = torch::from_blob(periodic_cell_values_.data(), {1, 3, 3}, torch::kFloat64).to(dev);
  }

  try {
    int64_t bonds = -1;
    if (new_count || periodic_owned_ != owned || periodic_neighbor_calls_ != neighbor->ncalls) {
      if (native_adjacency_retired_) {
        const auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
        TORCH_CHECK(k_list->d_neighbors.data(),
                    "Retired native adjacency cannot be exported before a real neighbor rebuild");
      }
      bonds = set_periodic_topology();
      // Local exporter Views have now been destroyed.  Default/unsupported
      // paths retain the native list exactly as before.
      if (native_adjacency_requested_) retire_native_adjacency();
    }
    auto result = periodic_hp_->evaluate(periodic_positions_, periodic_cell_, periodic_numbers_,
                                        eflag_global, eflag_atom, vflag_global);
    if (bonds >= 0 && std::getenv("MFF_DEBUG_BUNDLE"))
      std::fprintf(stderr, "[USER-MFFTORCH] native_periodic rank=%d owned=%d total=%d depth=%d mpi_mode=%s mpi_staging=%s half_bonds=%lld explicit_adjoint=%d\n",
                   comm->me, owned, total, mp_depth_, native_mpi_mode_.c_str(),
                   native_gpu_staging_ ? "gpu" : "host",
                   static_cast<long long>(bonds), static_cast<int>(result.explicit_adjoint));
    if (eflag_global) eng_vdwl += result.energy;
    if (eflag_atom) {
      auto atomic = result.atomic_energy.to(torch::kCPU).contiguous();
      const auto *data = atomic.data_ptr<double>();
      for (int i = 0; i < owned; ++i) eatom[i] += data[i];
    }
    if (vflag_global) {
      auto stress = result.stress.to(torch::kCPU, torch::kFloat64).contiguous();
      const auto *data = stress.data_ptr<double>();
      const double volume = domain->xprd * domain->yprd * domain->zprd;
      const int components[] = {0, 4, 8, 1, 2, 5};
      for (int k = 0; k < 6; ++k) virial[k] -= volume * data[components[k]];
    }
    const auto *forces = result.forces.data_ptr<float>();
    Kokkos::parallel_for("mfftorch::periodic_forces", owned, KOKKOS_LAMBDA(int i) {
      for (int k = 0; k < 3; ++k) f(i, k) += forces[3*i+k];
    });
    Kokkos::fence();
    if (!fold_mode_) {
      reverse_ghost_contributions(result.forces, total, false);
      auto received = torch::from_blob(reverse_force_buffer_.data(), {owned, 3}, torch::kFloat64)
                          .to(dev).contiguous();
      const auto *returned = received.data_ptr<double>();
      Kokkos::parallel_for("mfftorch::native_returned_forces", owned, KOKKOS_LAMBDA(int i) {
        for (int k = 0; k < 3; ++k) f(i, k) += returned[3*i+k];
      });
      Kokkos::fence();
    }
    atomKK->modified(kernel_execution_space_, F_MASK);
    if (native_adjacency_retired_) {
      // All result consumers, including returned ghost forces, have completed.
      // Drop their Torch ownership before the final page/cache handoff, so the
      // next exchange/sort/borders/build can reclaim the real adjacency span.
      Kokkos::fence();
      c10::cuda::getCurrentCUDAStream(dev.index()).synchronize();
      result = {};
      retire_position_buffer("owned");
      periodic_hp_->finish_native_adjacency_retirement();
    }
  } catch (const std::exception &e) {
    // Allocation or kernel failures can be rank-local while peers are inside
    // feature communication. Error::all starts a barrier, so abort this world
    // without a collective and preserve the originating exception message.
    error->one(FLERR, (std::string("Native periodic HP evaluation failed: ") + e.what()).c_str());
  }
}
#endif

template <class DeviceType>
void PairMFFTorchKokkos<DeviceType>::compute(int eflag_in, int vflag_in) {
#ifdef MFF_ENABLE_PERIODIC_HP
  if (native_periodic_) {
    compute_native_periodic(eflag_in, vflag_in);
    return;
  }
#endif
  const bool debug_kk_timings = []() {
    const char* env = std::getenv("MFF_DEBUG_KK_TIMINGS");
    return env && env[0] != '\0' && env[0] != '0';
  }();
  const auto t_total_start = std::chrono::steady_clock::now();
  auto t_last = t_total_start;
  double edge_count_ms = 0.0;
  double offset_scan_ms = 0.0;
  double fill_ms = 0.0;
  double prepare_ms = 0.0;
  double compute_ms = 0.0;
  double reciprocal_ms = 0.0;
  double force_ms = 0.0;
  double atom_output_ms = 0.0;
  double virial_ms = 0.0;
  auto finish_segment = [&](double& bucket) {
    if (!debug_kk_timings) return;
    Kokkos::fence();
    const auto now = std::chrono::steady_clock::now();
    bucket += std::chrono::duration<double, std::milli>(now - t_last).count();
    t_last = now;
  };

	  if (!engine_loaded_) init_style();
	  if (!engine_ || !engine_->is_cuda()) {
	    atomKK->sync(Host, ALL_MASK);
	    PairMFFTorch::compute(eflag_in, vflag_in);
	    atomKK->modified(Host, F_MASK);
	    atomKK->sync(Pair::execution_space, F_MASK);
	    return;
	  }

	  int eflag = eflag_in;
  int vflag = vflag_in;

  if (neighflag == FULL) no_virial_fdotr_compute = 1;
  // Use default allocation behavior so eatom/vatom are available when
  // computes like pe/atom or stress/atom request per-atom quantities.
  ev_init(eflag, vflag);
  reset_physical_outputs();

  const bool fold = fold_mode_;
  atomKK->sync(kernel_execution_space_, X_MASK | F_MASK | TYPE_MASK | (fold ? TAG_MASK : 0));
  const int map_style = atom->map_style;
  auto k_map_array = atomKK->k_map_array;
  auto k_map_hash = atomKK->k_map_hash;
  if (fold) {
    if (map_style == Atom::MAP_ARRAY) {
      k_map_array.template sync<DeviceType>();
    } else if (map_style == Atom::MAP_HASH) {
      k_map_hash.template sync<DeviceType>();
    }
  }

  auto x = atomKK->k_x.template view<DeviceType>();
  auto f = atomKK->k_f.template view<DeviceType>();
  auto type = atomKK->k_type.template view<DeviceType>();
  auto tag = atomKK->k_tag.template view<DeviceType>();

  nlocal = atom->nlocal;
  nall = atom->nlocal + atom->nghost;
  const int nlocal_owned = nlocal;
  const int ntotal = nall;
  const int nmodel = fold ? nlocal_owned : ntotal;

  NeighListKokkos<DeviceType> *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  auto d_ilist = k_list->d_ilist;
	  const int inum = list->inum + (fold_mode_ ? 0 : list->gnum);
	  auto dev = engine_->device();
		  const CellGeom geom = build_cell_geom(domain);
		  if (engine_->requires_mbd_dispersion_edges()) {
		    validate_mbd_dispersion_single_image_cutoff(
		        error, geom, dispersion_cut_global_, "pair_style mff/torch/kk");
		  }
		  const bool host_stage_aoti_dispersion =
	      fold && engine_->is_aoti_mode() && engine_->aoti_takes_dispersion_edges() && dispersion_cut_global_ > 0.0;
	  if (host_stage_aoti_dispersion) {
	    Kokkos::fence();
	    atomKK->sync(Host, X_MASK | F_MASK | TYPE_MASK | TAG_MASK);
	    auto h_ilist = Kokkos::create_mirror_view_and_copy(LMPHostType(), k_list->d_ilist);
	    auto h_numneigh = Kokkos::create_mirror_view_and_copy(LMPHostType(), k_list->d_numneigh);
	    auto h_neighbors = Kokkos::create_mirror_view_and_copy(LMPHostType(), k_list->d_neighbors);

	    double **x_host = atom->x;
	    double **f_host = atom->f;
	    int *type_host = atom->type;
	    tagint *tag_host = atom->tag;
	    const int nmodel = nlocal_owned;

	    std::unordered_map<tagint, int> local_owner_by_tag;
	    local_owner_by_tag.reserve(static_cast<size_t>(std::max(nlocal_owned, 0)));
	    for (int i = 0; i < nlocal_owned; ++i) local_owner_by_tag[tag_host[i]] = i;

	    buf_A_cpu_.resize(static_cast<size_t>(nmodel));
	    buf_pos_cpu_.resize(static_cast<size_t>(nmodel) * 3);
	    for (int i = 0; i < nmodel; ++i) {
	      const int itype = type_host[i];
	      buf_A_cpu_[i] = (itype >= 0 && itype < static_cast<int>(type2Z_.size())) ? type2Z_[itype] : 0;
	      buf_pos_cpu_[static_cast<size_t>(i) * 3 + 0] = static_cast<float>(x_host[i][0]);
	      buf_pos_cpu_[static_cast<size_t>(i) * 3 + 1] = static_cast<float>(x_host[i][1]);
	      buf_pos_cpu_[static_cast<size_t>(i) * 3 + 2] = static_cast<float>(x_host[i][2]);
	    }

	    int64_t Emax = 0;
	    for (int ii = 0; ii < inum; ++ii) Emax += h_numneigh(h_ilist(ii));
	    buf_edge_src_cpu_.clear();
	    buf_edge_dst_cpu_.clear();
	    buf_edge_shifts_cpu_.clear();
	    buf_disp_edge_src_cpu_.clear();
	    buf_disp_edge_dst_cpu_.clear();
	    buf_disp_edge_shifts_cpu_.clear();
	    buf_edge_src_cpu_.reserve(static_cast<size_t>(Emax));
	    buf_edge_dst_cpu_.reserve(static_cast<size_t>(Emax));
	    buf_edge_shifts_cpu_.reserve(static_cast<size_t>(Emax) * 3);
	    buf_disp_edge_src_cpu_.reserve(static_cast<size_t>(Emax));
	    buf_disp_edge_dst_cpu_.reserve(static_cast<size_t>(Emax));
	    buf_disp_edge_shifts_cpu_.reserve(static_cast<size_t>(Emax) * 3);

	    auto nearest_int_host = [](double x) {
	      return (x >= 0.0) ? static_cast<int>(x + 0.5) : static_cast<int>(x - 0.5);
	    };
	    for (int ii = 0; ii < inum; ++ii) {
	      const int i = h_ilist(ii);
	      const int jnum = h_numneigh(i);
	      for (int jj = 0; jj < jnum; ++jj) {
	        const int j = h_neighbors(i, jj) & NEIGHMASK;
	        const double rawx = x_host[j][0] - x_host[i][0];
	        const double rawy = x_host[j][1] - x_host[i][1];
	        const double rawz = x_host[j][2] - x_host[i][2];
	        const int sx = 0, sy = 0, sz = 0;
	        const double delx = rawx + sx * geom.cell[0][0] + sy * geom.cell[1][0] + sz * geom.cell[2][0];
	        const double dely = rawy + sx * geom.cell[0][1] + sy * geom.cell[1][1] + sz * geom.cell[2][1];
	        const double delz = rawz + sx * geom.cell[0][2] + sy * geom.cell[1][2] + sz * geom.cell[2][2];
	        const double rsq = delx * delx + dely * dely + delz * delz;
	        if (rsq > cutsq_global_ && rsq > dispersion_cutsq_global_) continue;
	        const auto owner_it = local_owner_by_tag.find(tag_host[j]);
	        if (owner_it == local_owner_by_tag.end()) continue;
	        const int jl = owner_it->second;
	        const double dxl = x_host[j][0] - x_host[jl][0];
	        const double dyl = x_host[j][1] - x_host[jl][1];
	        const double dzl = x_host[j][2] - x_host[jl][2];
	        const int gx = nearest_int_host(dxl * geom.inv[0][0] + dyl * geom.inv[1][0] + dzl * geom.inv[2][0]);
	        const int gy = nearest_int_host(dxl * geom.inv[0][1] + dyl * geom.inv[1][1] + dzl * geom.inv[2][1]);
	        const int gz = nearest_int_host(dxl * geom.inv[0][2] + dyl * geom.inv[1][2] + dzl * geom.inv[2][2]);
	        const int out_sx = -(gx + sx);
	        const int out_sy = -(gy + sy);
	        const int out_sz = -(gz + sz);
	        if (rsq <= cutsq_global_) {
	          buf_edge_src_cpu_.push_back(static_cast<int64_t>(jl));
	          buf_edge_dst_cpu_.push_back(static_cast<int64_t>(i));
	          buf_edge_shifts_cpu_.push_back(static_cast<float>(out_sx));
	          buf_edge_shifts_cpu_.push_back(static_cast<float>(out_sy));
	          buf_edge_shifts_cpu_.push_back(static_cast<float>(out_sz));
	        }
	        if (rsq <= dispersion_cutsq_global_ &&
	            keep_canonical_mbd_edge(jl, i, out_sx, out_sy, out_sz)) {
	          buf_disp_edge_src_cpu_.push_back(static_cast<int64_t>(jl));
	          buf_disp_edge_dst_cpu_.push_back(static_cast<int64_t>(i));
	          buf_disp_edge_shifts_cpu_.push_back(static_cast<float>(out_sx));
	          buf_disp_edge_shifts_cpu_.push_back(static_cast<float>(out_sy));
	          buf_disp_edge_shifts_cpu_.push_back(static_cast<float>(out_sz));
	        }
	      }
	    }

	    const int64_t E = static_cast<int64_t>(buf_edge_src_cpu_.size());
	    const int64_t Edisp = static_cast<int64_t>(buf_disp_edge_src_cpu_.size());
	    // Canonical MBD/SLQ-MBD can have exactly one dispersion edge for a
	    // two-atom graph; that is a valid model call, not an empty system.
	    if (E == 0 && Edisp == 0) return;
	    sort_edge_vectors(buf_edge_src_cpu_, buf_edge_dst_cpu_, buf_edge_shifts_cpu_);
	    sort_edge_vectors(buf_disp_edge_src_cpu_, buf_disp_edge_dst_cpu_, buf_disp_edge_shifts_cpu_);
	    auto make_i64 = [](const std::vector<int64_t> &v) {
	      auto t = torch::empty({static_cast<int64_t>(v.size())}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
	      if (!v.empty()) std::memcpy(t.data_ptr<int64_t>(), v.data(), v.size() * sizeof(int64_t));
	      return t;
	    };
	    auto make_f32_2d = [](const std::vector<float> &v) {
	      auto t = torch::empty({static_cast<int64_t>(v.size() / 3), 3}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
	      if (!v.empty()) std::memcpy(t.data_ptr<float>(), v.data(), v.size() * sizeof(float));
	      return t;
	    };
	    auto pos_t = make_f32_2d(buf_pos_cpu_);
	    auto A_t = make_i64(buf_A_cpu_);
	    auto edge_src_t = make_i64(buf_edge_src_cpu_);
	    auto edge_dst_t = make_i64(buf_edge_dst_cpu_);
	    auto edge_shifts_t = make_f32_2d(buf_edge_shifts_cpu_);
	    auto disp_edge_src_t = make_i64(buf_disp_edge_src_cpu_);
	    auto disp_edge_dst_t = make_i64(buf_disp_edge_dst_cpu_);
	    auto disp_edge_shifts_t = make_f32_2d(buf_disp_edge_shifts_cpu_);
	    const float cell_cpu[9] = {
	        geom.cell[0][0], geom.cell[0][1], geom.cell[0][2],
	        geom.cell[1][0], geom.cell[1][1], geom.cell[1][2],
	        geom.cell[2][0], geom.cell[2][1], geom.cell[2][2],
	    };
	    auto cell_t = torch::from_blob(
	                      const_cast<float *>(cell_cpu),
	                      {1, 3, 3},
	                      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
	                      .clone();
	    mfftorch::MFFOutputs out;
	    try {
	      out = engine_->compute(nlocal_owned, nmodel, pos_t, A_t, edge_src_t, edge_dst_t, edge_shifts_t, cell_t,
	                             disp_edge_src_t, disp_edge_dst_t, disp_edge_shifts_t,
	                             current_external_tensor(torch::kCPU), current_fidelity_tensor(torch::kCPU),
	                             static_cast<bool>(eflag_global || eflag_atom), static_cast<bool>(vflag_atom));
	    } catch (const std::exception &e) {
	      error->all(FLERR, (std::string("mff/torch/kk host-staged engine compute failed: ") + e.what()).c_str());
	    }
	    mfftorch::ReciprocalOutputs reciprocal_out;
	    const bool exports_runtime_source =
	        engine_->exports_reciprocal_source() && engine_->reciprocal_source_channels() > 0;
	    const bool use_tree_fmm =
	        tree_fmm_solver_ && exports_runtime_source && engine_->long_range_runtime_backend() == "tree_fmm";
	    const bool use_reciprocal =
	        reciprocal_solver_ && exports_runtime_source && !use_tree_fmm;
	    const bool use_runtime_long_range = use_tree_fmm || use_reciprocal;
	    if (use_tree_fmm || use_reciprocal) {
	      try {
	        auto local_source = out.reciprocal_source.defined()
	                                ? out.reciprocal_source.narrow(0, 0, nlocal_owned).to(dev, torch::kFloat32).contiguous()
	                                : torch::zeros(
	                                      {nlocal_owned, engine_->reciprocal_source_channels()},
	                                      torch::TensorOptions().dtype(torch::kFloat32).device(dev));
	        if (use_tree_fmm && engine_->long_range_source_kind() != "latent_charge") {
	          throw std::runtime_error("tree_fmm runtime currently requires long_range_source_kind=latent_charge");
	        }
	        auto reciprocal_inputs = make_reciprocal_inputs(
	            world,
	            pos_t.to(dev, torch::kFloat32).contiguous(),
	            local_source,
	            cell_t.to(dev, torch::kFloat32).contiguous(),
	            geom,
	            static_cast<bool>(eflag_global || eflag_atom),
	            dev);
	        if (std::getenv("MFF_RECIPROCAL_MULTIPOLE_AUTOGRAD")) {
	          reciprocal_out = use_tree_fmm ? tree_fmm_solver_->compute(reciprocal_inputs)
	                                        : reciprocal_solver_->compute(reciprocal_inputs);
	        } else {
	          c10::InferenceMode reciprocal_inference_guard(true);
	          reciprocal_out = use_tree_fmm ? tree_fmm_solver_->compute(reciprocal_inputs)
	                                        : reciprocal_solver_->compute(reciprocal_inputs);
	        }
	      } catch (const std::exception &e) {
	        error->all(FLERR, (std::string("mff/torch/kk host-staged runtime long-range solver failed: ") + e.what()).c_str());
	      }
	    }
	    cache_physical_outputs(out, nlocal_owned);
	    if (eflag_global) eng_vdwl += out.energy;
	    if (eflag_global && use_runtime_long_range) eng_vdwl += reciprocal_out.energy;
	    auto forces_cpu = out.forces.to(torch::kCPU, torch::kFloat64).contiguous();
	    const double *force_ptr = forces_cpu.data_ptr<double>();
	    for (int i = 0; i < nlocal_owned; ++i) {
	      const double fx = force_ptr[static_cast<size_t>(i) * 3 + 0];
	      const double fy = force_ptr[static_cast<size_t>(i) * 3 + 1];
	      const double fz = force_ptr[static_cast<size_t>(i) * 3 + 2];
	      f_host[i][0] += fx;
	      f_host[i][1] += fy;
	      f_host[i][2] += fz;
#ifdef MFF_ENABLE_VIRIAL
	      if (vflag_global) {
	        virial[0] += fx * x_host[i][0];
	        virial[1] += fy * x_host[i][1];
	        virial[2] += fz * x_host[i][2];
	        virial[3] += fy * x_host[i][0];
	        virial[4] += fz * x_host[i][0];
	        virial[5] += fz * x_host[i][1];
	      }
#endif
	    }
	    if (use_runtime_long_range && reciprocal_out.forces_local.defined()) {
	      auto reciprocal_forces_cpu = reciprocal_out.forces_local.to(torch::kCPU, torch::kFloat64).contiguous();
	      const double *rfp = reciprocal_forces_cpu.data_ptr<double>();
	      for (int i = 0; i < nlocal_owned; ++i) {
	        const double fx = rfp[static_cast<size_t>(i) * 3 + 0];
	        const double fy = rfp[static_cast<size_t>(i) * 3 + 1];
	        const double fz = rfp[static_cast<size_t>(i) * 3 + 2];
	        f_host[i][0] += fx;
	        f_host[i][1] += fy;
	        f_host[i][2] += fz;
#ifdef MFF_ENABLE_VIRIAL
	        if (vflag_global) {
	          virial[0] += fx * x_host[i][0];
	          virial[1] += fy * x_host[i][1];
	          virial[2] += fz * x_host[i][2];
	          virial[3] += fy * x_host[i][0];
	          virial[4] += fz * x_host[i][0];
	          virial[5] += fz * x_host[i][1];
	        }
#endif
	      }
	    }
	    if (eflag_atom && out.atom_energy.defined()) {
	      auto ae_cpu = out.atom_energy.to(torch::kCPU, torch::kFloat64).contiguous().view({nmodel});
	      const double *ae = ae_cpu.data_ptr<double>();
	      for (int i = 0; i < nlocal_owned; ++i) eatom[i] += ae[i];
	    }
	    if (eflag_atom && use_runtime_long_range && reciprocal_out.atom_energy_local.defined()) {
	      auto ae_recip = reciprocal_out.atom_energy_local.to(torch::kCPU, torch::kFloat64).contiguous();
	      const double *ep = ae_recip.data_ptr<double>();
	      for (int i = 0; i < nlocal_owned; ++i) eatom[i] += ep[i];
	    }
	    atomKK->modified(Host, F_MASK);
	    if (vflag_fdotr) virial_fdotr_compute();
	    atomKK->sync(Pair::execution_space, F_MASK);
	    return;
	  }
	  if (nlocal == 0) {
    const std::array<float, 9> cell_values = {
        geom.cell[0][0], geom.cell[0][1], geom.cell[0][2],
        geom.cell[1][0], geom.cell[1][1], geom.cell[1][2],
        geom.cell[2][0], geom.cell[2][1], geom.cell[2][2],
    };
    if (!cached_cell_valid_ || cached_cell_values_ != cell_values || !cached_cell_t_.defined() ||
        cached_cell_t_.device() != dev) {
      cached_cell_values_ = cell_values;
      cached_cell_t_ = torch::from_blob(
                           cached_cell_values_.data(),
                           {1, 3, 3},
                           torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
                           .clone()
                           .to(dev);
      cached_cell_valid_ = true;
    }
    auto cell_t = cached_cell_t_;
    const bool use_tree_fmm =
        tree_fmm_solver_ && engine_->exports_reciprocal_source() && engine_->reciprocal_source_channels() > 0 &&
        engine_->long_range_runtime_backend() == "tree_fmm";
    const bool use_reciprocal =
        reciprocal_solver_ && engine_->exports_reciprocal_source() && engine_->reciprocal_source_channels() > 0 &&
        !use_tree_fmm;
    if (use_tree_fmm || use_reciprocal) {
      auto empty_pos = torch::zeros({0, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
      auto empty_source = torch::zeros(
          {0, engine_->reciprocal_source_channels()},
          torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
      try {
        auto reciprocal_inputs = make_reciprocal_inputs(
            world,
            empty_pos,
            empty_source,
            cell_t.to(torch::kCPU, torch::kFloat32).contiguous(),
            geom,
            static_cast<bool>(eflag_global || eflag_atom),
            dev);
        if (use_tree_fmm) {
          (void)tree_fmm_solver_->compute(reciprocal_inputs);
        } else {
          (void)reciprocal_solver_->compute(reciprocal_inputs);
        }
      } catch (const std::exception &e) {
        error->all(FLERR, (std::string("mff/torch/kk runtime long-range solver failed on empty rank: ") + e.what()).c_str());
      }
    }
    if(comm->nprocs>1 && !force->newton_pair) {
      reverse_ghost_contributions(torch::Tensor(),ntotal,false);
    }
    return;
  }
  if (inum == 0) return;

  // A K-layer local-energy graph needs incoming edges only for centers
  // reachable in fewer than K hops. Outer K-hop nodes are source-only.
  const int depth=mp_depth_;
  Kokkos::View<int *,DeviceType> center_level("mfftorch::center_level",ntotal);
  Kokkos::parallel_for("mfftorch::init_center_level",ntotal,KOKKOS_LAMBDA(const int i) {
    center_level(i)=i<nlocal_owned ? 0 : depth;
  });
  if(!fold) {
    const double cutoff2=cutsq_global_;
    for(int hop=0;hop<depth-1;++hop) {
      Kokkos::parallel_for("mfftorch::expand_centers",inum,KOKKOS_LAMBDA(const int ii) {
        const int i=d_ilist[ii];
        if(center_level(i)!=hop)return;
        for(int jj=0;jj<d_numneigh[i];++jj) {
          const int j=d_neighbors(i,jj)&NEIGHMASK;
          const double dx=x(j,0)-x(i,0),dy=x(j,1)-x(i,1),dz=x(j,2)-x(i,2);
          if(dx*dx+dy*dy+dz*dz<=cutoff2)Kokkos::atomic_min(&center_level(j),hop+1);
        }
      });
      Kokkos::fence();
    }
  }
  const bool include_dispersion=dispersion_cut_global_>0.0;
  // Count only required centers, rather than every halo ghost.
  int64_t Etotal = 0;
  Kokkos::parallel_reduce(
      "mfftorch::count_edges", inum,
      KOKKOS_LAMBDA(const int ii, int64_t &acc) {
        const int i=d_ilist[ii];
        if(center_level(i)<depth||include_dispersion)acc += static_cast<int64_t>(d_numneigh[i]);
      },
      Etotal);
  finish_segment(edge_count_ms);
  if (Etotal == 0) return;

  // Exclusive-scan offsets on device; reuse cached view when inum unchanged.
  if (cached_inum_ != inum) {
    cached_d_offsets_ = Kokkos::View<int64_t *, DeviceType>("mfftorch::offsets", inum);
    cached_inum_ = inum;
  }
  auto d_offsets = cached_d_offsets_;
  Kokkos::parallel_scan(
      "mfftorch::scan_offsets", inum,
      KOKKOS_LAMBDA(const int ii, int64_t &update, const bool is_final) {
        if (is_final) d_offsets(ii) = update;
        const int i=d_ilist[ii];
        if(center_level(i)<depth||include_dispersion)update += static_cast<int64_t>(d_numneigh[i]);
      });
  finish_segment(offset_scan_ms);

  // Reuse CUDA tensor buffers when edge count / atom count unchanged.
  using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

  if (cached_Etotal_ != Etotal) {
    buf_edge_src_ = torch::empty({Etotal}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    buf_edge_dst_ = torch::empty({Etotal}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    buf_edge_shifts_ = torch::empty({Etotal, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    buf_disp_edge_src_ = torch::empty({Etotal}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    buf_disp_edge_dst_ = torch::empty({Etotal}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    buf_disp_edge_shifts_ = torch::empty({Etotal, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    cached_Etotal_ = Etotal;
  }
  if (cached_ntotal_ != static_cast<int64_t>(nmodel)) {
    buf_type_idx_ = torch::empty({nmodel}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    buf_pos_ = torch::empty({nmodel, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    cached_ntotal_ = nmodel;
  }

  Kokkos::View<int64_t *, DeviceType, Unmanaged> edge_src_v(buf_edge_src_.data_ptr<int64_t>(), Etotal);
  Kokkos::View<int64_t *, DeviceType, Unmanaged> edge_dst_v(buf_edge_dst_.data_ptr<int64_t>(), Etotal);
  Kokkos::View<int64_t *, DeviceType, Unmanaged> disp_edge_src_v(buf_disp_edge_src_.data_ptr<int64_t>(), Etotal);
  Kokkos::View<int64_t *, DeviceType, Unmanaged> disp_edge_dst_v(buf_disp_edge_dst_.data_ptr<int64_t>(), Etotal);
  Kokkos::View<int64_t *, DeviceType, Unmanaged> type_idx_v(buf_type_idx_.data_ptr<int64_t>(), nmodel);
  Kokkos::View<float **, Kokkos::LayoutRight, DeviceType, Unmanaged> edge_shifts_v(buf_edge_shifts_.data_ptr<float>(), Etotal, 3);
  Kokkos::View<float **, Kokkos::LayoutRight, DeviceType, Unmanaged> disp_edge_shifts_v(buf_disp_edge_shifts_.data_ptr<float>(), Etotal, 3);
  Kokkos::View<float **, Kokkos::LayoutRight, DeviceType, Unmanaged> pos_v(buf_pos_.data_ptr<float>(), nmodel, 3);

  const float i00 = geom.inv[0][0], i01 = geom.inv[0][1], i02 = geom.inv[0][2];
  const float i10 = geom.inv[1][0], i11 = geom.inv[1][1], i12 = geom.inv[1][2];
  const float i20 = geom.inv[2][0], i21 = geom.inv[2][1], i22 = geom.inv[2][2];
  const int px = geom.pbc[0], py = geom.pbc[1], pz = geom.pbc[2];
  const float c00 = geom.cell[0][0], c01 = geom.cell[0][1], c02 = geom.cell[0][2];
  const float c10 = geom.cell[1][0], c11 = geom.cell[1][1], c12 = geom.cell[1][2];
  const float c20 = geom.cell[2][0], c21 = geom.cell[2][1], c22 = geom.cell[2][2];
  const float cutsq = static_cast<float>(cutsq_global_);
  const bool use_dispersion_edges = dispersion_cut_global_ > 0.0;
  const float disp_cutsq = static_cast<float>(dispersion_cutsq_global_);

  Kokkos::parallel_for(
      "mfftorch::fill_pos_and_type", nmodel,
      KOKKOS_LAMBDA(const int i) {
        pos_v(i, 0) = static_cast<float>(x(i, 0));
        pos_v(i, 1) = static_cast<float>(x(i, 1));
        pos_v(i, 2) = static_cast<float>(x(i, 2));
        type_idx_v(i) = static_cast<int64_t>(type(i));
      });

	  Kokkos::parallel_for(
	      "mfftorch::fill_edges", inum, KOKKOS_LAMBDA(const int ii) {
        const int i = d_ilist[ii];
        if(center_level(i)>=depth && !include_dispersion)return;
        const int jnum = d_numneigh[i];
        const int64_t base = d_offsets(ii);
        for (int jj = 0; jj < jnum; jj++) {
          int j = d_neighbors(i, jj) & NEIGHMASK;
          const int64_t idx = base + jj;
          const float rawx = static_cast<float>(x(j, 0) - x(i, 0));
          const float rawy = static_cast<float>(x(j, 1) - x(i, 1));
          const float rawz = static_cast<float>(x(j, 2) - x(i, 2));
          const float fracx = rawx * i00 + rawy * i10 + rawz * i20;
          const float fracy = rawx * i01 + rawy * i11 + rawz * i21;
          const float fracz = rawx * i02 + rawy * i12 + rawz * i22;
          // LAMMPS ghosts already identify the physical periodic image.
          // Applying minimum-image wrapping again duplicates short-box edges.
          const int sx = 0;
          const int sy = 0;
          const int sz = 0;
          const float shiftx = sx * c00 + sy * c10 + sz * c20;
          const float shifty = sx * c01 + sy * c11 + sz * c21;
          const float shiftz = sx * c02 + sy * c12 + sz * c22;
          const float delx = rawx + shiftx;
          const float dely = rawy + shifty;
          const float delz = rawz + shiftz;
          const float rsq = delx * delx + dely * dely + delz * delz;
          const bool keep_main = center_level(i)<depth && rsq <= cutsq;
          const bool keep_disp_raw = use_dispersion_edges && rsq <= disp_cutsq;
          if (!keep_main && !keep_disp_raw) {
            edge_src_v(idx) = static_cast<int64_t>(-1);
            edge_dst_v(idx) = static_cast<int64_t>(-1);
            edge_shifts_v(idx, 0) = 0.0f;
            edge_shifts_v(idx, 1) = 0.0f;
            edge_shifts_v(idx, 2) = 0.0f;
            disp_edge_src_v(idx) = static_cast<int64_t>(-1);
            disp_edge_dst_v(idx) = static_cast<int64_t>(-1);
            disp_edge_shifts_v(idx, 0) = 0.0f;
            disp_edge_shifts_v(idx, 1) = 0.0f;
            disp_edge_shifts_v(idx, 2) = 0.0f;
            continue;
          }
          int src = j;
          int out_sx = sx;
          int out_sy = sy;
          int out_sz = sz;
          if (fold) {
            const auto wanted_tag = tag(j);
            src = AtomKokkos::map_kokkos<DeviceType>(tag(j), map_style, k_map_array, k_map_hash);
            if (src < 0 || src >= nlocal_owned || tag(src) != wanted_tag) {
              int found = -1;
              for (int k = 0; k < nlocal_owned; ++k) {
                if (tag(k) == wanted_tag) {
                  found = k;
                  break;
                }
              }
              src = found;
            }
            if (src < 0 || src >= nlocal_owned) {
              edge_src_v(idx) = static_cast<int64_t>(-1);
              edge_dst_v(idx) = static_cast<int64_t>(-1);
              edge_shifts_v(idx, 0) = 0.0f;
              edge_shifts_v(idx, 1) = 0.0f;
              edge_shifts_v(idx, 2) = 0.0f;
              disp_edge_src_v(idx) = static_cast<int64_t>(-1);
              disp_edge_dst_v(idx) = static_cast<int64_t>(-1);
              disp_edge_shifts_v(idx, 0) = 0.0f;
              disp_edge_shifts_v(idx, 1) = 0.0f;
              disp_edge_shifts_v(idx, 2) = 0.0f;
              continue;
            }
            const float owner_dx = static_cast<float>(x(j, 0) - x(src, 0));
            const float owner_dy = static_cast<float>(x(j, 1) - x(src, 1));
            const float owner_dz = static_cast<float>(x(j, 2) - x(src, 2));
            out_sx = nearest_int_device(owner_dx * i00 + owner_dy * i10 + owner_dz * i20) + sx;
            out_sy = nearest_int_device(owner_dx * i01 + owner_dy * i11 + owner_dz * i21) + sy;
            out_sz = nearest_int_device(owner_dx * i02 + owner_dy * i12 + owner_dz * i22) + sz;
          }
          // Match the CPU pair builder and model convention: edge_src is the
          // neighbor/owner and edge_dst is the center that receives the message.
          if (keep_main) {
            edge_src_v(idx) = static_cast<int64_t>(src);
            edge_dst_v(idx) = static_cast<int64_t>(i);
            edge_shifts_v(idx, 0) = static_cast<float>(-out_sx);
            edge_shifts_v(idx, 1) = static_cast<float>(-out_sy);
            edge_shifts_v(idx, 2) = static_cast<float>(-out_sz);
          } else {
            edge_src_v(idx) = static_cast<int64_t>(-1);
            edge_dst_v(idx) = static_cast<int64_t>(-1);
            edge_shifts_v(idx, 0) = 0.0f;
            edge_shifts_v(idx, 1) = 0.0f;
            edge_shifts_v(idx, 2) = 0.0f;
          }
          // MBD/SLQ-MBD consumes one representative of
          // (src, dst, shift) ~ (dst, src, -shift).  Self-image couplings keep
          // the lexicographically positive shift half, matching the Python builder.
          const bool keep_disp = keep_disp_raw && keep_canonical_mbd_edge(src, i, -out_sx, -out_sy, -out_sz);
          if (keep_disp) {
            disp_edge_src_v(idx) = static_cast<int64_t>(src);
            disp_edge_dst_v(idx) = static_cast<int64_t>(i);
            disp_edge_shifts_v(idx, 0) = static_cast<float>(-out_sx);
            disp_edge_shifts_v(idx, 1) = static_cast<float>(-out_sy);
            disp_edge_shifts_v(idx, 2) = static_cast<float>(-out_sz);
          } else {
            disp_edge_src_v(idx) = static_cast<int64_t>(-1);
            disp_edge_dst_v(idx) = static_cast<int64_t>(-1);
            disp_edge_shifts_v(idx, 0) = 0.0f;
            disp_edge_shifts_v(idx, 1) = 0.0f;
            disp_edge_shifts_v(idx, 2) = 0.0f;
          }
	        }
	      });
	  Kokkos::fence();
	  finish_segment(fill_ms);

  auto valid_mask = buf_edge_src_.ge(0);
  const int64_t Efiltered = valid_mask.sum().item<int64_t>();
  int64_t Edispfiltered = 0;
  torch::Tensor disp_valid_mask;
  if (use_dispersion_edges) {
    disp_valid_mask = buf_disp_edge_src_.ge(0);
    Edispfiltered = disp_valid_mask.sum().item<int64_t>();
  }
  // Keep one-edge graphs alive for canonical MBD/SLQ-MBD.
  if (Efiltered == 0 && (!use_dispersion_edges || Edispfiltered == 0)) return;
  if (Efiltered != Etotal) {
    auto valid_idx = torch::nonzero(valid_mask).view({-1});
    buf_edge_src_ = buf_edge_src_.index_select(0, valid_idx);
    buf_edge_dst_ = buf_edge_dst_.index_select(0, valid_idx);
    buf_edge_shifts_ = buf_edge_shifts_.index_select(0, valid_idx);
    cached_Etotal_ = Efiltered;
    Etotal = Efiltered;
  }
	  if (use_dispersion_edges && Edispfiltered != static_cast<int64_t>(buf_disp_edge_src_.size(0))) {
	    auto disp_valid_idx = torch::nonzero(disp_valid_mask).view({-1});
	    buf_disp_edge_src_ = buf_disp_edge_src_.index_select(0, disp_valid_idx);
	    buf_disp_edge_dst_ = buf_disp_edge_dst_.index_select(0, disp_valid_idx);
	    buf_disp_edge_shifts_ = buf_disp_edge_shifts_.index_select(0, disp_valid_idx);
	    cached_Etotal_ = -1;
	  }
	  auto sort_edges_by_dst_src_shift = [nmodel](torch::Tensor &src, torch::Tensor &dst, torch::Tensor &shifts) {
	    if (!src.defined() || src.numel() <= 1) return;
	    auto shift_i64 = shifts.to(torch::kInt64);
	    const auto max_abs = shift_i64.abs().max().item<int64_t>();
	    const int64_t base = 2 * max_abs + 1;
	    auto key = dst * static_cast<int64_t>(nmodel) + src;
	    key = key * base + (shift_i64.select(1, 0) + max_abs);
	    key = key * base + (shift_i64.select(1, 1) + max_abs);
	    key = key * base + (shift_i64.select(1, 2) + max_abs);
	    auto order = torch::argsort(key);
	    src = src.index_select(0, order).contiguous();
	    dst = dst.index_select(0, order).contiguous();
	    shifts = shifts.index_select(0, order).contiguous();
	  };
	  sort_edges_by_dst_src_shift(buf_edge_src_, buf_edge_dst_, buf_edge_shifts_);
	  if (use_dispersion_edges) {
	    sort_edges_by_dst_src_shift(buf_disp_edge_src_, buf_disp_edge_dst_, buf_disp_edge_shifts_);
	  }
	  if (std::getenv("MFF_VALIDATE_GRAPH") || std::getenv("MFF_DUMP_GRAPH")) {
    auto edge_src_cpu = buf_edge_src_.to(torch::kCPU, torch::kInt64).contiguous();
    auto edge_dst_cpu = buf_edge_dst_.to(torch::kCPU, torch::kInt64).contiguous();
    auto disp_src_cpu =
        use_dispersion_edges ? buf_disp_edge_src_.to(torch::kCPU, torch::kInt64).contiguous() : torch::Tensor();
    auto disp_dst_cpu =
        use_dispersion_edges ? buf_disp_edge_dst_.to(torch::kCPU, torch::kInt64).contiguous() : torch::Tensor();
    auto check_bounds = [&](const torch::Tensor &src_t, const torch::Tensor &dst_t, const char *label) {
      const int64_t *src = src_t.data_ptr<int64_t>();
      const int64_t *dst = dst_t.data_ptr<int64_t>();
      const int64_t ne = src_t.size(0);
      for (int64_t k = 0; k < ne; ++k) {
        if (src[k] < 0 || src[k] >= nmodel || dst[k] < 0 || dst[k] >= nmodel) {
          error->all(FLERR,
                     (std::string("mff/torch/kk built out-of-range ") + label + " edge at " +
                      std::to_string(k) + ": src=" + std::to_string(src[k]) +
                      " dst=" + std::to_string(dst[k]) + " nmodel=" + std::to_string(nmodel) +
                      " nlocal=" + std::to_string(nlocal) + " ntotal=" + std::to_string(ntotal))
                         .c_str());
        }
      }
    };
    if (std::getenv("MFF_VALIDATE_GRAPH")) {
      check_bounds(edge_src_cpu, edge_dst_cpu, "main");
      if (use_dispersion_edges) check_bounds(disp_src_cpu, disp_dst_cpu, "dispersion");
    }
	    if (std::getenv("MFF_DUMP_GRAPH")) {
	      std::fprintf(stderr, "[MFF_DUMP_GRAPH_KK] nmodel=%d nlocal=%d ntotal=%d E=%lld Edisp=%lld\n",
	                   nmodel, nlocal, ntotal, (long long)Etotal, (long long)Edispfiltered);
	      auto pos_cpu = buf_pos_.to(torch::kCPU, torch::kFloat32).contiguous();
	      auto A_cpu = type2Z_cuda_.index_select(0, buf_type_idx_).to(torch::kCPU, torch::kInt64).contiguous();
	      auto edge_shifts_cpu = buf_edge_shifts_.to(torch::kCPU, torch::kFloat32).contiguous();
	      auto disp_shifts_cpu =
	          use_dispersion_edges ? buf_disp_edge_shifts_.to(torch::kCPU, torch::kFloat32).contiguous() : torch::Tensor();
	      std::ofstream dbg("/tmp/mff_pair_edges_kk.txt");
	      dbg << "n_model " << nmodel << " nlocal " << nlocal << " ntotal " << ntotal
	          << " E " << Etotal << " Edisp " << Edispfiltered << "\n";
	      dbg << "atoms\n";
	      const auto *A_ptr = A_cpu.data_ptr<int64_t>();
	      const auto *pos_ptr = pos_cpu.data_ptr<float>();
	      for (int i = 0; i < nmodel; ++i) {
	        dbg << i << " " << A_ptr[i] << " "
	            << pos_ptr[static_cast<size_t>(i) * 3 + 0] << " "
	            << pos_ptr[static_cast<size_t>(i) * 3 + 1] << " "
	            << pos_ptr[static_cast<size_t>(i) * 3 + 2] << "\n";
	      }
	      dbg << "main\n";
	      const auto *src_ptr = edge_src_cpu.data_ptr<int64_t>();
	      const auto *dst_ptr = edge_dst_cpu.data_ptr<int64_t>();
	      const auto *shift_ptr = edge_shifts_cpu.data_ptr<float>();
	      for (int64_t k = 0; k < std::min<int64_t>(Etotal, 64); ++k) {
	        dbg << k << " " << src_ptr[k] << " " << dst_ptr[k] << " "
	            << shift_ptr[3 * k + 0] << " " << shift_ptr[3 * k + 1] << " "
	            << shift_ptr[3 * k + 2] << "\n";
	      }
	      dbg << "dispersion\n";
	      if (use_dispersion_edges) {
	        const auto *disp_src_ptr = disp_src_cpu.data_ptr<int64_t>();
	        const auto *disp_dst_ptr = disp_dst_cpu.data_ptr<int64_t>();
	        const auto *disp_shift_ptr = disp_shifts_cpu.data_ptr<float>();
	        for (int64_t k = 0; k < std::min<int64_t>(Edispfiltered, 64); ++k) {
	          dbg << k << " " << disp_src_ptr[k] << " " << disp_dst_ptr[k] << " "
	              << disp_shift_ptr[3 * k + 0] << " " << disp_shift_ptr[3 * k + 1] << " "
	              << disp_shift_ptr[3 * k + 2] << "\n";
	        }
	      }
	      auto print_minmax = [&](const torch::Tensor &src_t, const torch::Tensor &dst_t, const char *label) {
	        if (src_t.numel() == 0) {
	          std::fprintf(stderr, "[MFF_DUMP_GRAPH_KK] %s empty\n", label);
          return;
        }
        const auto smin = src_t.min().item<int64_t>();
        const auto smax = src_t.max().item<int64_t>();
        const auto dmin = dst_t.min().item<int64_t>();
        const auto dmax = dst_t.max().item<int64_t>();
        std::fprintf(stderr, "[MFF_DUMP_GRAPH_KK] %s src=[%lld,%lld] dst=[%lld,%lld]\n",
                     label, (long long)smin, (long long)smax, (long long)dmin, (long long)dmax);
      };
      print_minmax(edge_src_cpu, edge_dst_cpu, "main");
      if (use_dispersion_edges) print_minmax(disp_src_cpu, disp_dst_cpu, "dispersion");
    }
  }

  const bool need_energy = static_cast<bool>(eflag_global || eflag_atom);
  const bool need_atom_virial = static_cast<bool>(vflag_atom);
  mfftorch::MFFOutputs out;

  const std::array<float, 9> cell_values = {
      geom.cell[0][0], geom.cell[0][1], geom.cell[0][2],
      geom.cell[1][0], geom.cell[1][1], geom.cell[1][2],
      geom.cell[2][0], geom.cell[2][1], geom.cell[2][2],
  };
  if (!cached_cell_valid_ || cached_cell_values_ != cell_values || !cached_cell_t_.defined() ||
      cached_cell_t_.device() != dev) {
    cached_cell_values_ = cell_values;
    cached_cell_t_ = torch::from_blob(
                         cached_cell_values_.data(),
                         {1, 3, 3},
                         torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
                         .clone()
                         .to(dev);
    cached_cell_valid_ = true;
  }
  auto cell_t = cached_cell_t_;

  try {
    Kokkos::fence();
    if (engine_->is_bundle_manifest() &&
        (prepared_nlocal_ != nlocal || prepared_ntotal_ != nmodel || prepared_nedges_ != Etotal)) {
      engine_->prepare_for_shape(nlocal, nmodel, Etotal);
      prepared_nlocal_ = nlocal;
      prepared_ntotal_ = nmodel;
      prepared_nedges_ = Etotal;
    }
    finish_segment(prepare_ms);
    const bool stage_for_aoti_dispersion =
        engine_->is_aoti_mode() && engine_->aoti_takes_dispersion_edges() && use_dispersion_edges;
    if (engine_->prefers_kokkos_host_staging() || stage_for_aoti_dispersion) {
      c10::cuda::CUDAStreamGuard default_stream_guard(c10::cuda::getDefaultCUDAStream(dev.index()));
      // Native cue custom CUDA ops are unstable when fed Kokkos-managed device
      // tensors and an external CUDA stream. Stage inputs through CPU so the
      // engine follows the same stable transfer path as plain mff/torch.
      auto pos_cpu = buf_pos_.to(torch::kCPU, torch::kFloat32).contiguous();
      auto A_cpu = type2Z_cuda_.index_select(0, buf_type_idx_).to(torch::kCPU, torch::kInt64).contiguous();
      auto edge_src_cpu = buf_edge_src_.to(torch::kCPU, torch::kInt64).contiguous();
      auto edge_dst_cpu = buf_edge_dst_.to(torch::kCPU, torch::kInt64).contiguous();
      auto edge_shifts_cpu = buf_edge_shifts_.to(torch::kCPU, torch::kFloat32).contiguous();
      auto disp_edge_src_cpu =
          use_dispersion_edges ? buf_disp_edge_src_.to(torch::kCPU, torch::kInt64).contiguous() : torch::Tensor();
      auto disp_edge_dst_cpu =
          use_dispersion_edges ? buf_disp_edge_dst_.to(torch::kCPU, torch::kInt64).contiguous() : torch::Tensor();
      auto disp_edge_shifts_cpu =
          use_dispersion_edges ? buf_disp_edge_shifts_.to(torch::kCPU, torch::kFloat32).contiguous() : torch::Tensor();
      auto external_tensor = current_external_tensor(torch::kCPU);
      auto fidelity_ids = current_fidelity_tensor(torch::kCPU);
      out = engine_->compute(
          nlocal,
          nmodel,
          pos_cpu,
          A_cpu,
          edge_src_cpu,
          edge_dst_cpu,
          edge_shifts_cpu,
          cell_t.to(torch::kCPU, torch::kFloat32).contiguous(),
          disp_edge_src_cpu,
          disp_edge_dst_cpu,
          disp_edge_shifts_cpu,
          external_tensor,
          fidelity_ids,
          need_energy,
          need_atom_virial);
      if (engine_->is_cuda()) torch::cuda::synchronize();
    } else {
      auto kk_stream = Kokkos::Cuda().cuda_stream();
      auto torch_stream = c10::cuda::getStreamFromExternal(kk_stream, dev.index());
      c10::cuda::CUDAStreamGuard stream_guard(torch_stream);

      auto A = type2Z_cuda_.index_select(0, buf_type_idx_);
      auto external_tensor = current_external_tensor(dev);
      auto fidelity_ids = current_fidelity_tensor(dev);
      out = engine_->compute(nlocal, nmodel, buf_pos_, A, buf_edge_src_, buf_edge_dst_, buf_edge_shifts_, cell_t,
                             use_dispersion_edges ? buf_disp_edge_src_ : torch::Tensor(),
                             use_dispersion_edges ? buf_disp_edge_dst_ : torch::Tensor(),
                             use_dispersion_edges ? buf_disp_edge_shifts_ : torch::Tensor(),
                             external_tensor,
                             fidelity_ids,
                             need_energy, need_atom_virial);
    }
    finish_segment(compute_ms);
  } catch (const std::exception &e) {
    error->all(FLERR, (std::string("mff/torch/kk engine compute failed: ") + e.what()).c_str());
  }
  cache_physical_outputs(out, nlocal);

  mfftorch::ReciprocalOutputs reciprocal_out;
  torch::Tensor reciprocal_forces_dev;
  const bool exports_runtime_source = engine_->exports_reciprocal_source() && engine_->reciprocal_source_channels() > 0;
  const bool use_tree_fmm =
      tree_fmm_solver_ && exports_runtime_source && engine_->long_range_runtime_backend() == "tree_fmm";
  const bool use_reciprocal =
      reciprocal_solver_ && exports_runtime_source && !use_tree_fmm;
  const bool use_runtime_long_range = use_tree_fmm || use_reciprocal;
  if (use_tree_fmm || use_reciprocal) {
    try {
      auto local_source = out.reciprocal_source.defined()
                              ? out.reciprocal_source.narrow(0, 0, nlocal).contiguous()
                              : torch::zeros(
                                    {nlocal, engine_->reciprocal_source_channels()},
                                    torch::TensorOptions().dtype(torch::kFloat32).device(dev));
      if (use_tree_fmm && engine_->long_range_source_kind() != "latent_charge") {
        throw std::runtime_error("tree_fmm runtime currently requires long_range_source_kind=latent_charge");
      }
      auto reciprocal_inputs = make_reciprocal_inputs(
          world,
          buf_pos_.narrow(0, 0, nlocal).contiguous(),
          local_source,
          cell_t.contiguous(),
          geom,
          need_energy,
          dev);
      if (std::getenv("MFF_RECIPROCAL_MULTIPOLE_AUTOGRAD")) {
        reciprocal_out = use_tree_fmm ? tree_fmm_solver_->compute(reciprocal_inputs)
                                      : reciprocal_solver_->compute(reciprocal_inputs);
      } else {
        c10::InferenceMode reciprocal_inference_guard(true);
        reciprocal_out = use_tree_fmm ? tree_fmm_solver_->compute(reciprocal_inputs)
                                      : reciprocal_solver_->compute(reciprocal_inputs);
      }
    } catch (const std::exception &e) {
      error->all(FLERR, (std::string("mff/torch/kk runtime long-range solver failed: ") + e.what()).c_str());
    }
  }
  finish_segment(reciprocal_ms);

  if (eflag_global) eng_vdwl += out.energy;
  if (eflag_global && use_runtime_long_range) eng_vdwl += reciprocal_out.energy;

  // Write forces on device (no host transfer).
  auto forces = out.forces.contiguous();
  Kokkos::View<float **, Kokkos::LayoutRight, DeviceType, Unmanaged> forces_v(forces.data_ptr<float>(), nmodel, 3);

  const int nwrite = fold ? nlocal : (force->newton_pair ? ntotal : nlocal);
  Kokkos::parallel_for(
      "mfftorch::add_forces", nwrite, KOKKOS_LAMBDA(const int i) {
        f(i, 0) += forces_v(i, 0);
        f(i, 1) += forces_v(i, 1);
        f(i, 2) += forces_v(i, 2);
      });
  if (use_runtime_long_range && reciprocal_out.forces_local.defined()) {
    reciprocal_forces_dev = reciprocal_out.forces_local.to(dev, torch::kFloat32).contiguous();
    Kokkos::View<float **, Kokkos::LayoutRight, DeviceType, Unmanaged> reciprocal_forces_v(
        reciprocal_forces_dev.data_ptr<float>(), nlocal, 3);
    Kokkos::parallel_for(
        "mfftorch::add_reciprocal_forces", nlocal, KOKKOS_LAMBDA(const int i) {
          f(i, 0) += reciprocal_forces_v(i, 0);
          f(i, 1) += reciprocal_forces_v(i, 1);
          f(i, 2) += reciprocal_forces_v(i, 2);
        });
  }
  Kokkos::fence();
  atomKK->modified(kernel_execution_space_, F_MASK);
  if(comm->nprocs>1 && !force->newton_pair) {
    reverse_ghost_contributions(out.forces,ntotal,false);
    auto received=torch::from_blob(reverse_force_buffer_.data(),{nlocal,3},
        torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU)).to(dev,torch::kFloat32).contiguous();
    Kokkos::View<float **,Kokkos::LayoutRight,DeviceType,Unmanaged> received_v(received.data_ptr<float>(),nlocal,3);
    Kokkos::parallel_for("mfftorch::add_received_ghost_forces",nlocal,KOKKOS_LAMBDA(const int i) {
      f(i,0)+=received_v(i,0);f(i,1)+=received_v(i,1);f(i,2)+=received_v(i,2);
    });
    Kokkos::fence();
    atomKK->modified(kernel_execution_space_,F_MASK);
  }
  finish_segment(force_ms);

  // Per-atom energy: copy NN atom_energy to LAMMPS eatom (local atoms only).
  if (eflag_atom && eatom && out.atom_energy.defined()) {
    auto ae = out.atom_energy.to(torch::kCPU, torch::kFloat64).contiguous().view({ntotal});
    const double *ep = ae.data_ptr<double>();
    for (int i = 0; i < nlocal; i++) eatom[i] += ep[i];
  }
  if (eflag_atom && eatom && use_runtime_long_range && reciprocal_out.atom_energy_local.defined()) {
    auto ae_recip = reciprocal_out.atom_energy_local.to(torch::kCPU, torch::kFloat64).contiguous();
    const double *ep = ae_recip.data_ptr<double>();
    for (int i = 0; i < nlocal; i++) eatom[i] += ep[i];
  }
  finish_segment(atom_output_ms);

  // Per-atom virial: engine computed atom_virial [ntotal, 6] on GPU via edge-force
  // outer products (rij ⊗ edge_forces), scatter-added 50/50 to src and dst.
  // With newton OFF + FULL list, only write LOCAL atoms (consistent with ev_tally
  // convention — each pair is visited twice, so each local atom gets its full share).
  if (vflag_atom && vatom && out.atom_virial.defined()) {
    auto avir = out.atom_virial.to(torch::kCPU, torch::kFloat64).contiguous();
    const double *vp = avir.data_ptr<double>();
    const int nvir = fold ? nlocal : (force->newton_pair ? ntotal : nlocal);
    for (int i = 0; i < nvir; i++) {
      vatom[i][0] += vp[i * 6 + 0];
      vatom[i][1] += vp[i * 6 + 1];
      vatom[i][2] += vp[i * 6 + 2];
      vatom[i][3] += vp[i * 6 + 3];
      vatom[i][4] += vp[i * 6 + 4];
      vatom[i][5] += vp[i * 6 + 5];
    }
  }
  finish_segment(virial_ms);

#ifdef MFF_ENABLE_VIRIAL
  if (vflag_global) {
    // f·r virial must sum over ALL atoms (local + ghost).
    // Ghost atoms carry the "other half" of cross-boundary PBC interactions.
    // Using forces_v (NN output) directly guarantees ghost forces are included.
    Kokkos::View<double[6], DeviceType> d_virial("mfftorch::d_virial");
    Kokkos::deep_copy(d_virial, 0.0);

    Kokkos::parallel_for(
        "mfftorch::virial_fdotr", ntotal, KOKKOS_LAMBDA(const int i) {
          const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
          const double fx = static_cast<double>(forces_v(i, 0));
          const double fy = static_cast<double>(forces_v(i, 1));
          const double fz = static_cast<double>(forces_v(i, 2));
          Kokkos::atomic_add(&d_virial(0), fx * xi);  // xx
          Kokkos::atomic_add(&d_virial(1), fy * yi);  // yy
          Kokkos::atomic_add(&d_virial(2), fz * zi);  // zz
          Kokkos::atomic_add(&d_virial(3), fy * xi);  // xy
          Kokkos::atomic_add(&d_virial(4), fz * xi);  // xz
          Kokkos::atomic_add(&d_virial(5), fz * yi);  // yz
        });
    Kokkos::fence();

    auto h_virial = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_virial);
    for (int n = 0; n < 6; n++) virial[n] += h_virial(n);
    if (use_runtime_long_range && reciprocal_forces_dev.defined()) {
      Kokkos::View<double[6], DeviceType> d_recip_virial("mfftorch::d_recip_virial");
      Kokkos::deep_copy(d_recip_virial, 0.0);
      Kokkos::View<float **, Kokkos::LayoutRight, DeviceType, Unmanaged> reciprocal_forces_v(
          reciprocal_forces_dev.data_ptr<float>(), nlocal, 3);
      Kokkos::parallel_for(
          "mfftorch::reciprocal_virial_fdotr", nlocal, KOKKOS_LAMBDA(const int i) {
            const double xi = x(i, 0), yi = x(i, 1), zi = x(i, 2);
            const double fx = static_cast<double>(reciprocal_forces_v(i, 0));
            const double fy = static_cast<double>(reciprocal_forces_v(i, 1));
            const double fz = static_cast<double>(reciprocal_forces_v(i, 2));
            Kokkos::atomic_add(&d_recip_virial(0), fx * xi);
            Kokkos::atomic_add(&d_recip_virial(1), fy * yi);
            Kokkos::atomic_add(&d_recip_virial(2), fz * zi);
            Kokkos::atomic_add(&d_recip_virial(3), fy * xi);
            Kokkos::atomic_add(&d_recip_virial(4), fz * xi);
            Kokkos::atomic_add(&d_recip_virial(5), fz * yi);
          });
      Kokkos::fence();
      auto h_recip_virial = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_recip_virial);
      for (int n = 0; n < 6; n++) virial[n] += h_recip_virial(n);
    }
  }
#endif
  if (debug_kk_timings) {
    Kokkos::fence();
    const auto total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total_start).count();
    std::fprintf(
        stderr,
        "[MFF_DEBUG_KK_TIMINGS] nlocal=%d ntotal=%d nedges=%lld edge_count_ms=%.3f offset_scan_ms=%.3f fill_ms=%.3f prepare_ms=%.3f compute_ms=%.3f reciprocal_ms=%.3f force_ms=%.3f atom_output_ms=%.3f virial_ms=%.3f total_ms=%.3f\n",
        nlocal,
        ntotal,
        static_cast<long long>(Etotal),
        edge_count_ms,
        offset_scan_ms,
        fill_ms,
        prepare_ms,
        compute_ms,
        reciprocal_ms,
        force_ms,
        atom_output_ms,
        virial_ms,
        total_ms);
  }
}

namespace LAMMPS_NS {
template class PairMFFTorchKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairMFFTorchKokkos<LMPHostType>;
#endif
}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS
