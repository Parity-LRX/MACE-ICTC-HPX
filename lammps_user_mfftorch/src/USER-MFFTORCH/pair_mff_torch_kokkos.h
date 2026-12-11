#include "pair_mff_torch.h"

#ifdef PAIR_CLASS
#ifdef LMP_KOKKOS
// clang-format off
PairStyle(mff/torch/kk,PairMFFTorchKokkos<LMPDeviceType>);
PairStyle(mff/torch/kk/device,PairMFFTorchKokkos<LMPDeviceType>);
#ifdef LMP_KOKKOS_GPU
PairStyle(mff/torch/kk/host,PairMFFTorchKokkos<LMPHostType>);
#endif
// clang-format on
#endif
#else

#ifndef LMP_PAIR_MFF_TORCH_KOKKOS_H
#define LMP_PAIR_MFF_TORCH_KOKKOS_H

#ifdef LMP_KOKKOS

#include "kokkos_type.h"
#include "kokkos_base.h"
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
#include "comm_kokkos.h"
#endif

#include <array>
#include <optional>
#include <torch/torch.h>

#ifdef MFF_ENABLE_PERIODIC_HP
#include "mff_periodic_hp.h"
#endif

namespace LAMMPS_NS {

template <class DeviceType>
class PairMFFTorchKokkos : public PairMFFTorch, public KokkosBase {
 public:
  PairMFFTorchKokkos(class LAMMPS *lmp);
  ~PairMFFTorchKokkos() override = default;

  void compute(int, int) override;
  void init_style() override;
  void settings(int, char **) override;
  void *extract(const char *, int &) override;
#ifdef MFF_ENABLE_PERIODIC_HP
  // CUDA extended lambdas require their enclosing member to be public.
  void compute_native_periodic(int eflag, int vflag);
  int64_t set_periodic_topology();
  int64_t set_native_domain_topology();
  torch::Tensor exchange_native_features(const torch::Tensor&, bool);
  int pack_native_forward_device(int, int*, double*);
  void unpack_native_forward_device(int, int, double*);
  void initialize_native_reverse_device(const torch::Tensor&);
  torch::Tensor finish_native_reverse_device(const torch::Tensor&);
  void pack_native_reverse_values(int, int, double*);
  void add_native_reverse_values(int, const double*);
  int pack_native_reverse_wire(int, int, double*);
  void add_native_reverse_wire_values(int, const double*);
#ifdef MFF_KOKKOS_PAIR_COMM
  // Only compiled for the qualified double-packet Kokkos Pair callback ABI.
  int pack_forward_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_double_1d&, int, int*) override;
  void unpack_forward_comm_kokkos(int, int, DAT::tdual_double_1d&) override;
  int pack_reverse_comm_kokkos(int, int, DAT::tdual_double_1d&) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_double_1d&) override;
#endif
  int pack_forward_comm(int, int*, double*, int, int*) override;
  void unpack_forward_comm(int, int, double*) override;
  int pack_reverse_comm(int, int, double*) override;
  void unpack_reverse_comm(int, int*, double*) override;
#endif

 private:
  class AtomKokkos *atomKK = nullptr;
  ExecutionSpace kernel_execution_space_ = Host;

  int neighflag = 0;
  int nlocal = 0;
  int nall = 0;

  torch::Tensor type2Z_cuda_;
  bool native_periodic_ = false;
  int degree_workspace_ = -1;  // auto=-1, no=0, yes=1
  std::string native_model_kind_ = "auto", native_head_ = "omat_pbe";
  std::string native_radial_mode_ = "auto", native_radial_bank_ = "auto";
  std::string native_receiver_workspace_ = "auto";
  std::string native_channel_projection_ = "auto";
  std::string native_execution_profile_, native_capacity_schedule_, native_capacity_storage_;
  std::optional<int64_t> native_capacity_tile_atoms_, native_capacity_max_tile_atoms_;
  std::string native_mpi_mode_ = "layer";
  bool native_gpu_staging_ = true;
  bool native_kokkos_staging_ = false;
  bool native_forward_packing_ = true;
  bool native_reverse_packing_ = true, native_reverse_pack_check_ = false;
  std::string native_reverse_pack_selection_ = "auto", native_reverse_pack_source_ = "default";

#ifdef MFF_ENABLE_PERIODIC_HP
  std::unique_ptr<mfftorch::MFFPeriodicHP> periodic_hp_;
  std::optional<double> radial_lower_;
  bigint periodic_neighbor_calls_ = -1;
  int periodic_owned_ = -1;
  torch::Tensor periodic_positions_, periodic_numbers_, periodic_cell_;
  std::array<double, 9> periodic_cell_values_{};
  bool native_layer_exchange_ = false, feature_exchange_active_ = false;
  bool native_multilayer_boundary_capable_ = false, native_multilayer_boundary_active_host_ = false;
  bool native_host_pair_channel_requested_ = false;
  bool native_transport_audit_admitted_ = false;
#ifdef MFF_KOKKOS_HOST_PAIR_CHANNEL
  HpxHostPairChannelV1 native_host_pair_channel_;
#endif
  void retire_native_pair_packets(bool = false);
  void report_native_pair_buffers(const char *);
  void admit_native_transport_audit(int64_t, int64_t);
  void admit_native_device_pair_growth(int);
  bool native_adjacency_requested_ = false, native_adjacency_retired_ = false;
  bool native_adjacency_default_ = false;
  std::string native_adjacency_rejection_;
  int64_t native_adjacency_bytes_ = 0;
  bool retire_native_adjacency();
  int feature_exchange_width_ = 0;
  std::vector<double> feature_exchange_buffer_;
  std::vector<unsigned char> feature_exchange_valid_;
  torch::Tensor feature_exchange_source_;
  torch::Tensor feature_forward_field_, feature_download_stage_, feature_upload_stage_;
  bool feature_forward_device_active_ = false, feature_staging_check_active_ = false;
  bool feature_pinned_available_ = true;
  struct NativePacketPlan {
    std::vector<int> rows;
    int groups = 0;
    torch::Tensor metadata;
  };
  std::vector<NativePacketPlan> feature_packets_;
  std::vector<int> feature_reverse_slots_, feature_reverse_rows_;
  int feature_forward_packet_ = 0, feature_reverse_packet_ = 0, feature_plan_nodes_ = -1, feature_plan_owned_ = -1;
  bool feature_plan_valid_ = false, feature_reverse_device_active_ = false;
  bool feature_reverse_wire_active_ = false, feature_reverse_wire_check_active_ = false;
  int feature_forward_receive_max_ = 0;
  unsigned int feature_reverse_wire_reported_ = 0;
  struct NativeReverseWirePlan {
    int64_t first = 0, rows = 0, width = 0, count = 0;
    torch::Tensor descriptors;
  };
  std::vector<NativeReverseWirePlan> feature_reverse_wire_plans_;
  bool feature_transport_reported_ = false;
  // Large paged domains exchange only the rows present in native halo swaps.
  // These banks live on the host; no rank-wide feature clone is created on GPU.
  bool feature_boundary_query_active_ = false, feature_boundary_exchange_active_ = false;
  bool feature_boundary_reverse_wire_active_ = false;
  int feature_boundary_packet_max_ = 0;
  int64_t feature_boundary_send_rows_ = 0;
  int64_t feature_boundary_total_send_rows_ = 0, feature_boundary_total_receive_rows_ = 0;
  int64_t feature_boundary_send_packets_ = 0;
  std::vector<unsigned char> feature_boundary_seen_;
  std::vector<int64_t> feature_boundary_rows_;
  std::vector<int> feature_boundary_slots_, feature_boundary_partial_slots_;
  std::vector<int> feature_boundary_partial_rows_;
  std::vector<double> feature_boundary_partials_;
  torch::Tensor feature_boundary_field_;
  torch::Tensor query_native_boundary_rows();
  torch::Tensor exchange_native_boundary(const torch::Tensor&, bool);
  int native_boundary_slot(int) const;
  double* native_boundary_partial(int);
  void release_native_boundary_partials();
  int pack_native_boundary_forward(int, const int*, double*);
  void unpack_native_boundary_forward(int, int, const double*);
  int pack_native_boundary_reverse(int, int, double*);
  void unpack_native_boundary_reverse(int, const int*, const double*);
  torch::Tensor feature_device_packet_, feature_device_indices_;
  torch::Tensor feature_reverse_map_, feature_reverse_nodes_, feature_reverse_values_;
  torch::Tensor feature_reverse_output_;
  void record_native_forward_packet(int, const int*);
  void finish_native_forward_plan(const torch::Tensor&);
  void reserve_native_device_stage(torch::Tensor&, int64_t, torch::ScalarType, const torch::Tensor&);
  void stage_native_feature_rows(int, const int*, int = 0);
  void reserve_native_host_stage(torch::Tensor&, int64_t);
  const NativeReverseWirePlan& native_reverse_wire_plan(int, int);
  int64_t native_reverse_wire_count(int, const double*) const;
  int native_forward_packet_width() const {
    return native_forward_packing_ ? feature_exchange_width_/2+feature_exchange_width_%2
                                   : feature_exchange_width_;
  }
#endif

  // Cached CUDA tensor buffers to avoid per-step allocation.
  int64_t cached_Etotal_ = 0;
  int64_t cached_ntotal_ = 0;
  torch::Tensor buf_edge_src_;
  torch::Tensor buf_edge_dst_;
  torch::Tensor buf_edge_shifts_;
  torch::Tensor buf_disp_edge_src_;
  torch::Tensor buf_disp_edge_dst_;
  torch::Tensor buf_disp_edge_shifts_;
  torch::Tensor buf_pos_;
  torch::Tensor buf_type_idx_;

  // Cached Kokkos views to avoid per-step GPU allocation.
  int cached_inum_ = 0;
  Kokkos::View<int64_t *, DeviceType> cached_d_offsets_;

  // Cached cell tensor and shape preparation state.
  bool cached_cell_valid_ = false;
  std::array<float, 9> cached_cell_values_{};
  torch::Tensor cached_cell_t_;
  int64_t prepared_nlocal_ = -1;
  int64_t prepared_ntotal_ = -1;
  int64_t prepared_nedges_ = -1;
};

}  // namespace LAMMPS_NS

#endif  // LMP_KOKKOS

#endif  // LMP_PAIR_MFF_TORCH_KOKKOS_H
#endif  // PAIR_CLASS
