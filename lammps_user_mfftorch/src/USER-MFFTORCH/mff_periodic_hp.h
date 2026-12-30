#ifndef MFF_PERIODIC_HP_H
#define MFF_PERIODIC_HP_H

#include <ATen/core/Tensor.h>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mfftorch {

class MFFPeriodicHP {
 public:
  using FeatureExchange = std::function<at::Tensor(const at::Tensor&, bool)>;
  struct Result {
    double energy;
    at::Tensor atomic_energy;
    at::Tensor forces;
    at::Tensor stress;
    bool explicit_adjoint;
  };

  MFFPeriodicHP(const std::string& checkpoint, const std::string& device,
                const std::vector<int64_t>& atomic_numbers_by_type, double cutoff,
                std::optional<double> radial_lower = std::nullopt, int degree_workspace = -1,
                const std::string& model_kind = "auto", const std::string& head = "omat_pbe",
                const std::string& radial_mode = "auto", const std::string& radial_bank = "auto",
                FeatureExchange exchange = {}, const std::string& receiver_workspace = "auto",
                const std::string& channel_projection = "auto",
                const std::string& execution_profile = "",
                const std::string& capacity_multilayer_schedule = "",
                const std::string& capacity_state_storage = "",
                std::optional<int64_t> capacity_tile_atoms = std::nullopt,
                std::optional<int64_t> capacity_max_tile_atoms = std::nullopt);
  ~MFFPeriodicHP();

  int message_depth() const;
  int max_feature_width() const;
  std::vector<int> feature_widths() const;
  bool multilayer_boundary_capable() const;
  bool prefers_host_topology() const;
  bool select_periodic_host_topology(int64_t atoms, int64_t half_bonds);
  void prepare_topology_rebuild();
  bool configure_native_adjacency_retirement(int64_t adjacency_bytes, int64_t native_rows, int rank);
  void finish_native_adjacency_retirement();
  void evaluate_empty(int64_t nodes);

  void set_topology(const at::Tensor& numbers, const at::Tensor& source,
                    const at::Tensor& receiver, const at::Tensor& lattice, int64_t owned_count = -1);
  Result evaluate(const at::Tensor& positions, const at::Tensor& cell, const at::Tensor& numbers,
                  bool total_energy, bool atomic_energy, bool stress);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mfftorch

#endif
