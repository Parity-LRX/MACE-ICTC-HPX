#include "mff_periodic_hp.h"

#include <ATen/DLConvertor.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include <mutex>
#include <algorithm>
#include <stdexcept>

namespace py = pybind11;

namespace {

void initialize_python() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (Py_IsInitialized()) return;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.install_signal_handlers = 0;
    auto status = PyConfig_SetBytesString(&config, &config.program_name, MFF_PERIODIC_HP_PYTHON);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
      throw std::runtime_error(status.err_msg ? status.err_msg : "Could not initialize Python");
    }
    // The process owns the interpreter; individual pair instances own their plan.
    PyEval_SaveThread();
  });
}

py::capsule dlpack(const at::Tensor& tensor) {
  return py::capsule(at::toDLPack(tensor), "dltensor", [](PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor")) {
      auto* value = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
      value->deleter(value);
    }
  });
}

}  // namespace

namespace mfftorch {

class MFFPeriodicHP::Impl {
 public:
  Impl(const std::string& checkpoint, const std::string& device,
       const std::vector<int64_t>& atomic_numbers_by_type, double cutoff,
       std::optional<double> radial_lower, int degree_workspace, const std::string& model_kind,
       const std::string& head, const std::string& radial_mode, const std::string& radial_bank,
       FeatureExchange exchange, const std::string& receiver_workspace,
       const std::string& channel_projection, const std::string& execution_profile,
       const std::string& capacity_multilayer_schedule, const std::string& capacity_state_storage,
       std::optional<int64_t> capacity_tile_atoms, std::optional<int64_t> capacity_max_tile_atoms) {
    auto dlpack_module = py::module_::import("torch.utils.dlpack");
    from_dlpack = dlpack_module.attr("from_dlpack");
    to_dlpack = dlpack_module.attr("to_dlpack");
    auto module = py::module_::import("mace_ictc.interfaces.lammps_periodic_hp");
    auto factory = module.attr("KokkosPeriodicHP");
    py::dict options;
    if (radial_lower) options["lower"] = *radial_lower;
    if (degree_workspace == -1) options["degree_workspace"] = py::none();
    else if (degree_workspace == 0 || degree_workspace == 1)
      options["degree_workspace"] = degree_workspace == 1;
    else throw std::invalid_argument("degree_workspace must be -1, 0 or 1");
    options["model_kind"] = model_kind;
    options["head"] = head;
    options["radial_mode"] = radial_mode;
    options["radial_bank"] = radial_bank;
    options["receiver_workspace"] = receiver_workspace;
    options["channel_projection"] = channel_projection;
    if (!execution_profile.empty()) options["execution_profile"] = execution_profile;
    if (!capacity_multilayer_schedule.empty())
      options["capacity_multilayer_schedule"] = capacity_multilayer_schedule;
    if (!capacity_state_storage.empty()) options["capacity_state_storage"] = capacity_state_storage;
    if (capacity_tile_atoms) options["capacity_tile_atoms"] = *capacity_tile_atoms;
    if (capacity_max_tile_atoms) options["capacity_max_tile_atoms"] = *capacity_max_tile_atoms;
    if (exchange) {
      options["native_capacity_control"] = true;
      options["feature_exchange"] = py::cpp_function([this, exchange](const py::object& value, bool adjoint) {
        auto input = tensor(value.attr("detach")());
        const bool control = input.device().is_cpu() && input.scalar_type() == at::kLong
            && input.dim() == 1 && input.numel() >= 1;
        if (multilayer_boundary && boundary_active_host && sequence_active && !control) {
          const size_t layers = widths.size();
          if (sequence_position >= 2*layers)
            throw std::runtime_error("Too many native multilayer feature exchanges");
          const bool reverse = sequence_position >= layers;
          const size_t layer = reverse ? 2*layers-1-sequence_position : sequence_position;
          if (adjoint != reverse || input.dim() != 2 || input.size(1) != widths[layer]
              || !input.device().is_cpu() || input.scalar_type() != at::kFloat)
            throw std::runtime_error("Native multilayer boundary exchanges must follow F1..F(D-1),R(D-1)..R1 at checkpoint widths");
          ++sequence_position;
        }
        auto result = exchange(input, adjoint);
        if (multilayer_boundary && control && input.data_ptr<int64_t>()[0] == -71004) {
          if (!result.device().is_cpu() || result.scalar_type() != at::kLong
              || result.dim() != 1 || result.numel() != 2)
            throw std::runtime_error("Invalid native multilayer active-host acknowledgment");
          boundary_active_host = result.data_ptr<int64_t>()[1] != 0;
        }
        return from_dlpack(dlpack(result));
      });
    }
    auto backend = factory(checkpoint, device, atomic_numbers_by_type, cutoff, **options);
    depth = backend.attr("depth").cast<int>();
    widths = backend.attr("exchange_widths").cast<std::vector<int>>();
    max_width = widths.empty() ? 0 : *std::max_element(widths.begin(), widths.end());
    // A new bridge advertises its ABI explicitly. Old bridges never call this
    // method; old Python backends without it keep their preceding routes.
    if (exchange && depth >= 3 && py::hasattr(backend, "enable_native_multilayer_boundary")) {
      if (widths.size() != static_cast<size_t>(depth-1)
          || std::any_of(widths.begin(), widths.end(), [](int width) { return width <= 0; }))
        throw std::runtime_error("Invalid native multilayer projected widths");
      multilayer_boundary = backend.attr("enable_native_multilayer_boundary")(1, widths).cast<bool>();
    }
    host_topology = py::hasattr(backend, "enable_native_host_topology") &&
                    backend.attr("enable_native_host_topology")().cast<bool>();
    if (py::hasattr(backend, "begin_native_topology_rebuild"))
      begin_topology_rebuild = backend.attr("begin_native_topology_rebuild");
    else begin_topology_rebuild = py::none();
    if (py::hasattr(backend, "select_native_periodic_topology"))
      select_periodic_topology = backend.attr("select_native_periodic_topology");
    else select_periodic_topology = py::none();
    if (py::hasattr(backend, "configure_native_adjacency_retirement")
        && py::hasattr(backend, "finish_native_adjacency_retirement")) {
      configure_adjacency_retirement = backend.attr("configure_native_adjacency_retirement");
      finish_adjacency_retirement = backend.attr("finish_native_adjacency_retirement");
    } else {
      configure_adjacency_retirement = finish_adjacency_retirement = py::none();
    }
    set_topology = backend.attr("set_topology");
    evaluate = backend.attr("evaluate");
    evaluate_empty = backend.attr("evaluate_empty");
  }

  at::Tensor tensor(const py::handle& value) const {
    if (value.is_none()) return {};
    auto capsule = to_dlpack(value).cast<py::capsule>();
    auto* tensor = capsule.get_pointer<DLManagedTensor>();
    if (PyCapsule_SetName(capsule.ptr(), "used_dltensor") != 0) throw py::error_already_set();
    return at::fromDLPack(tensor);
  }

  void begin_sequence() {
    if (!multilayer_boundary) return;
    if (sequence_active) throw std::runtime_error("Reentrant native multilayer evaluation");
    sequence_position = 0;
    sequence_active = true;
  }

  void finish_sequence() {
    if (!multilayer_boundary) return;
    sequence_active = false;
    if (boundary_active_host && sequence_position != 2*widths.size())
      throw std::runtime_error("Incomplete native multilayer boundary forward/reverse sequence");
  }

  void cancel_sequence() { sequence_active = false; sequence_position = 0; }

  py::object from_dlpack, to_dlpack, set_topology, evaluate, evaluate_empty;
  py::object begin_topology_rebuild;
  py::object select_periodic_topology;
  py::object configure_adjacency_retirement, finish_adjacency_retirement;
  int depth, max_width;
  std::vector<int> widths;
  bool multilayer_boundary = false, boundary_active_host = false, sequence_active = false;
  size_t sequence_position = 0;
  bool host_topology;
};

MFFPeriodicHP::MFFPeriodicHP(const std::string& checkpoint, const std::string& device,
                             const std::vector<int64_t>& atomic_numbers_by_type, double cutoff,
                             std::optional<double> radial_lower, int degree_workspace,
                             const std::string& model_kind, const std::string& head,
                             const std::string& radial_mode, const std::string& radial_bank,
                             FeatureExchange exchange, const std::string& receiver_workspace,
                             const std::string& channel_projection, const std::string& execution_profile,
                             const std::string& capacity_multilayer_schedule,
                             const std::string& capacity_state_storage,
                             std::optional<int64_t> capacity_tile_atoms,
                             std::optional<int64_t> capacity_max_tile_atoms) {
  initialize_python();
  py::gil_scoped_acquire lock;
  try {
    impl_ = std::make_unique<Impl>(checkpoint, device, atomic_numbers_by_type, cutoff, radial_lower,
                                 degree_workspace, model_kind, head, radial_mode, radial_bank, exchange,
                                 receiver_workspace, channel_projection, execution_profile,
                                 capacity_multilayer_schedule, capacity_state_storage,
                                 capacity_tile_atoms, capacity_max_tile_atoms);
  } catch (const py::error_already_set& error) {
    throw std::runtime_error(error.what());
  }
}

MFFPeriodicHP::~MFFPeriodicHP() {
  py::gil_scoped_acquire lock;
  impl_.reset();
}

void MFFPeriodicHP::set_topology(const at::Tensor& numbers, const at::Tensor& source,
                                 const at::Tensor& receiver, const at::Tensor& lattice, int64_t owned_count) {
  py::gil_scoped_acquire lock;
  try {
    auto& from = impl_->from_dlpack;
    impl_->set_topology(from(dlpack(numbers)), from(dlpack(source)), from(dlpack(receiver)),
                       from(dlpack(lattice)), owned_count);
  } catch (const py::error_already_set& error) {
    throw std::runtime_error(error.what());
  }
}

int MFFPeriodicHP::message_depth() const { return impl_->depth; }
int MFFPeriodicHP::max_feature_width() const { return impl_->max_width; }
std::vector<int> MFFPeriodicHP::feature_widths() const { return impl_->widths; }
bool MFFPeriodicHP::multilayer_boundary_capable() const { return impl_->multilayer_boundary; }
bool MFFPeriodicHP::prefers_host_topology() const { return impl_->host_topology; }

bool MFFPeriodicHP::select_periodic_host_topology(int64_t atoms, int64_t half_bonds) {
  if (!impl_->host_topology) return false;
  py::gil_scoped_acquire lock;
  try {
    return impl_->select_periodic_topology.is_none()
        || impl_->select_periodic_topology(atoms, half_bonds).cast<bool>();
  } catch (const py::error_already_set& error) {
    throw std::runtime_error(error.what());
  }
}

void MFFPeriodicHP::prepare_topology_rebuild() {
  if (!impl_->host_topology) return;
  py::gil_scoped_acquire lock;
  try {
    if (!impl_->begin_topology_rebuild.is_none()) impl_->begin_topology_rebuild();
  } catch (const py::error_already_set& error) {
    throw std::runtime_error(error.what());
  }
}

bool MFFPeriodicHP::configure_native_adjacency_retirement(int64_t adjacency_bytes, int64_t native_rows, int rank) {
  py::gil_scoped_acquire lock;
  try {
    return !impl_->configure_adjacency_retirement.is_none()
        && impl_->configure_adjacency_retirement(adjacency_bytes, native_rows, rank).cast<bool>();
  } catch (const py::error_already_set& error) {
    throw std::runtime_error(error.what());
  }
}

void MFFPeriodicHP::finish_native_adjacency_retirement() {
  py::gil_scoped_acquire lock;
  try {
    if (impl_->finish_adjacency_retirement.is_none())
      throw std::runtime_error("Native adjacency retirement was not negotiated with the Python backend");
    impl_->finish_adjacency_retirement();
  } catch (const py::error_already_set& error) {
    throw std::runtime_error(error.what());
  }
}

void MFFPeriodicHP::evaluate_empty(int64_t nodes) {
  py::gil_scoped_acquire lock;
  impl_->begin_sequence();
  try {
    impl_->evaluate_empty(nodes);
    impl_->finish_sequence();
  } catch (const py::error_already_set& error) {
    impl_->cancel_sequence();
    throw std::runtime_error(error.what());
  } catch (...) {
    impl_->cancel_sequence();
    throw;
  }
}

MFFPeriodicHP::Result MFFPeriodicHP::evaluate(const at::Tensor& positions, const at::Tensor& cell,
                                               const at::Tensor& numbers, bool total_energy,
                                               bool atomic_energy, bool stress) {
  py::gil_scoped_acquire lock;
  impl_->begin_sequence();
  try {
    auto& from = impl_->from_dlpack;
    auto result = impl_->evaluate(from(dlpack(positions)), from(dlpack(cell)), from(dlpack(numbers)),
                                  total_energy, atomic_energy, stress).cast<py::tuple>();
    Result output{result[0].cast<double>(), impl_->tensor(result[1]), impl_->tensor(result[2]),
                  impl_->tensor(result[3]), result[4].cast<bool>()};
    impl_->finish_sequence();
    return output;
  } catch (const py::error_already_set& error) {
    impl_->cancel_sequence();
    throw std::runtime_error(error.what());
  } catch (...) {
    impl_->cancel_sequence();
    throw;
  }
}

}  // namespace mfftorch
