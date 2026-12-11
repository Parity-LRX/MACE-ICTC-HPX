# USER-MFFTORCH package: LibTorch-powered pair style(s)
#
# This file must live under LAMMPS/cmake/Packages/ so it can be included via:
#   include(Packages/USER-MFFTORCH)
#
# It wires LibTorch include dirs + link libs into the `lammps` target so that
# style headers included from generated style_pair.h can compile.

find_package(Torch REQUIRED)
find_package(CUDAToolkit QUIET)

option(MFF_ENABLE_VIRIAL "Enable virial/stress calculation in mff/torch Kokkos pair style" OFF)
if(MFF_ENABLE_VIRIAL)
  target_compile_definitions(lammps PRIVATE MFF_ENABLE_VIRIAL)
endif()

target_sources(lammps PRIVATE
  ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/mff_torch_engine.cpp
  ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/mff_reciprocal_solver.cpp
  ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/mff_mbd_solver.cpp
  ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/mff_tree_fmm_solver.cpp
  ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/compute_mff_torch_phys.cpp
  ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/pair_mff_torch.cpp
)

if(CUDAToolkit_FOUND)
  enable_language(CUDA)
  target_sources(lammps PRIVATE
    ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/mff_cufft_multipole.cu
  )
  target_compile_definitions(lammps PRIVATE MFF_HAS_CUFFT=1)
  target_link_libraries(lammps PRIVATE CUDA::cufft CUDA::cudart)
endif()

if(PKG_KOKKOS)
  target_sources(lammps PRIVATE
    ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/pair_mff_torch_kokkos.cpp
  )
  option(MFF_ENABLE_PERIODIC_HP "Enable native periodic HP inference in mff/torch/kk" OFF)
  if(MFF_ENABLE_PERIODIC_HP)
    set(_mff_has_pair_callbacks FALSE)
    if(EXISTS "${LAMMPS_SOURCE_DIR}/KOKKOS/kokkos_base.h")
      file(READ "${LAMMPS_SOURCE_DIR}/KOKKOS/kokkos_base.h" _mff_kokkos_base)
      set(_mff_has_pair_callbacks TRUE)
      foreach(_mff_callback pack_forward_comm_kokkos unpack_forward_comm_kokkos
                            pack_reverse_comm_kokkos unpack_reverse_comm_kokkos)
        if(NOT _mff_kokkos_base MATCHES "${_mff_callback}[ \t\r\n]*\\(")
          set(_mff_has_pair_callbacks FALSE)
        endif()
      endforeach()
    endif()
    file(READ "${LAMMPS_SOURCE_DIR}/KOKKOS/comm_kokkos.h" _mff_comm_kokkos)
    if(_mff_comm_kokkos MATCHES "#define LMP_HPX_HOST_PAIR_CHANNEL_API 1")
      target_compile_definitions(lammps PRIVATE MFF_KOKKOS_HOST_PAIR_CHANNEL=1)
    endif()
    if(_mff_comm_kokkos MATCHES "forward_pair_comm_legacy" AND
       _mff_comm_kokkos MATCHES "reverse_pair_comm_legacy")
      target_compile_definitions(lammps PRIVATE MFF_KOKKOS_COMM_LEGACY=1)
    elseif(_mff_comm_kokkos MATCHES "forward_pair_comm_classic" AND
           _mff_comm_kokkos MATCHES "reverse_pair_comm_classic")
      target_compile_definitions(lammps PRIVATE MFF_KOKKOS_COMM_CLASSIC=1)
      set(_mff_has_pair_callbacks FALSE)
    else()
      message(FATAL_ERROR "Unsupported CommKokkos Pair dispatch API for native HPX")
    endif()
    if(_mff_has_pair_callbacks)
      target_compile_definitions(lammps PRIVATE MFF_KOKKOS_PAIR_COMM=1)
    endif()
    message(STATUS "MFF optional Kokkos Pair communication callbacks: ${_mff_has_pair_callbacks}")
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Embed)
    target_sources(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/USER-MFFTORCH/mff_periodic_hp.cpp)
    target_compile_definitions(lammps PRIVATE
      MFF_ENABLE_PERIODIC_HP
      MFF_PERIODIC_HP_PYTHON="${Python3_EXECUTABLE}")
    target_link_libraries(lammps PRIVATE Python3::Python)
  endif()
endif()

if(TARGET Torch::Torch)
  target_link_libraries(lammps PRIVATE Torch::Torch)
else()
  # Fallback for older TorchConfig.cmake
  target_include_directories(lammps PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(lammps PRIVATE "${TORCH_LIBRARIES}")
  if(TORCH_CXX_FLAGS)
    separate_arguments(_TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(lammps PRIVATE ${_TORCH_CXX_FLAGS_LIST})
  endif()
endif()
