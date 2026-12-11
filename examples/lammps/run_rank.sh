#!/bin/bash
# One MPI rank per allocated GPU. Pass: run_rank.sh /path/to/lmp -in /path/to/input
set -euo pipefail
if test "$#" -lt 1; then
  printf 'Usage: bash run_rank.sh /path/to/lmp [LAMMPS arguments]\n' >&2
  exit 2
fi
hpx_lmp=$1
shift
hpx_local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${SLURM_LOCALID:-${PMI_LOCAL_RANK:-0}}}}
IFS=, read -r -a hpx_devices <<< "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the allocated GPU list}"
case ${HPX_GPU_BINDING:-shared} in
  shared)
    if test "$hpx_local_rank" -ge "${#hpx_devices[@]}"; then
      printf 'Local rank %s exceeds the allocated GPU list (%s); use one rank per GPU.\n' "$hpx_local_rank" "$CUDA_VISIBLE_DEVICES" >&2
      exit 2
    fi
    export CUDA_VISIBLE_DEVICES=${hpx_devices[$hpx_local_rank]}
    ;;
  rank-local)
    if test "${#hpx_devices[@]}" -ne 1; then
      printf 'HPX_GPU_BINDING=rank-local requires one scheduler-assigned visible GPU per rank.\n' >&2
      exit 2
    fi
    ;;
  *) printf 'HPX_GPU_BINDING must be shared or rank-local.\n' >&2; exit 2 ;;
esac
printf '[HPX_RANK] local_rank=%s visible_gpu=%s binding=%s\n' "$hpx_local_rank" "$CUDA_VISIBLE_DEVICES" "${HPX_GPU_BINDING:-shared}" >&2
exec "$hpx_lmp" -k on g 1 -sf kk \
 -pk kokkos neigh full newton off gpu/aware off comm no comm/forward device "$@"
