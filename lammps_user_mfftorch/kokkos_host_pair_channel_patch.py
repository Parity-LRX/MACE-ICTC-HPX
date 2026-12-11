"""Plan an explicitly enabled, exactly matched independent Host Pair patch.

This module edits text only. It never imports LAMMPS/Torch, compiles or runs a
simulation. It preserves the original Pair MPI loops and private device paths.
Unknown versions/layouts and partially patched trees are rejected before writes.
"""
from pathlib import Path
import re

PATCH_ID = "HPX_KOKKOS_HOST_PAIR_CHANNEL_V1"
_PROFILE = ("30 Sep 2026", "Update 1")
_EXPECTED_DEVICE_FORWARD = r'''void CommKokkos::forward_comm_device(Pair *pair, int size)
{
  int iswap,n,nsize;
  MPI_Request request;
  DAT::tdual_double_1d k_buf_tmp;

  if (size) nsize = size;
  else nsize = pair->comm_forward;

  KokkosBase* pairKKBase = dynamic_cast<KokkosBase*>(pair);

  int nmax = max_buf_pair;

  // styles reach this entry point directly as well as through the dispatcher
  // above, and only the dispatcher syncs the send list.  With the atom
  // communication on the host the borders build writes the list on the host,
  // so without this the device copy is whatever it last held: a fresh view of
  // zeros right after a resize, or an earlier neighbor build's swap lists
  k_sendlist.sync<DeviceType>();

  for (iswap = 0; iswap < nswap; iswap++) {
    nmax = MAX(nmax,nsize*sendnum[iswap]);
    nmax = MAX(nmax,nsize*recvnum[iswap]);
  }
  if (nmax > max_buf_pair)
    grow_buf_pair(nmax);

  for (iswap = 0; iswap < nswap; iswap++) {

    // pack buffer

    auto k_sendlist_iswap = Kokkos::subview(k_sendlist,iswap,Kokkos::ALL);
    n = pairKKBase->pack_forward_comm_kokkos(sendnum[iswap],k_sendlist_iswap,
                                       k_buf_send_pair,pbc_flag[iswap],pbc[iswap]);

    // exchange with another proc
    // if self, set recv buffer to send buffer

    if (sendproc[iswap] != me) {
      double* buf_send_pair;
      double* buf_recv_pair;
      if (lmp->kokkos->gpu_aware_flag) {
        buf_send_pair = k_buf_send_pair.view<DeviceType>().data();
        buf_recv_pair = k_buf_recv_pair.view<DeviceType>().data();
      } else {
        k_buf_send_pair.modify<DeviceType>();
        k_buf_send_pair.sync_host();
        buf_send_pair = k_buf_send_pair.view_host().data();
        buf_recv_pair = k_buf_recv_pair.view_host().data();
      }

      // the buffer is packed before the MPI calls, so one fence covers both

      if ((recvnum[iswap]) || (sendnum[iswap]))
        DeviceType().fence();

      if (recvnum[iswap]) {
        MPI_Irecv(buf_recv_pair,nsize*recvnum[iswap],MPI_DOUBLE,
                  recvproc[iswap],0,world,&request);
      }
      if (sendnum[iswap]) {
        MPI_Send(buf_send_pair,n,MPI_DOUBLE,sendproc[iswap],0,world);
      }

      if (recvnum[iswap]) {
        MPI_Wait(&request,MPI_STATUS_IGNORE);
        DeviceType().fence();
      }

      if (!lmp->kokkos->gpu_aware_flag) {
        k_buf_recv_pair.modify_host();
        k_buf_recv_pair.sync<DeviceType>();
      }
      k_buf_tmp = k_buf_recv_pair;
    } else k_buf_tmp = k_buf_send_pair;

    // unpack buffer

    pairKKBase->unpack_forward_comm_kokkos(recvnum[iswap],firstrecv[iswap],k_buf_tmp);
  }
}
'''
_EXPECTED_DEVICE_REVERSE = r'''void CommKokkos::reverse_comm_device(Pair *pair, int size)
{
  int iswap,n,nsize;
  MPI_Request request;
  DAT::tdual_double_1d k_buf_tmp;

  KokkosBase* pairKKBase = dynamic_cast<KokkosBase*>(pair);

  if (size) nsize = size;
  else nsize = MAX(pair->comm_reverse, pair->comm_reverse_off);

  int nmax = max_buf_pair;

  // styles reach this entry point directly as well as through the dispatcher
  // above, and only the dispatcher syncs the send list.  With the atom
  // communication on the host the borders build writes the list on the host,
  // so without this the device copy is whatever it last held: a fresh view of
  // zeros right after a resize, or an earlier neighbor build's swap lists
  k_sendlist.sync<DeviceType>();

  for (iswap = 0; iswap < nswap; iswap++) {
    nmax = MAX(nmax,nsize*sendnum[iswap]);
    nmax = MAX(nmax,nsize*recvnum[iswap]);
  }
  if (nmax > max_buf_pair)
    grow_buf_pair(nmax);

  for (iswap = nswap-1; iswap >= 0; iswap--) {

    // pack buffer

    n = pairKKBase->pack_reverse_comm_kokkos(recvnum[iswap],firstrecv[iswap],k_buf_send_pair);

    // exchange with another proc
    // if self, set recv buffer to send buffer

    double* buf_send_pair;
    double* buf_recv_pair;
    if (lmp->kokkos->gpu_aware_flag) {
      buf_send_pair = k_buf_send_pair.view<DeviceType>().data();
      buf_recv_pair = k_buf_recv_pair.view<DeviceType>().data();
    } else {
      k_buf_send_pair.modify<DeviceType>();
      k_buf_send_pair.sync_host();
      buf_send_pair = k_buf_send_pair.view_host().data();
      buf_recv_pair = k_buf_recv_pair.view_host().data();
    }

    if (sendproc[iswap] != me) {
      // the buffer is packed before the MPI calls, so one fence covers both

      if ((sendnum[iswap]) || (recvnum[iswap]))
        DeviceType().fence();

      if (sendnum[iswap]) {
        MPI_Irecv(buf_recv_pair,nsize*sendnum[iswap],MPI_DOUBLE,sendproc[iswap],0,world,&request);
      }
      if (recvnum[iswap]) {
        MPI_Send(buf_send_pair,n,MPI_DOUBLE,recvproc[iswap],0,world);
      }
      if (sendnum[iswap]) {
        MPI_Wait(&request,MPI_STATUS_IGNORE);
        DeviceType().fence();
      }

      if (!lmp->kokkos->gpu_aware_flag) {
        k_buf_recv_pair.modify_host();
        k_buf_recv_pair.sync<DeviceType>();
      }
      k_buf_tmp = k_buf_recv_pair;
    } else k_buf_tmp = k_buf_send_pair;

    // unpack buffer

    auto k_sendlist_iswap = Kokkos::subview(k_sendlist,iswap,Kokkos::ALL);
    pairKKBase->unpack_reverse_comm_kokkos(sendnum[iswap],k_sendlist_iswap,
                                       k_buf_tmp);
  }
}
'''

_OPERATIONS = [
    ("comm_brick.cpp", "dynamic per-atom array shared demand",
r'''  if (nsize > maxforward) {
    maxforward = nsize;
    if (maxforward*smax > maxsend) grow_send(maxforward*smax,0);
    if (maxforward*rmax > maxrecv) grow_recv(maxforward*rmax);
  }
''',
r'''  // HPX_KOKKOS_HOST_PAIR_CHANNEL_V1: array consumers use shared scratch.
  if (nsize < 0) error->one(FLERR,"Negative shared array communication width");
  if (nsize > maxforward_shared) {
    const bigint send_words = static_cast<bigint>(nsize)*smax;
    const bigint recv_words = static_cast<bigint>(nsize)*rmax;
    // The matched grow methods multiply by 1.5, then Kokkos additionally
    // pads/rounds by its AtomVec border width. Comm::size_border contains that
    // width plus any velocity/fix fields, so it bounds both layouts.
    if (send_words > MAXSMALLINT || recv_words > MAXSMALLINT
        || (send_words > maxsend && send_words*3/2+static_cast<bigint>(bufextra)+size_border > MAXSMALLINT)
        || (recv_words > maxrecv && recv_words*3/2+static_cast<bigint>(BUFEXTRA)+size_border > MAXSMALLINT))
      error->one(FLERR,"HPX shared array packet exceeds MPI int ABI");
    maxforward = MAX(maxforward,nsize);
    maxforward_shared = nsize;
    if (send_words > maxsend) grow_send(static_cast<int>(send_words),0);
    if (recv_words > maxrecv) grow_recv(static_cast<int>(recv_words));
  }
'''),
    ("comm.h", "shared demand fields",
r'''  int maxforward, maxreverse;     // max # of datums in forward/reverse comm
''',
r'''  int maxforward, maxreverse;     // complete logical communication widths
  // HPX_KOKKOS_HOST_PAIR_CHANNEL_V1: generic shared-buffer consumers only.
  int maxforward_shared = 0, maxreverse_shared = 0;
'''),
    ("comm.h", "shared Pair query",
r''' protected:
  int bordergroup;''',
r''' protected:
  // Non-participating Pair styles keep their complete existing contribution.
  virtual void pair_shared_comm_sizes(class Pair *, int &, int &, int &) const {}
  int bordergroup;'''),
    ("comm.cpp", "complete consumers and newton ordering",
r'''  maxforward = MAX(size_forward,size_border);
  maxreverse = size_reverse;

  if (force->pair) maxforward = MAX(maxforward,force->pair->comm_forward);
  if (force->pair) maxreverse = MAX(maxreverse,force->pair->comm_reverse);

  if (force->bond) maxforward = MAX(maxforward,force->bond->comm_forward);
  if (force->bond) maxreverse = MAX(maxreverse,force->bond->comm_reverse);

  // fixes, computes, and dumps request a reverse communication of their own
  // data and do so regardless of the newton setting, so their requirements
  // are collected separately and are not discarded with newton off below

  int maxreverse_extra = 0;

  for (const auto &fix : fix_list) {
    maxforward = MAX(maxforward, fix->comm_forward);
    maxreverse_extra = MAX(maxreverse_extra, fix->comm_reverse);
  }

  for (const auto &compute : modify->get_compute_list()) {
    maxforward = MAX(maxforward, compute->comm_forward);
    maxreverse_extra = MAX(maxreverse_extra, compute->comm_reverse);
  }

  for (const auto &dump: output->get_dump_list()) {
    maxforward = MAX(maxforward, dump->comm_forward);
    maxreverse_extra = MAX(maxreverse_extra, dump->comm_reverse);
  }

  if (force->newton == 0) maxreverse = 0;
  if (force->pair) maxreverse = MAX(maxreverse,force->pair->comm_reverse_off);
  if (force->bond) maxreverse = MAX(maxreverse,force->bond->comm_reverse_off);
  maxreverse = MAX(maxreverse,maxreverse_extra);

''',
r'''  maxforward = MAX(size_forward,size_border);
  maxreverse = size_reverse;
  maxforward_shared = maxforward;
  maxreverse_shared = maxreverse;

  int pair_forward = 0, pair_reverse = 0, pair_reverse_off = 0;
  if (force->pair) {
    pair_forward = force->pair->comm_forward;
    pair_reverse = force->pair->comm_reverse;
    pair_reverse_off = force->pair->comm_reverse_off;
    pair_shared_comm_sizes(force->pair,pair_forward,pair_reverse,pair_reverse_off);
    maxforward = MAX(maxforward,force->pair->comm_forward);
    maxreverse = MAX(maxreverse,force->pair->comm_reverse);
    maxforward_shared = MAX(maxforward_shared,pair_forward);
    maxreverse_shared = MAX(maxreverse_shared,pair_reverse);
  }

  if (force->bond) {
    maxforward = MAX(maxforward,force->bond->comm_forward);
    maxreverse = MAX(maxreverse,force->bond->comm_reverse);
    maxforward_shared = MAX(maxforward_shared,force->bond->comm_forward);
    maxreverse_shared = MAX(maxreverse_shared,force->bond->comm_reverse);
  }

  // fixes, computes, and dumps request a reverse communication of their own
  // data and do so regardless of the newton setting, so their requirements
  // are collected separately and are not discarded with newton off below

  int maxreverse_extra = 0;

  for (const auto &fix : fix_list) {
    maxforward = MAX(maxforward, fix->comm_forward);
    maxforward_shared = MAX(maxforward_shared, fix->comm_forward);
    maxreverse_extra = MAX(maxreverse_extra, fix->comm_reverse);
  }

  for (const auto &compute : modify->get_compute_list()) {
    maxforward = MAX(maxforward, compute->comm_forward);
    maxforward_shared = MAX(maxforward_shared, compute->comm_forward);
    maxreverse_extra = MAX(maxreverse_extra, compute->comm_reverse);
  }

  for (const auto &dump: output->get_dump_list()) {
    maxforward = MAX(maxforward, dump->comm_forward);
    maxforward_shared = MAX(maxforward_shared, dump->comm_forward);
    maxreverse_extra = MAX(maxreverse_extra, dump->comm_reverse);
  }

  if (force->newton == 0) {
    maxreverse = 0;
    maxreverse_shared = 0;
  }
  if (force->pair) {
    maxreverse = MAX(maxreverse,force->pair->comm_reverse_off);
    maxreverse_shared = MAX(maxreverse_shared,pair_reverse_off);
  }
  if (force->bond) {
    maxreverse = MAX(maxreverse,force->bond->comm_reverse_off);
    maxreverse_shared = MAX(maxreverse_shared,force->bond->comm_reverse_off);
  }
  maxreverse = MAX(maxreverse,maxreverse_extra);
  maxreverse_shared = MAX(maxreverse_shared,maxreverse_extra);

'''),
    ("comm_brick.h", "Pair buffer helpers",
r''' protected:
  int nswap;''',
r''' protected:
  // HPX_KOKKOS_HOST_PAIR_CHANNEL_V1: unchanged loops, explicit scratch owner.
  void forward_comm_pair_buffers(class Pair *, int, double *, double *);
  void reverse_comm_pair_buffers(class Pair *, int, double *, double *);
  int nswap;'''),
    ("comm_brick.cpp", "forward MPI Pair loop",
r'''void CommBrick::forward_comm(Pair *pair, int size)
{
  int iswap,n,nsize;
  double *buf;
  MPI_Request request;

  if (size) nsize = size;
  else nsize = pair->comm_forward;

  for (iswap = 0; iswap < nswap; iswap++) {

    // pack buffer

    n = pair->pack_forward_comm(sendnum[iswap],sendlist[iswap],buf_send,pbc_flag[iswap],pbc[iswap]);

    // exchange with another proc
    // if self, set recv buffer to send buffer

    if (sendproc[iswap] != me) {
      if (recvnum[iswap])
        MPI_Irecv(buf_recv,nsize*recvnum[iswap],MPI_DOUBLE,recvproc[iswap],0,world,&request);
      if (sendnum[iswap])
        MPI_Send(buf_send,n,MPI_DOUBLE,sendproc[iswap],0,world);
      if (recvnum[iswap]) MPI_Wait(&request,MPI_STATUS_IGNORE);
      buf = buf_recv;
    } else buf = buf_send;

    // unpack buffer

    pair->unpack_forward_comm(recvnum[iswap],firstrecv[iswap],buf);
  }
}
''',
r'''// HPX_KOKKOS_HOST_PAIR_CHANNEL_V1: the original swap loop owns both routes.
void CommBrick::forward_comm(Pair *pair, int size)
{
  forward_comm_pair_buffers(pair,size,buf_send,buf_recv);
}

void CommBrick::forward_comm_pair_buffers(Pair *pair, int size, double *send_buffer, double *recv_buffer)
{
  int iswap,n,nsize;
  double *buf;
  MPI_Request request;

  if (size) nsize = size;
  else nsize = pair->comm_forward;

  for (iswap = 0; iswap < nswap; iswap++) {

    // pack buffer

    n = pair->pack_forward_comm(sendnum[iswap],sendlist[iswap],send_buffer,pbc_flag[iswap],pbc[iswap]);

    // exchange with another proc
    // if self, set recv buffer to send buffer

    if (sendproc[iswap] != me) {
      if (recvnum[iswap])
        MPI_Irecv(recv_buffer,nsize*recvnum[iswap],MPI_DOUBLE,recvproc[iswap],0,world,&request);
      if (sendnum[iswap])
        MPI_Send(send_buffer,n,MPI_DOUBLE,sendproc[iswap],0,world);
      if (recvnum[iswap]) MPI_Wait(&request,MPI_STATUS_IGNORE);
      buf = recv_buffer;
    } else buf = send_buffer;

    // unpack buffer

    pair->unpack_forward_comm(recvnum[iswap],firstrecv[iswap],buf);
  }
}
'''),
    ("comm_brick.cpp", "reverse MPI Pair loop",
r'''void CommBrick::reverse_comm(Pair *pair, int size)
{
  int iswap,n,nsize;
  double *buf;
  MPI_Request request;

  if (size) nsize = size;
  else nsize = MAX(pair->comm_reverse,pair->comm_reverse_off);

  for (iswap = nswap-1; iswap >= 0; iswap--) {

    // pack buffer

    n = pair->pack_reverse_comm(recvnum[iswap],firstrecv[iswap],buf_send);

    // exchange with another proc
    // if self, set recv buffer to send buffer

    if (sendproc[iswap] != me) {
      if (sendnum[iswap])
        MPI_Irecv(buf_recv,nsize*sendnum[iswap],MPI_DOUBLE,sendproc[iswap],0,world,&request);
      if (recvnum[iswap])
        MPI_Send(buf_send,n,MPI_DOUBLE,recvproc[iswap],0,world);
      if (sendnum[iswap]) MPI_Wait(&request,MPI_STATUS_IGNORE);
      buf = buf_recv;
    } else buf = buf_send;

    // unpack buffer

    pair->unpack_reverse_comm(sendnum[iswap],sendlist[iswap],buf);
  }
}
''',
r'''// HPX_KOKKOS_HOST_PAIR_CHANNEL_V1: the original swap loop owns both routes.
void CommBrick::reverse_comm(Pair *pair, int size)
{
  reverse_comm_pair_buffers(pair,size,buf_send,buf_recv);
}

void CommBrick::reverse_comm_pair_buffers(Pair *pair, int size, double *send_buffer, double *recv_buffer)
{
  int iswap,n,nsize;
  double *buf;
  MPI_Request request;

  if (size) nsize = size;
  else nsize = MAX(pair->comm_reverse,pair->comm_reverse_off);

  for (iswap = nswap-1; iswap >= 0; iswap--) {

    // pack buffer

    n = pair->pack_reverse_comm(recvnum[iswap],firstrecv[iswap],send_buffer);

    // exchange with another proc
    // if self, set recv buffer to send buffer

    if (sendproc[iswap] != me) {
      if (sendnum[iswap])
        MPI_Irecv(recv_buffer,nsize*sendnum[iswap],MPI_DOUBLE,sendproc[iswap],0,world,&request);
      if (recvnum[iswap])
        MPI_Send(send_buffer,n,MPI_DOUBLE,recvproc[iswap],0,world);
      if (sendnum[iswap]) MPI_Wait(&request,MPI_STATUS_IGNORE);
      buf = recv_buffer;
    } else buf = send_buffer;

    // unpack buffer

    pair->unpack_reverse_comm(sendnum[iswap],sendlist[iswap],buf);
  }
}
'''),
    ("comm_brick.cpp", "host borders demand",
r'''  int max = MAX(maxforward*smax,maxreverse*rmax);
  if (max > maxsend) grow_send(max,0);
  max = MAX(maxforward*rmax,maxreverse*smax);
  if (max > maxrecv) grow_recv(max);
''',
r'''  int max = MAX(maxforward_shared*smax,maxreverse_shared*rmax);
  if (max > maxsend) grow_send(max,0);
  max = MAX(maxforward_shared*rmax,maxreverse_shared*smax);
  if (max > maxrecv) grow_recv(max);
'''),
    ("KOKKOS/comm_kokkos.cpp", "device borders demand",
r'''  int max = MAX(maxforward*smax,maxreverse*rmax);
  if (max > maxsend) grow_send_kokkos(max,0);
  max = MAX(maxforward*rmax,maxreverse*smax);
  if (max > maxrecv) grow_recv_kokkos(max);
''',
r'''  int max = MAX(maxforward_shared*smax,maxreverse_shared*rmax);
  if (max > maxsend) grow_send_kokkos(max,0);
  max = MAX(maxforward_shared*rmax,maxreverse_shared*smax);
  if (max > maxrecv) grow_recv_kokkos(max);
'''),
    ("KOKKOS/comm_kokkos.h", "capability header",
r'''#include "kokkos_type.h"
''',
r'''#include "kokkos_type.h"

#define LMP_HPX_HOST_PAIR_CHANNEL_API 1
#include <cstdint>
#include <vector>
'''),
    ("KOKKOS/comm_kokkos.h", "capability POD",
r'''namespace LAMMPS_NS {
''',
r'''namespace LAMMPS_NS {

// HPX_KOKKOS_HOST_PAIR_CHANNEL_V1: optional current-Pair capability, no registry.
class Pair;
struct HpxHostPairChannelV1 {
  Pair *owner = nullptr;
  int abi = 1;
  int enabled = 0;
  int keep_shared_for_audit = 0;
  int audit_reference_active = 0;
  int retire_device_packets = 0;
};
struct HpxHostPairBufferStatsV1 {
  int logical_forward = 0, logical_reverse = 0;
  int shared_forward = 0, shared_reverse = 0;
  std::uint64_t send_device_bytes = 0, recv_device_bytes = 0;
  std::uint64_t pair_send_device_bytes = 0, pair_recv_device_bytes = 0;
  std::uint64_t host_send_bytes = 0, host_recv_bytes = 0;
  std::uint64_t packet_max = 0, send_rows = 0, receive_rows = 0, packets = 0;
  int audit_shared_ready = 0;
  int pair_capacity_words = 0, pair_send_has_data = 0, pair_recv_has_data = 0;
};

'''),
    ("KOKKOS/comm_kokkos.h", "public scratch and receipt methods",
r'''  void init() override;
''',
r'''  void init() override;
  void hpx_retire_pair_device_scratch(class Pair *);
  HpxHostPairBufferStatsV1 hpx_host_pair_buffer_stats(class Pair *) const;
'''),
    ("KOKKOS/comm_kokkos.h", "host scratch ownership",
r''' protected:
  DAT::tdual_int_2d_lr k_sendlist;''',
r''' protected:
  void pair_shared_comm_sizes(class Pair *, int &, int &, int &) const override;
  const HpxHostPairChannelV1 *hpx_host_pair_channel(class Pair *) const;
  void hpx_prepare_host_pair_scratch(class Pair *, int, bool);
  void hpx_validate_device_pair_scratch(class Pair *, int, bool) const;
  std::vector<double> hpx_host_pair_send, hpx_host_pair_recv;
  DAT::tdual_int_2d_lr k_sendlist;'''),
    ("KOKKOS/comm_kokkos.cpp", "scratch integer includes",
r'''#include <Kokkos_Sort.hpp>
''',
r'''#include <Kokkos_Sort.hpp>
#include <algorithm>
#include <limits>
'''),
    ("KOKKOS/comm_kokkos.cpp", "Host forward dispatch",
r'''    k_sendlist.sync_host();
    CommBrick::forward_comm(pair, size);
''',
r'''    k_sendlist.sync_host();
    const auto *channel = hpx_host_pair_channel(pair);
    if (channel && !channel->audit_reference_active) {
      hpx_prepare_host_pair_scratch(pair,size,false);
      forward_comm_pair_buffers(pair,size,hpx_host_pair_send.data(),hpx_host_pair_recv.data());
    } else CommBrick::forward_comm(pair,size);
'''),
    ("KOKKOS/comm_kokkos.cpp", "Host reverse dispatch",
r'''    k_sendlist.sync_host();
    CommBrick::reverse_comm(pair, size);
''',
r'''    k_sendlist.sync_host();
    const auto *channel = hpx_host_pair_channel(pair);
    if (channel && !channel->audit_reference_active) {
      hpx_prepare_host_pair_scratch(pair,size,true);
      reverse_comm_pair_buffers(pair,size,hpx_host_pair_send.data(),hpx_host_pair_recv.data());
    } else CommBrick::reverse_comm(pair,size);
'''),
    ("KOKKOS/comm_kokkos.cpp", "checked private Device forward admission",
r'''    k_sendlist.sync_device();
    forward_comm_device<LMPDeviceType>(pair, size);
''',
r'''    hpx_validate_device_pair_scratch(pair,size,false);
    k_sendlist.sync_device();
    forward_comm_device<LMPDeviceType>(pair, size);
'''),
    ("KOKKOS/comm_kokkos.cpp", "checked private Device reverse admission",
r'''    k_sendlist.sync_device();
    reverse_comm_device<LMPDeviceType>(pair, size);
''',
r'''    hpx_validate_device_pair_scratch(pair,size,true);
    k_sendlist.sync_device();
    reverse_comm_device<LMPDeviceType>(pair, size);
'''),
    ("KOKKOS/comm_kokkos.cpp", "current capability and host implementation",
r'''void CommKokkos::forward_comm(Pair *pair, int size)
''',
r'''// HPX_KOKKOS_HOST_PAIR_CHANNEL_V1
const HpxHostPairChannelV1 *CommKokkos::hpx_host_pair_channel(Pair *pair) const
{
  // Query the current force owner, never an address-based registration list.
  if (!pair || pair != force->pair) return nullptr;
  int dimension = -1;
  auto *value = static_cast<HpxHostPairChannelV1 *>(
      pair->extract("hpx_native_host_pair_channel_v1",dimension));
  if (!value) return nullptr;
  // A disabled capability can be exposed by an enclosing hybrid's extract.
  // It makes no claim on the current Pair's buffers or lifecycle.
  if (!value->enabled) return nullptr;
  if (dimension != 0 || value->abi != 1 || value->owner != pair)
    error->one(FLERR,"Invalid HPX host Pair channel capability");
  if (value->audit_reference_active && !value->keep_shared_for_audit)
    error->one(FLERR,"HPX GPU reference audit has no shared-buffer reservation");
  return value;
}

void CommKokkos::pair_shared_comm_sizes(Pair *pair,int &forward,int &reverse,int &reverse_off) const
{
  const auto *channel = hpx_host_pair_channel(pair);
  if (channel && !channel->keep_shared_for_audit) {
    forward = 0;
    reverse = reverse_off = 3;
  }
}

void CommKokkos::hpx_retire_pair_device_scratch(Pair *pair)
{
  if (!hpx_host_pair_channel(pair)) return;
  // A self-swap's last unpack can still be asynchronous.
  Kokkos::fence();
  k_buf_send_pair = DAT::tdual_double_1d();
  k_buf_recv_pair = DAT::tdual_double_1d();
  max_buf_pair = 0;
  if (k_buf_send_pair.view_device().data() || k_buf_recv_pair.view_device().data()
      || k_buf_send_pair.view_device().span() || k_buf_recv_pair.view_device().span())
    error->one(FLERR,"HPX Device Pair scratch retirement left a live alias");
}

void CommKokkos::hpx_prepare_host_pair_scratch(Pair *pair,int size,bool reverse)
{
  const auto *channel = hpx_host_pair_channel(pair);
  if (!channel || channel->audit_reference_active)
    error->one(FLERR,"Invalid HPX independent host Pair scratch request");
  Kokkos::fence();
  if (channel->retire_device_packets) hpx_retire_pair_device_scratch(pair);
  const int width = size ? size : reverse
      ? MAX(pair->comm_reverse,pair->comm_reverse_off) : pair->comm_forward;
  const int declared = reverse ? MAX(pair->comm_reverse,pair->comm_reverse_off) : pair->comm_forward;
  if (width <= 0 || width > declared)
    error->one(FLERR,"Invalid HPX host Pair packet width");
  int64_t send_words = 0, recv_words = 0;
  for (int iswap=0; iswap<nswap; ++iswap) {
    if (sendnum[iswap] < 0 || recvnum[iswap] < 0)
      error->one(FLERR,"Negative HPX host Pair packet rows");
    const int64_t outgoing = static_cast<int64_t>(width)*
        (reverse ? recvnum[iswap] : sendnum[iswap]);
    const int64_t incoming = static_cast<int64_t>(width)*
        (reverse ? sendnum[iswap] : recvnum[iswap]);
    if (outgoing > std::numeric_limits<int>::max() || incoming > std::numeric_limits<int>::max())
      error->one(FLERR,"HPX host Pair packet exceeds MPI int ABI");
    send_words = std::max(send_words,outgoing);
    recv_words = std::max(recv_words,incoming);
  }
  // Scratch is pageable and quiescent between synchronous swap loops.
  // Free before grow rather than retaining old+new wide host allocations.
  if (static_cast<uint64_t>(send_words) > hpx_host_pair_send.size()) {
    std::vector<double>().swap(hpx_host_pair_send);
    hpx_host_pair_send.resize(static_cast<size_t>(send_words));
  }
  if (static_cast<uint64_t>(recv_words) > hpx_host_pair_recv.size()) {
    std::vector<double>().swap(hpx_host_pair_recv);
    hpx_host_pair_recv.resize(static_cast<size_t>(recv_words));
  }
}

void CommKokkos::hpx_validate_device_pair_scratch(Pair *pair,int size,bool reverse) const
{
  if (!hpx_host_pair_channel(pair)) return;
  const int declared = reverse ? MAX(pair->comm_reverse,pair->comm_reverse_off) : pair->comm_forward;
  const int width = size ? size : declared;
  if (width <= 0 || width > declared)
    error->one(FLERR,"Invalid HPX Device Pair packet width");
  int64_t required = 0;
  for (int iswap=0; iswap<nswap; ++iswap) {
    if (sendnum[iswap] < 0 || recvnum[iswap] < 0)
      error->one(FLERR,"Negative HPX Device Pair packet rows");
    const int64_t rows = MAX(sendnum[iswap],recvnum[iswap]);
    required = std::max(required,rows*width);
  }
  // The matched original grow_buf_pair uses the exact factor 1.5. Keep its
  // actual buffers and MPI loops unchanged, and reject signed-int overflow
  // before its old width*rows or resize expression can overflow.
  if (required > std::numeric_limits<int>::max()
      || (required > max_buf_pair && required*3/2 > std::numeric_limits<int>::max()))
    error->one(FLERR,"HPX Device Pair packet exceeds MPI int ABI");
}

HpxHostPairBufferStatsV1 CommKokkos::hpx_host_pair_buffer_stats(Pair *pair) const
{
  HpxHostPairBufferStatsV1 result;
  if (!pair || pair != force->pair) return result;
  const auto *channel = hpx_host_pair_channel(pair);
  result.logical_forward = maxforward;
  result.logical_reverse = maxreverse;
  result.shared_forward = maxforward_shared;
  result.shared_reverse = maxreverse_shared;
  result.send_device_bytes = k_buf_send.view_device().span()*sizeof(double);
  result.recv_device_bytes = k_buf_recv.view_device().span()*sizeof(double);
  result.pair_send_device_bytes = k_buf_send_pair.view_device().span()*sizeof(double);
  result.pair_recv_device_bytes = k_buf_recv_pair.view_device().span()*sizeof(double);
  result.pair_capacity_words = max_buf_pair;
  result.pair_send_has_data = k_buf_send_pair.view_device().data() != nullptr;
  result.pair_recv_has_data = k_buf_recv_pair.view_device().data() != nullptr;
  result.host_send_bytes = hpx_host_pair_send.capacity()*sizeof(double);
  result.host_recv_bytes = hpx_host_pair_recv.capacity()*sizeof(double);
  result.packets = static_cast<std::uint64_t>(nswap);
  std::uint64_t largest_send = 0, largest_recv = 0;
  for (int iswap=0; iswap<nswap; ++iswap) {
    if (sendnum[iswap] < 0 || recvnum[iswap] < 0)
      error->one(FLERR,"Negative HPX host Pair packet rows");
    const auto send = static_cast<std::uint64_t>(sendnum[iswap]);
    const auto recv = static_cast<std::uint64_t>(recvnum[iswap]);
    if (result.send_rows > UINT64_MAX-send || result.receive_rows > UINT64_MAX-recv)
      error->one(FLERR,"HPX host Pair packet metadata overflows uint64");
    result.send_rows += send;
    result.receive_rows += recv;
    largest_send = std::max(largest_send,send);
    largest_recv = std::max(largest_recv,recv);
  }
  result.packet_max = std::max(largest_send,largest_recv);
  const std::uint64_t send_words = std::max(static_cast<std::uint64_t>(maxforward)*largest_send,
                                           static_cast<std::uint64_t>(maxreverse)*largest_recv);
  const std::uint64_t recv_words = std::max(static_cast<std::uint64_t>(maxforward)*largest_recv,
                                           static_cast<std::uint64_t>(maxreverse)*largest_send);
  result.audit_shared_ready = channel && channel->keep_shared_for_audit
      && send_words <= result.send_device_bytes/sizeof(double)
      && recv_words <= result.recv_device_bytes/sizeof(double);
  return result;
}

void CommKokkos::forward_comm(Pair *pair, int size)
'''),
]


def _function(text, signature):
    if text.count(signature) != 1:
        raise ValueError(f"Cannot apply {PATCH_ID}: expected one {signature}")
    begin = text.index(signature)
    end = text.find("\n}\n", begin)
    if end < 0:
        raise ValueError(f"Cannot apply {PATCH_ID}: missing function boundary")
    return text[begin:end+3]


def _substitute(text, before, after, label):
    if after in text:
        if text.count(after) != 1 or before in text.replace(after, "", 1):
            raise ValueError(f"Cannot apply {PATCH_ID}: ambiguous patched {label}")
        return text, True
    if text.count(before) != 1:
        raise ValueError(f"Cannot apply {PATCH_ID}: unmatched {label}")
    return text.replace(before, after, 1), False


def plan_kokkos_host_pair_channel_patch(root):
    root = Path(root)
    version = (root/"src/version.h").read_text()
    found = []
    for key in ("LAMMPS_VERSION", "LAMMPS_UPDATE"):
        values = re.findall(r'^\s*#define\s+'+key+r'\s+"([^"\n]+)"\s*$',version,re.M)
        if len(values) != 1:
            raise ValueError(f"Cannot apply {PATCH_ID}: missing {key}")
        found.append(values[0])
    if tuple(found) != _PROFILE:
        raise ValueError(f"Cannot apply {PATCH_ID}: unsupported LAMMPS source profile {tuple(found)!r}")
    files = sorted({item[0] for item in _OPERATIONS})
    original = {name: (root/"src"/name).read_text() for name in files}
    candidate = dict(original)
    private = candidate["KOKKOS/comm_kokkos.cpp"]
    if any(candidate[name].count("static constexpr double BUFFACTOR = 1.5;\n") != 1
           for name in ("KOKKOS/comm_kokkos.cpp","comm_brick.cpp")):
        raise ValueError(f"Cannot apply {PATCH_ID}: unknown private packet growth factor")
    for signature, expected in (
            ("void CommKokkos::forward_comm_device(Pair *pair, int size)", _EXPECTED_DEVICE_FORWARD),
            ("void CommKokkos::reverse_comm_device(Pair *pair, int size)", _EXPECTED_DEVICE_REVERSE)):
        if _function(private,signature) != expected:
            raise ValueError(f"Cannot apply {PATCH_ID}: unknown private device Pair transport")
    states = []
    for name, label, before, after in _OPERATIONS:
        candidate[name], patched = _substitute(candidate[name],before,after,label)
        states.append(patched)
    if any(states) and not all(states):
        raise ValueError(f"Cannot apply {PATCH_ID}: partial patch; inspect the source before retrying")
    changes = {root/"src"/name: value.encode() for name,value in candidate.items()
               if value != original[name]}
    return changes, dict(patch_id=PATCH_ID,profile="kokkos_2026_update1",
        status="planned" if changes else "already_applied", files=[str(p.relative_to(root)) for p in changes],
        logical_pair_widths_preserved=True, atom_and_other_consumers_preserved=True,
        original_mpi_loops_preserved=True, private_device_pair_transport_unchanged=True)

