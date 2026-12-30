# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional SM80 forward schedule for the frozen OMat receiver warp.

The 65 angular scalars occupy 16 float4 packs and a scalar tail. Four
warps each stage 30 incidences and their signed 64-bit routes, using
32160 shared bytes per block. The measured SM80 kernel used 96 registers
and 8 local bytes per thread at five resident blocks per SM. Resource
usage is compiler dependent. This schedule leaves the adjoint unchanged.
"""

import torch

from ..models.generated_cartesian_message import _literal, _sum


def supported(device, layout, columns):
    """Check the actual generated angular forms before choosing a kernel."""
    return (device.type == "cuda" and not torch.version.hip
            and torch.cuda.get_device_capability(device) == (8, 0)
            and angular_layout(layout, columns))


def angular_layout(layout, columns):
    """Verify that only one scalar remains after the sixteen float4s."""
    # Match the shared-expression deduplication in the forward emitter.
    # Keep every coefficient, including very small nonzero entries.
    forms = set()
    for ell, _, inputs, _, base, stride, _, _ in layout:
        for k in range(2*ell+1):
            for i in range(inputs):
                terms = columns[base + i*stride + k]
                if terms:
                    forms.add(_sum(f"{_literal(a)}*h{h}" for h, a in terms))
    return len(forms) == 65


LAUNCH = "__launch_bounds__(128,5) "
CHECK = """    TORCH_CHECK(channels==32 && x.size(0)<=((1LL<<62)-1), "OMat route range");
"""


def receiver_loop(stage, angular, inputs, forward):
    """Retain CSR order and all channels, including lanes 30 and 31.

    Each source is an index in a contiguous N by 512 tensor. A route
    combines twice that source with one incidence parity bit. The edge
    id remains 64-bit for all geometry accesses. The signed coefficient
    offset is already int32 in the static model bank.
    """
    return f"""
    __shared__ float4 angles[4][16][30];
    __shared__ float tail_angle[4][30];
    const int warp=threadIdx.x/32;
    __shared__ int64_t route[4][30];
    const int lane=threadIdx.x%32;
    for (int64_t first=ptr[dst]; first<end; first+=30) {{
        int32_t location=0;
        float xlocal=0.f;
        const int count=end-first < 30 ? int(end-first) : 30;
        int64_t edge, bank;
        load_window<ORDER&1>(arcs+first,J,count,lane,edge,bank);
        if (bank>=0) {{
            const int64_t id=edge>>1;
            location=offsets[bank];
            route[warp][lane]=2*geometry(((edge&1) ? T : S)+id)+(edge&1);
            xlocal=geometry(R+id);
            {stage}
        }} else if (lane<count) {{
            route[warp][lane]=-1;
        }}
        __syncwarp();
        #pragma unroll 1
        for (int slot=0; slot<count; ++slot) {{
            const int64_t arc=route[warp][slot];
            if (arc<0) continue;
            const int64_t address=__shfl_sync(0xffffffff,location,slot);
            const bool reduced=REDUCED && address<0;
            const int64_t plane=plane_offset(address);
            const int64_t src=arc>>1;
            const float sign=!ORIENTED && (arc&1) ? -1.f : 1.f;
            const float r=__shfl_sync(0xffffffff,xlocal,slot);
            {angular}
            {inputs}
            {forward}
        }}
        __syncwarp();
    }}"""
