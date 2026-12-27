"""FP32 packed per-(batch,anchor,channel) feature sampling; compatible with Metal and CUDA."""

import torch

BODY = r"""
    const int channel=idx%CHANNELS;
    const int anchor=idx/CHANNELS;
    const int n=anchor/ANCHORS;
    float total=0.0f;
    for (int c=0; c<CAMS; ++c) {
        float sums[LEVELS]={0.0f};
        for (int p=0; p<POINTS; ++p) {
            const int item=(anchor*POINTS+p)*CAMS+c;
            if (xy[item*LEVELS*2]<-1.0f) continue;
            for (int level=0; level<LEVELS; ++level) {
                const int size=c*LEVELS+level;
                const int h=shapes[2*size], w=shapes[2*size+1];
                const float fx=xy[(item*LEVELS+level)*2];
                const float fy=xy[(item*LEVELS+level)*2+1];
                const int x=int(floor(fx)), y=int(floor(fy));
                const float dx=fx-float(x),dy=fy-float(y);
                const int start=(n*SPATIAL+offsets[size])*CHANNELS+channel;
                float sampleValue=0.0f;
                for(int iy=0;iy<=1;++iy) {
                    if(y+iy<0 || y+iy>=h) continue;
                    for(int ix=0;ix<=1;++ix) {
                        if(x+ix<0 || x+ix>=w) continue;
                        const float mixWeight=(ix?dx:1.0f-dx)*(iy?dy:1.0f-dy);
                        sampleValue+=inputMap[start+((y+iy)*w+x+ix)*CHANNELS]*mixWeight;
                    }
                }
                sums[level]+=sampleValue*weights[(item*LEVELS+level)*GROUPS+channel/(CHANNELS/GROUPS)];
            }
        }
        for (int level=0;level<LEVELS;++level) total+=sums[level];
    }
    output[idx]=total;
"""
METAL = r"""
#include <metal_stdlib>
using namespace metal;
kernel void aggregate(device float* output, device const float* inputMap, device const int* shapes,
                      device const int* offsets, device const float* xy, device const float* weights,
                      uint idx [[thread_position_in_grid]]) {
"""
CUDA = r"""
#include <cuda_runtime.h>
extern "C" __global__ void aggregate(float* output, const float* inputMap, const int* shapes,
                       const int* offsets, const float* xy, const float* weights, int count) {
    const int idx=blockDim.x*blockIdx.x+threadIdx.x;
    if (idx>=count) return;
"""


class FusedAggregation:
    def __init__(self, device):
        self.device = device
        self.compiled = {}
        self.layout = None

    def _kernel(self, dims):
        if dims not in self.compiled:
            names = ("ANCHORS", "POINTS", "CAMS", "LEVELS", "GROUPS", "SPATIAL", "CHANNELS")
            macros = "".join(f"#define {k} {int(v)}\n" for k, v in zip(names, dims, strict=True))
            if self.device == "mps":
                shader = torch.mps.compile_shader(macros + METAL + BODY + "}\n")
                self.compiled[dims] = shader
            elif self.device == "cuda":
                import cupy

                self.compiled[dims] = cupy.RawKernel(
                    macros + CUDA + BODY + "}\n", "aggregate", options=("--fmad=false",)
                )
            else:
                raise ValueError("unsupported fused target")
        return self.compiled[dims]

    def __call__(self, flat, shapes, starts, locations, weights):
        if locations.ndim != 5 or weights.ndim != 6 or flat.ndim != 3:
            raise ValueError("invalid sampling inputs")
        batch, anchors, points, cams, xy = locations.shape
        levels, groups = weights.shape[-2:]
        channels = flat.shape[-1]
        if (
            batch != 1
            or flat.shape[0] != batch
            or xy != 2
            or groups <= 0
            or channels % groups
            or weights.shape != (batch, anchors, points, cams, levels, groups)
            or shapes.shape != (cams, levels, 2)
            or starts.shape != (cams, levels)
            or not 1 <= levels <= 8
            or not all(0 < x.numel() < 2**31 for x in (locations, weights, flat))
            or flat.device.type != self.device
            or any(v.dtype != torch.float32 for v in (flat, locations, weights))
            or shapes.dtype != torch.int32
            or starts.dtype != torch.int32
        ):
            raise ValueError("invalid sampling inputs")
        dims = (anchors, points, cams, levels, groups, flat.shape[1], channels)
        if locations.numel() * levels >= 2**31 or batch * anchors * channels >= 2**31:
            raise ValueError("invalid output size")
        out = flat.new_empty(batch, anchors, channels)
        table = shapes.cpu().tolist()
        offsets = starts.cpu().tolist()
        for c in range(cams):
            for level in range(levels):
                h, w = table[c][level]
                pos = offsets[c][level]
                if not (h > 0 and w > 0 and 0 <= pos <= flat.shape[1] - h * w):
                    raise ValueError("out-of-bounds feature pyramid")
        key = (flat.device, table, offsets)
        if self.layout is None or self.layout[0] != key:
            self.layout = (
                key,
                shapes.to(flat.device, copy=True).contiguous(),
                starts.to(flat.device, copy=True).contiguous(),
            )
        xy = locations.to(flat.device)
        valid = ((xy > 0) & (xy < 1)).all(-1, keepdim=True)
        uv = torch.where(valid, xy * 2 - 1, -3.0)
        if self.device == "mps":
            grid = ((uv.unsqueeze(-2) + 1) * self.layout[1].flip(-1) - 1) * 0.5
        else:
            grid = ((uv.unsqueeze(-2).double() + 1) * self.layout[1].flip(-1) - 1).mul_(0.5).float()
        args = [
            out,
            flat.contiguous(),
            self.layout[1],
            self.layout[2],
            grid.contiguous(),
            weights.to(flat.device).contiguous(),
        ]
        k = self._kernel(dims)
        if self.device == "mps":
            k.aggregate(*args)
        else:
            import cupy
            import numpy as np

            with (
                cupy.cuda.Device(flat.get_device()),
                cupy.cuda.ExternalStream(torch.cuda.current_stream(flat.device).cuda_stream),
            ):
                k(
                    ((out.numel() + 255) // 256,),
                    (256,),
                    tuple(cupy.from_dlpack(x) for x in args) + (np.int32(out.numel()),),
                )
        return out.to(locations.device)
