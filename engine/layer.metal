#include <metal_stdlib>
using namespace metal;

struct LayerInfo {
    uint inputs;
    uint outputs;
    uint use_relu;
};

kernel void normalize_obs(device const float* obs [[buffer(0)]],
                          device const float* mean [[buffer(1)]],
                          device const float* std_dev [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant uint& inputs [[buffer(4)]],
                          uint2 spot [[thread_position_in_grid]]) {
    uint col = spot.x;
    uint sample = spot.y;
    uint i = sample * inputs + col;
    out[i] = (obs[i] - mean[col]) / std_dev[col];
}

kernel void run_layer(device const float* weights [[buffer(0)]],
                      device const float* biases [[buffer(1)]],
                      device const float* x [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant LayerInfo& info [[buffer(4)]],
                      uint2 spot [[thread_position_in_grid]]) {
    uint row = spot.x;
    uint sample = spot.y;
    device const float* my_weights = weights + row * info.inputs;
    device const float* my_x = x + sample * info.inputs;

    float4 totals = 0.0f;
    uint col = 0;
    for (; col + 4 <= info.inputs; col += 4) {
        float4 w = float4(*(device const packed_float4*)(my_weights + col));
        float4 v = float4(*(device const packed_float4*)(my_x + col));
        totals += w * v;
    }
    float total = biases[row] + totals.x + totals.y + totals.z + totals.w;
    for (; col < info.inputs; col++) {
        total += my_weights[col] * my_x[col];
    }
    if (info.use_relu && total < 0.0f) {
        total = 0.0f;
    }
    out[sample * info.outputs + row] = total;
}
