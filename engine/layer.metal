#include <metal_stdlib>
using namespace metal;

kernel void run_layer(device const float* weights [[buffer(0)]],
                      device const float* biases [[buffer(1)]],
                      device const float* x [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      constant uint& inputs [[buffer(4)]],
                      uint row [[thread_position_in_grid]]) {
    float total = biases[row];
    for (uint col = 0; col < inputs; col++) {
        total += weights[row * inputs + col] * x[col];
    }
    out[row] = total;
}