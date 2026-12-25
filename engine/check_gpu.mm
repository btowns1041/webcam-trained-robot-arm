#include <iostream>

#include "gpu.h"

int main() {
    Layer small;
    small.inputs = 3;
    small.outputs = 2;
    small.weights = {1.0f, 2.0f, 3.0f,
                     4.0f, 5.0f, 6.0f};
    small.biases = {0.5f, -1.0f};
    std::vector<float> x = {1.0f, 2.0f, -1.0f};

    Gpu gpu = start_gpu();
    std::vector<float> cpu_out = run_layer(small, x);
    std::vector<float> gpu_out = run_layer_gpu(gpu, small, x);
    std::cout << "CPU: " << cpu_out[0] << ", " << cpu_out[1] << "\n";
    std::cout << "GPU: " << gpu_out[0] << ", " << gpu_out[1] << "\n";
    return 0;
}