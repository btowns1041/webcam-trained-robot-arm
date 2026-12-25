#include <cmath>
#include <iostream>

#include "gpu.h"

int main() {
    Layer small;
    small.inputs = 3;
    small.outputs = 2;
    small.weights = {1.0f, 2.0f, 3.0f,
                     4.0f, 5.0f, 6.0f};
    small.biases = {0.5f, -1.0f};

    Policy tiny;
    tiny.mean = {0.0f, 0.0f, 0.0f};
    tiny.std_dev = {1.0f, 1.0f, 1.0f};
    tiny.layers = {small};

    std::vector<float> two_inputs = {1.0f, 2.0f, -1.0f,
                                     0.0f, 1.0f, 0.0f};

    Gpu gpu = start_gpu();
    std::vector<float> out = run_policy_gpu(send_policy(gpu, tiny), two_inputs);
    std::cout << "input 1: " << out[0] << ", " << out[1] << "\n";
    std::cout << "input 2: " << out[2] << ", " << out[3] << "\n";

    Policy policy = load_policy("checkpoints/policy.bin");
    GpuPolicy gpu_policy = send_policy(gpu, policy);

    std::ifstream file("checkpoints/samples.bin", std::ios::binary);
    int count = read_int(file);
    std::vector<float> all_obs = read_floats(file, count * 11);
    std::vector<float> gpu_out = run_policy_gpu(gpu_policy, all_obs);

    float biggest = 0.0f;
    for (int s = 0; s < count; s++) {
        auto start = all_obs.begin() + s * 11;
        std::vector<float> cpu_out = run_policy(policy, std::vector<float>(start, start + 11));
        for (int i = 0; i < 40; i++) {
            biggest = std::max(biggest, std::abs(cpu_out[i] - gpu_out[s * 40 + i]));
        }
    }
    std::cout << "samples: " << count << "\n";
    std::cout << "biggest difference from C++: " << biggest << "\n";
    return 0;
}
