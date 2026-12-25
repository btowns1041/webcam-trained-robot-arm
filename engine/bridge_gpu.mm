#include <algorithm>
#include <iostream>

#include "gpu.h"

GpuPolicy loaded_policy;

extern "C" int engine_load(const char* path) {
    try {
        loaded_policy = send_policy(start_gpu(), load_policy(path));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}

extern "C" int engine_run_batch(const float* obs, int samples, float* out) {
    try {
        std::vector<float> x(obs, obs + samples * 11);
        std::vector<float> answers = run_policy_gpu(loaded_policy, x);
        std::copy(answers.begin(), answers.end(), out);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
