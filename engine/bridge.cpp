#include <algorithm>
#include <iostream>

#include "policy.h"

Policy loaded_policy;

extern "C" int engine_load(const char* path) {
    try {
        loaded_policy = load_policy(path);
        return 0;
    } catch (const std::exception& error) {
        std::cerr <<error.what() << "\n";
        return 1;
    }
}

extern "C" int engine_run_batch(const float* obs, int samples, float* out) {
    try {
        for (int s = 0; s < samples; s++) {
            std::vector<float> x(obs + s * 11, obs + (s + 1) * 11);
            std::vector<float> answer = run_policy(loaded_policy, x);
            std::copy(answer.begin(), answer.end(), out + s * 40);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
