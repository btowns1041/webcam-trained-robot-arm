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

extern "C" void engine_run(const float* obs, float* out) {
    std::vector<float> x(obs, obs + 11);
    std::vector<float> answer = run_policy(loaded_policy, x);
    for (int i = 0; i < 40; i++) {
        out[i] = answer[i];
    }
}