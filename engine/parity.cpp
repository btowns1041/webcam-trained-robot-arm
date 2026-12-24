#include <iostream>

#include "policy.h"

int main() {
    Policy policy = load_policy("checkpoints/policy.bin");

    std::ifstream file("checkpoints/samples.bin", std::ios::binary);
    if (!file) {
        std::cout << "could not open checkpoints/samples.bin\n";
        return 1;
    }

    int count = read_int(file);
    std::vector<float> all_obs = read_floats(file, count * 11);
    std::vector<float> all_answers = read_floats(file, count * 40);
    std::cout << "samples: " << count << "\n";

    std::vector<float> obs(all_obs.begin(), all_obs.begin() + 11);
    std::vector<float> out = run_policy(policy, obs);

    for (int i = 0; i < 4; i++) {
        std::cout << "C++ " << out[i] << "    PyTorch " << all_answers[i] << "\n";
    }
    return 0;
}