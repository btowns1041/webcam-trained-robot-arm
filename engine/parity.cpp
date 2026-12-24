#include <algorithm>
#include <cmath>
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

    const float tolerance = 0.00001f;
    float biggest = 0.0f;
    int wrong = 0;

    for (int s = 0; s < count; s++) {
        auto start = all_obs.begin() + s * 11;
        std::vector<float> obs(start, start + 11);
        std::vector<float> out = run_policy(policy, obs);
     
    
        for (int i = 0; i < 40; i++) {
            float difference = std::abs(out[i] - all_answers[s * 40 + i]);
            biggest = std::max(biggest, difference);
            if (!(difference <= tolerance)) {
                wrong++;
            }
        }
    }
        std::cout << "biggest difference: " << biggest << "\n";
    std::cout << "wrong answers: " << wrong << "\n";

    if (count > 0 && wrong == 0) {
        std::cout << "PASS\n";
        return 0;
    }
    std::cout << "FAIL\n";
    return 1;
}