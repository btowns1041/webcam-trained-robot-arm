#include <cmath>
#include <iostream>

#include "gpu.h"

int main() {
    GpuPolicy policy = send_policy(start_gpu(), load_policy("checkpoints/policy.bin"));

    std::ifstream file("checkpoints/samples.bin", std::ios::binary);
    if (!file) {
        std::cout << "could not open checkpoints/samples.bin\n";
        return 1;
    }

    int count = read_int(file);
    std::vector<float> all_obs = read_floats(file, count * 11);
    std::vector<float> all_answers = read_floats(file, count * 40);
    std::cout << "samples: " << count << "\n";

    std::vector<float> out = run_policy_gpu(policy, all_obs);

    const float tolerance = 0.00001f;
    float biggest = 0.0f;
    int wrong = 0;
    for (size_t i = 0; i < all_answers.size(); i++) {
        float difference = std::abs(out[i] - all_answers[i]);
        biggest = std::max(biggest, difference);
        if (!(difference <= tolerance)) {
            wrong++;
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
