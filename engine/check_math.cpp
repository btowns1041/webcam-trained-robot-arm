#include <iostream>

#include "policy.h"

int main() {
    Layer small;
    small.inputs = 3;
    small.outputs = 2;
    small.weights = {1.0f, 2.0f, 3.0f,
                     4.0f, 5.0f, 6.0f};
    small.biases = {0.5f, -1.0f};

    std::vector<float> x = {1.0f, 2.0f, -1.0f};
    std::vector<float> out = run_layer(small, x);
    std::cout << out[0] << ", " << out[1] << "\n";
    return 0;
}