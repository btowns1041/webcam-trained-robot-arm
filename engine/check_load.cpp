#include <iostream>

#include "policy.h"

int main() {
    Policy policy = load_policy("checkpoints/policy.bin");

    for (const Layer& layer : policy.layers) {
        std::cout << layer.inputs << " -> " << layer.outputs << ": "
                  << layer.weights.size() << " weights, "
                  << layer.biases.size() << " biases\n";
    }

    std::cout << "first mean: " << policy.mean[0] << "\n";
    std::cout << "first weight: " << policy.layers[0].weights[0] << "\n";
    std::cout << "last bias: " << policy.layers[2].biases[39] << "\n";
    return 0;
}