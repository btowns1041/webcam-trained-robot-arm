#pragma once

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Layer {
    int inputs;
    int outputs;
    std::vector<float> weights;
    std::vector<float> biases;
};

struct Policy {
    std::vector<float> mean;
    std::vector<float> std_dev;
    std::vector<Layer> layers;
};

int read_int(std::ifstream& file) {
    int value = 0;
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!file) {
        throw std::runtime_error("the file ended too early");
    }
    return value;
}

std::vector<float> read_floats(std::ifstream& file, int count) {
    std::vector<float> values(count);
    file.read(reinterpret_cast<char*>(values.data()), count * sizeof(float));
    if (!file) {
        throw std::runtime_error("the file ended too early");
    }
    return values;
}

Layer read_layer(std::ifstream& file, int inputs, int outputs) {
    Layer layer;
    layer.inputs = inputs;
    layer.outputs = outputs;
    layer.weights = read_floats(file, inputs * outputs);
    layer.biases = read_floats(file, outputs);
    return layer;
}

Policy load_policy(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open " + path);
    }

    int inputs = read_int(file);
    int hidden = read_int(file);
    int outputs = read_int(file);
    if (inputs != 11 || hidden != 256 || outputs != 40) {
        throw std::runtime_error("unexpected sizes in " + path);
    }

    Policy policy;
    policy.mean = read_floats(file, inputs);
    policy.std_dev = read_floats(file, inputs);
    policy.layers.push_back(read_layer(file, inputs, hidden));
    policy.layers.push_back(read_layer(file, hidden, hidden));
    policy.layers.push_back(read_layer(file, hidden, outputs));

    if (file.peek() != EOF) {
        throw std::runtime_error("extra data at the end of " + path);
    }
    return policy;
}

std::vector<float> run_layer(const Layer& layer, const std::vector<float>& x) {
    if (x.size() != layer.inputs) {
        throw std::runtime_error("wrong number of inputs for this layer");
    }

    const int lanes = 16;
    std::vector<float> out(layer.outputs);

    for (int row = 0; row < layer.outputs; row++) {
        const float* weights = &layer.weights[row * layer.inputs];

        float totals[lanes] = {};
        int col = 0;
    
        for (; col + lanes <= layer.inputs; col += lanes) {
            for (int k = 0; k < lanes; k++) {
                totals[k] += weights[col + k] * x[col + k];
            }
        }
        float total = layer.biases[row];
        for (int k = 0; k < lanes; k++) {
            total += totals[k];
        }
        for (; col < layer.inputs; col++) {
            total += weights[col] * x[col];
        }
        out[row] = total;
    }
    return out;
}

std::vector<float> normalize(const Policy& policy, const std::vector<float>& obs) {
    if (obs.size() != policy.mean.size()) {
        throw std::runtime_error("wrong number of observation numbers");
    }

    std::vector<float> x(obs.size());
    for (int i = 0; i < obs.size(); i++) {
        x[i] = (obs[i] - policy.mean[i]) / policy.std_dev[i];
    }
    return x;
}

void relu(std::vector<float>& x) {
    for (float& value : x) {
        if (value < 0.0f) {
            value = 0.0f;
        }
    }
}

std::vector<float> run_policy(const Policy& policy, const std::vector<float>& obs) {
    std::vector<float> x = normalize(policy, obs);
    x = run_layer(policy.layers[0], x);
    relu(x);
    x = run_layer(policy.layers[1], x);
    relu(x);
    x = run_layer(policy.layers[2], x);
    return x;
}