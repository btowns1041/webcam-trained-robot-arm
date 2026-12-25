#pragma once

#import <Metal/Metal.h>

#include <algorithm>

#include "policy.h"

struct Gpu {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> normalize_job;
    id<MTLComputePipelineState> layer_job;
};

struct LayerInfo {
    uint32_t inputs;
    uint32_t outputs;
    uint32_t use_relu;
};

struct GpuLayer {
    LayerInfo info;
    id<MTLBuffer> weights;
    id<MTLBuffer> biases;
};

struct GpuPolicy {
    Gpu gpu;
    id<MTLBuffer> mean;
    id<MTLBuffer> std_dev;
    std::vector<GpuLayer> layers;
};

id<MTLComputePipelineState> make_job(id<MTLLibrary> library, NSString* name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        throw std::runtime_error("a kernel is missing from engine/layer.metal");
    }
    NSError* error = nil;
    id<MTLComputePipelineState> job = [library.device newComputePipelineStateWithFunction:function
                                                                                    error:&error];
    if (!job) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    return job;
}

Gpu start_gpu() {
    Gpu gpu;
    gpu.device = MTLCreateSystemDefaultDevice();
    if (!gpu.device) {
        throw std::runtime_error("no GPU found");
    }
    gpu.queue = [gpu.device newCommandQueue];

    NSError* error = nil;
    NSString* code = [NSString stringWithContentsOfFile:@"engine/layer.metal"
                                               encoding:NSUTF8StringEncoding
                                                  error:&error];
    if (!code) {
        throw std::runtime_error("could not read engine/layer.metal");
    }

    // Exact math rules, so a broken input (nan) shows up in the answer like it does in C++.
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    id<MTLLibrary> library = [gpu.device newLibraryWithSource:code options:options error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }

    gpu.normalize_job = make_job(library, @"normalize_obs");
    gpu.layer_job = make_job(library, @"run_layer");
    return gpu;
}

id<MTLBuffer> make_buffer(const Gpu& gpu, const std::vector<float>& values) {
    return [gpu.device newBufferWithBytes:values.data()
                                   length:values.size() * sizeof(float)
                                  options:MTLResourceStorageModeShared];
}

id<MTLBuffer> make_empty_buffer(const Gpu& gpu, size_t count) {
    return [gpu.device newBufferWithLength:count * sizeof(float)
                                   options:MTLResourceStorageModeShared];
}

GpuPolicy send_policy(const Gpu& gpu, const Policy& policy) {
    GpuPolicy sent;
    sent.gpu = gpu;
    sent.mean = make_buffer(gpu, policy.mean);
    sent.std_dev = make_buffer(gpu, policy.std_dev);

    for (const Layer& layer : policy.layers) {
        GpuLayer sent_layer;
        sent_layer.info.inputs = layer.inputs;
        sent_layer.info.outputs = layer.outputs;
        sent_layer.info.use_relu = 1;
        sent_layer.weights = make_buffer(gpu, layer.weights);
        sent_layer.biases = make_buffer(gpu, layer.biases);
        sent.layers.push_back(sent_layer);
    }
    sent.layers.back().info.use_relu = 0;
    return sent;
}

void start_workers(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> job,
                   NSUInteger width, NSUInteger samples) {
    NSUInteger team = std::min(width, job.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(width, samples, 1)
       threadsPerThreadgroup:MTLSizeMake(team, 1, 1)];
}

std::vector<float> run_policy_gpu(const GpuPolicy& policy, const std::vector<float>& obs) {
    const Gpu& gpu = policy.gpu;
    uint32_t inputs = policy.layers[0].info.inputs;
    if (obs.empty() || obs.size() % inputs != 0) {
        throw std::runtime_error("wrong number of observation numbers");
    }
    size_t samples = obs.size() / inputs;

    @autoreleasepool {
        id<MTLCommandBuffer> commands = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];

        id<MTLBuffer> x = make_buffer(gpu, obs);
        id<MTLBuffer> out = make_empty_buffer(gpu, obs.size());
        [encoder setComputePipelineState:gpu.normalize_job];
        [encoder setBuffer:x offset:0 atIndex:0];
        [encoder setBuffer:policy.mean offset:0 atIndex:1];
        [encoder setBuffer:policy.std_dev offset:0 atIndex:2];
        [encoder setBuffer:out offset:0 atIndex:3];
        [encoder setBytes:&inputs length:sizeof(inputs) atIndex:4];
        start_workers(encoder, gpu.normalize_job, inputs, samples);

        [encoder setComputePipelineState:gpu.layer_job];
        for (const GpuLayer& layer : policy.layers) {
            x = out;
            out = make_empty_buffer(gpu, samples * layer.info.outputs);
            [encoder setBuffer:layer.weights offset:0 atIndex:0];
            [encoder setBuffer:layer.biases offset:0 atIndex:1];
            [encoder setBuffer:x offset:0 atIndex:2];
            [encoder setBuffer:out offset:0 atIndex:3];
            [encoder setBytes:&layer.info length:sizeof(layer.info) atIndex:4];
            start_workers(encoder, gpu.layer_job, layer.info.outputs, samples);
        }

        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("the GPU could not finish the job");
        }

        const float* results = static_cast<const float*>(out.contents);
        return std::vector<float>(results, results + samples * policy.layers.back().info.outputs);
    }
}
