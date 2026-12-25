#pragma once

#import <Metal/Metal.h>

#include <algorithm>

#include "policy.h"

struct Gpu {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> layer_job;
};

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

    id<MTLLibrary> library = [gpu.device newLibraryWithSource:code options:nil error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }

    id<MTLFunction> function = [library newFunctionWithName:@"run_layer"];
    if (!function) {
        throw std::runtime_error("no kernel named run_layer in engine/layer.metal");
    }
    gpu.layer_job = [gpu.device newComputePipelineStateWithFunction:function error:&error];
    if (!gpu.layer_job) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    return gpu;
}

id<MTLBuffer> make_buffer(const Gpu& gpu, const std::vector<float>& values) {
    return [gpu.device newBufferWithBytes:values.data()
                                   length:values.size() * sizeof(float)
                                  options:MTLResourceStorageModeShared];
}

std::vector<float> run_layer_gpu(const Gpu& gpu, const Layer& layer, const std::vector<float>& x) {
    if (x.size() != layer.inputs) {
        throw std::runtime_error("wrong number of inputs for this layer");
    }

    id<MTLBuffer> weights = make_buffer(gpu, layer.weights);
    id<MTLBuffer> biases = make_buffer(gpu, layer.biases);
    id<MTLBuffer> x_box = make_buffer(gpu, x);
    id<MTLBuffer> out_box = make_buffer(gpu, std::vector<float>(layer.outputs));
    uint32_t inputs = layer.inputs;

    id<MTLCommandBuffer> commands = [gpu.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:gpu.layer_job];
    [encoder setBuffer:weights offset:0 atIndex:0];
    [encoder setBuffer:biases offset:0 atIndex:1];
    [encoder setBuffer:x_box offset:0 atIndex:2];
    [encoder setBuffer:out_box offset:0 atIndex:3];
    [encoder setBytes:&inputs length:sizeof(inputs) atIndex:4];

    NSUInteger workers = layer.outputs;
    NSUInteger team = std::min(workers, gpu.layer_job.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(workers, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(team, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("the GPU could not finish the job");
    }

    const float* results = static_cast<const float*>(out_box.contents);
    return std::vector<float>(results, results + layer.outputs);
}