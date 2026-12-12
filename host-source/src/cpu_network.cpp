#include "walk_cycle.h"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace mini_m5 {
namespace {
Ort::SessionOptions Options(int threads) {
    if (threads < 1 || threads > 4) throw std::runtime_error("CPU thread count must be 1..4");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.AddConfigEntry("session.inter_op.allow_spinning", "0");
    // No accelerator provider is registered; the session uses CPUExecutionProvider.
    return options;
}

class CpuNetwork final : public PolicyNetwork {
public:
    CpuNetwork(const std::string& path, int threads)
        : options_(Options(threads)), session_(environment_, path.c_str(), options_),
          memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
            throw std::runtime_error("CPU policy must have one input and one output");
        const auto input_type = session_.GetInputTypeInfo(0);
        const auto output_type = session_.GetOutputTypeInfo(0);
        const auto input = input_type.GetTensorTypeAndShapeInfo();
        const auto output = output_type.GetTensorTypeAndShapeInfo();
        if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input.GetShape() != std::vector<std::int64_t>{1, 63} ||
            output.GetShape() != std::vector<std::int64_t>{1, 18})
            throw std::runtime_error("CPU policy requires fixed float32 [1,63] -> [1,18]");
        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_.GetInputNameAllocated(0, allocator).get();
        output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
        input_tensor_ = Ort::Value::CreateTensor<float>(memory_, input_.data(), input_.size(), input_shape_.data(), 2);
        output_tensor_ = Ort::Value::CreateTensor<float>(memory_, output_.data(), output_.size(), output_shape_.data(), 2);
        for (int i = 0; i < 20; ++i) Run(input_);
    }

    std::array<float, 18> Run(const std::array<float, 63>& values) override {
        if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite CPU input");
        std::copy(values.begin(), values.end(), input_.begin());
        const char* inputs[] = {input_name_.c_str()};
        const char* outputs[] = {output_name_.c_str()};
        session_.Run(Ort::RunOptions{nullptr}, inputs, &input_tensor_, 1, outputs, &output_tensor_, 1);
        if (!std::all_of(output_.begin(), output_.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite CPU output");
        return output_;
    }

private:
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "mini_cpu"};
    Ort::SessionOptions options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_;
    std::array<float, 63> input_{};
    std::array<float, 18> output_{};
    std::array<std::int64_t, 2> input_shape_{1, 63}, output_shape_{1, 18};
    Ort::Value input_tensor_{nullptr}, output_tensor_{nullptr};
    std::string input_name_, output_name_;
};
}  // namespace

std::unique_ptr<PolicyNetwork> LoadCpuNetwork(const std::string& path, int threads) {
    return std::make_unique<CpuNetwork>(path, threads);
}
}  // namespace mini_m5
