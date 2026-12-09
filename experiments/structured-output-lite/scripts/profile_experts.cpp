// Qwen4 router profiling via the llama.cpp graph evaluation callback.
// Adapted from anik-jha/moep native/moe_stats at 400603b (MIT).
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;
constexpr int experts = 256;
constexpr int top_k = 8;
constexpr int layers = 40;

struct totals {
    size_t tokens = 0;
    std::vector<uint64_t> count = std::vector<uint64_t>(experts);
    std::vector<double> mass = std::vector<double>(experts);
    std::vector<double> norm = std::vector<double>(experts);
    std::vector<double> weighted_norm = std::vector<double>(experts);
};

struct windows {
    std::vector<int32_t> selected;
    std::vector<float> weights;
    size_t consumed = 0;
    int tokens = 0;
    bool have_weights = false;
};

struct collector {
    std::vector<windows> layer = std::vector<windows>(layers);
    std::map<std::string, std::vector<totals>> stats;
    std::string key;
    std::vector<uint8_t> buffer;
    size_t split = 0;
    size_t length = 0;
    std::string error;
};

template <typename value_type>
static value_type read_at(const uint8_t * address) {
    value_type value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

static float read_float(const uint8_t * address, ggml_type type) {
    if (type == GGML_TYPE_F32) {
        return read_at<float>(address);
    }
    if (type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(read_at<ggml_fp16_t>(address));
    }
    throw std::runtime_error("Unsupported GGUF callback compute type");
}

static const uint8_t * host_data(ggml_tensor * tensor, collector & context) {
    if (ggml_backend_buffer_is_host(tensor->buffer)) {
        return static_cast<const uint8_t *>(tensor->data);
    }
    context.buffer.resize(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, context.buffer.data(), 0, context.buffer.size());
    return context.buffer.data();
}

static bool on_tensor(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & context = *static_cast<collector *>(user_data);
    const std::string name = tensor->name;
    const auto dash = name.rfind('-');
    if (dash == std::string::npos || dash + 1 == name.size() ||
        !std::all_of(name.begin() + dash + 1, name.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) {
        return false;
    }
    const auto prefix = name.substr(0, dash);
    const bool ids = prefix == "ffn_moe_topk";
    const bool weights = prefix == "ffn_moe_weights_norm" || prefix == "ffn_moe_weights_scaled";
    const bool down = prefix == "ffn_moe_down";
    if (ask) {
        return ids || weights || down;
    }
    try {
        const int index = std::stoi(name.substr(dash + 1));
        auto & window = context.layer.at(index);
        const auto * data = host_data(tensor, context);
        if (ids) {
            if (tensor->type != GGML_TYPE_I32 || tensor->ne[0] != top_k) {
                throw std::runtime_error("Router selection shape mismatch");
            }
            window.tokens = tensor->ne[1];
            window.have_weights = false;
            window.selected.resize(window.tokens * top_k);
            for (int token = 0; token < window.tokens; ++token) {
                for (int slot = 0; slot < top_k; ++slot) {
                    window.selected[token * top_k + slot] = read_at<int32_t>(
                        data + token * tensor->nb[1] + slot * tensor->nb[0]);
                }
            }
        } else if (weights) {
            const bool scaled = prefix == "ffn_moe_weights_scaled";
            if (tensor->ne[scaled ? 1 : 0] != top_k || tensor->ne[scaled ? 2 : 1] != window.tokens) {
                throw std::runtime_error("Router weight shape mismatch");
            }
            window.weights.resize(window.selected.size());
            for (int token = 0; token < window.tokens; ++token) {
                for (int slot = 0; slot < top_k; ++slot) {
                    window.weights[token * top_k + slot] = read_float(
                        data + token * tensor->nb[scaled ? 2 : 1] + slot * tensor->nb[scaled ? 1 : 0], tensor->type);
                }
            }
            window.have_weights = true;
        } else if (down) {
            if (!window.have_weights || tensor->ne[1] != top_k || tensor->ne[2] != window.tokens ||
                window.consumed + window.tokens > context.length) {
                throw std::runtime_error("Unpaired router tensors or unexpected token count");
            }
            auto & input = context.stats.at(context.key + "/input")[index];
            auto & output = context.stats.at(context.key + "/output")[index];
            for (int token = 0; token < window.tokens; ++token) {
                auto & aggregate = window.consumed + token < context.split ? input : output;
                ++aggregate.tokens;
                for (int slot = 0; slot < top_k; ++slot) {
                    const auto expert = window.selected[token * top_k + slot];
                    const auto mass = window.weights[token * top_k + slot];
                    const auto * row = data + token * tensor->nb[2] + slot * tensor->nb[1];
                    double sum_squared = 0;
                    for (int64_t dim = 0; dim < tensor->ne[0]; ++dim) {
                        const double value = read_float(row + dim * tensor->nb[0], tensor->type);
                        sum_squared += value * value;
                    }
                    const double norm = std::sqrt(sum_squared);
                    if (expert < 0 || expert >= experts || !std::isfinite(mass) || mass < 0 || !std::isfinite(norm)) {
                        throw std::runtime_error("Invalid expert id, router mass or output norm");
                    }
                    ++aggregate.count[expert];
                    aggregate.mass[expert] += mass;
                    aggregate.norm[expert] += norm;
                    aggregate.weighted_norm[expert] += mass * norm;
                }
            }
            window.consumed += window.tokens;
            window.have_weights = false;
        }
    } catch (const std::exception & error) {
        context.error = name + ": " + error.what();
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    try {
        common_params params;
        common_init();
        if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX) || params.prompt.empty()) {
            throw std::runtime_error("Pass tokenized calibration JSONL with -f and an output JSON path with -o");
        }
        llama_backend_init();
        llama_numa_init(params.numa);
        collector context;
        params.cb_eval = on_tensor;
        params.cb_eval_user_data = &context;
        params.warmup = false;
        auto engine = common_init_from_params(params);
        auto * ctx = engine->context();
        if (!ctx || !engine->model()) {
            throw std::runtime_error("Cannot initialize the profiling model");
        }
        json samples = json::array();
        std::istringstream documents(params.prompt);
        std::string line;
        while (std::getline(documents, line)) {
            if (line.empty()) {
                continue;
            }
            const auto document = json::parse(line);
            const auto tokens = document.at("tokens").get<std::vector<llama_token>>();
            const auto id = document.at("id").get<std::string>();
            context.key = document.at("domain").get<std::string>() + "/" + std::to_string(document.at("fold").get<int>());
            context.split = document.at("input_tokens").get<size_t>();
            context.length = tokens.size();
            if (!context.split || context.split > tokens.size() || tokens.size() > llama_n_ctx(ctx) ||
                tokens.size() > llama_n_batch(ctx)) {
                throw std::runtime_error("Invalid or oversized calibration sample " + id);
            }
            context.stats.try_emplace(context.key + "/input", layers);
            context.stats.try_emplace(context.key + "/output", layers);
            for (auto & window : context.layer) {
                window = windows{};
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch(ctx);
            for (size_t index = 0; index < tokens.size(); ++index) {
                batch.add(tokens[index], index, llama_seq_id(0), true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) || !context.error.empty()) {
                throw std::runtime_error("Profile failed for " + id + " " + context.error);
            }
            for (size_t index = 0; index < context.layer.size(); ++index) {
                if (context.layer[index].consumed != tokens.size()) {
                    throw std::runtime_error("Missing router events for " + id + ", layer " + std::to_string(index));
                }
            }
            samples.push_back({{"id", id}, {"tokens", tokens.size()}, {"input_tokens", context.split}});
            std::cerr << "Profiled " << samples.size() << " " << id << " " << tokens.size() << " tokens\n";
        }
        if (samples.empty()) {
            throw std::runtime_error("No calibration samples");
        }
        json groups = json::object();
        for (const auto & [key, layer] : context.stats) {
            auto & group = groups[key] = json::array();
            for (const auto & statistics : layer) {
                group.push_back({{"tokens", statistics.tokens}, {"count", statistics.count}, {"mass", statistics.mass},
                    {"norm", statistics.norm}, {"weighted_norm", statistics.weighted_norm}});
            }
        }
        std::ofstream log(params.out_file);
        log << json({{"samples", samples}, {"groups", groups}, {"expert_count", experts}, {"top_k", top_k}}) << '\n';
        if (!log) {
            throw std::runtime_error("Could not write stats");
        }
        engine.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
