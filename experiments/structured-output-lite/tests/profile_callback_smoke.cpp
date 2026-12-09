// Exercise the same callback on CPU and CUDA tensor buffers without model weights.
#define main qwen4_profile_cli_main
#include "../scripts/profile_experts.cpp"
#undef main

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <array>
#include <cstdlib>

static bool test(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    const ggml_init_params settings{128 * 1024, nullptr, true};
    auto * context = ggml_init(settings);
    auto * ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, top_k, 2);
    auto * weights = ggml_new_tensor_2d(context, GGML_TYPE_F32, top_k, 2);
    auto * down = ggml_new_tensor_3d(context, GGML_TYPE_F32, 2, top_k, 2);
    ggml_set_name(ids, "ffn_moe_topk-0");
    ggml_set_name(weights, "ffn_moe_weights_norm-0");
    ggml_set_name(down, "ffn_moe_down-0");
    auto * buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer) {
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }

    std::array<int32_t, top_k * 2> expert_ids{};
    std::array<float, top_k * 2> routing{};
    std::array<float, top_k * 2 * 2> outputs{};
    for (int slot = 0; slot < top_k; ++slot) {
        expert_ids[slot] = slot;
        expert_ids[slot + top_k] = slot + 7;
        routing[slot] = 0.125f;
        routing[slot + top_k] = 0.125f;
        outputs[2 * slot] = 3;
        outputs[2 * slot + 1] = 4;
        outputs[2 * (slot + top_k) + 1] = 12;
    }
    ggml_backend_tensor_set(ids, expert_ids.data(), 0, sizeof(expert_ids));
    ggml_backend_tensor_set(weights, routing.data(), 0, sizeof(routing));
    ggml_backend_tensor_set(down, outputs.data(), 0, sizeof(outputs));

    collector state;
    state.key = "fixture/0";
    state.stats.try_emplace("fixture/0/input", layers);
    state.stats.try_emplace("fixture/0/output", layers);
    state.split = 1;
    state.length = 2;
    const bool success = on_tensor(ids, true, &state) && on_tensor(ids, false, &state)
                      && on_tensor(weights, true, &state) && on_tensor(weights, false, &state)
                      && on_tensor(down, true, &state) && on_tensor(down, false, &state);
    ggml_set_name(weights, "ffn_moe_weights_norm-0 (reshaped)");
    const bool ignores_alias = !on_tensor(weights, true, &state);
    const auto & input = state.stats.at("fixture/0/input")[0];
    const auto & output = state.stats.at("fixture/0/output")[0];
    const bool correct = success && ignores_alias && input.tokens == 1 && output.tokens == 1 && state.layer[0].consumed == 2 &&
        input.count[7] == 1 && output.count[7] == 1 && input.count[8] == 0 && output.count[0] == 0 &&
        input.mass[7] == 0.125 && output.mass[7] == 0.125 &&
        input.norm[7] == 5.0 && output.norm[7] == 12.0 &&
        input.weighted_norm[7] == 0.625 && output.weighted_norm[7] == 1.5 &&
        state.error.empty();
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    return correct;
}

int main() {
    const bool cpu = test(ggml_backend_cpu_init());
    const bool gpu = test(ggml_backend_cuda_init(0));
    std::cout << "Router callback CPU synthetic tensor check: " << (cpu ? "PASS" : "FAIL") << '\n';
    std::cout << "Router callback CUDA synthetic tensor check: " << (gpu ? "PASS" : "FAIL") << '\n';
    return cpu && gpu ? EXIT_SUCCESS : EXIT_FAILURE;
}
