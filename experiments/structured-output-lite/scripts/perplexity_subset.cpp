// Teacher-forced next-token likelihood on held-out text using llama.cpp logits.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using json = nlohmann::json;

int main(int argc, char ** argv) {
    try {
        common_params params;
        common_init();
        if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX) || params.prompt.empty()) {
            throw std::runtime_error("Pass tokenized WikiText JSONL with -f and an output with -o");
        }
        llama_backend_init();
        auto engine = common_init_from_params(params);
        auto * ctx = engine->context();
        if (!ctx || !engine->model()) {
            throw std::runtime_error("Cannot initialize model");
        }
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(engine->model()));
        std::istringstream input(params.prompt);
        std::string line;
        std::ofstream output(params.out_file);
        if (!output) {
            throw std::runtime_error("Cannot open output file");
        }
        while (std::getline(input, line)) {
            if (line.empty()) {
                continue;
            }
            const auto row = json::parse(line);
            const auto tokens = row.at("tokens").get<std::vector<llama_token>>();
            const int first = tokens.size() > 65 ? tokens.size() - 65 : 0;
            if (tokens.size() < 2 || tokens.size() > llama_n_ctx(ctx) || tokens.size() > llama_n_batch(ctx)) {
                throw std::runtime_error("Invalid WikiText sample length");
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch(ctx);
            for (size_t index = 0; index < tokens.size(); ++index) {
                batch.add(tokens[index], index, llama_seq_id(0), index >= size_t(first) && index + 1 < tokens.size());
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("Failed WikiText forward pass");
            }
            double loss = 0;
            for (size_t index = first; index + 1 < tokens.size(); ++index) {
                const auto * logit = llama_get_logits_ith(ctx, index);
                const int next = tokens[index + 1];
                if (!logit || next < 0 || next >= vocab) {
                    throw std::runtime_error("Missing logits or invalid WikiText target");
                }
                const double peak = *std::max_element(logit, logit + vocab);
                double sum = 0;
                for (int id = 0; id < vocab; ++id) {
                    sum += std::exp(logit[id] - peak);
                }
                loss += std::log(sum) + peak - logit[next];
            }
            if (!std::isfinite(loss)) {
                throw std::runtime_error("Non-finite WikiText loss");
            }
            output << json({{"id", row.at("id")}, {"tokens_scored", tokens.size() - first - 1}, {"nll", loss}}) << '\n';
            output.flush();
        }
        engine.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
