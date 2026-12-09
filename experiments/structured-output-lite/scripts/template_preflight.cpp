// Validate calibration token counts using llama.cpp's native template and vocabulary only.
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

using json = nlohmann::ordered_json;

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "Usage: template_preflight VOCAB.gguf INPUT.jsonl\n";
        return 2;
    }
    try {
        llama_backend_init();
        auto parameters = llama_model_default_params();
        parameters.vocab_only = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], parameters), llama_model_free);
        if (!model) {
            throw std::runtime_error("Could not load model vocabulary");
        }
        const auto * vocab = llama_model_get_vocab(model.get());
        auto templates = common_chat_templates_init(model.get(), "");
        std::ifstream input(argv[2]);
        if (!input) {
            throw std::runtime_error("Could not open input JSONL");
        }
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) {
                continue;
            }
            const auto item = json::parse(line);
            try {
                std::vector<llama_token> tokens;
                size_t split = 0;
                size_t prefix_size = 0;
                if (item.contains("text")) {
                    tokens = common_tokenize(vocab, item.at("text").get<std::string>(), true, true);
                    prefix_size = split = tokens.size();
                } else {
                    auto messages = item.at("messages");
                    common_chat_templates_inputs config;
                    config.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages.dump()));
                    config.tools = common_chat_tools_parse_oaicompat(common_json::parse(item.value("tools", json::array()).dump()));
                    config.parallel_tool_calls = common_chat_templates_get_caps(templates.get()).at(
                        "supports_parallel_tool_calls").get<bool>();
                    config.enable_thinking = false;
                    config.chat_template_kwargs["enable_thinking"] = "false";
                    const auto prefix_text = common_chat_templates_apply(templates.get(), config).prompt.str();
                    const auto prefix = common_tokenize(vocab, prefix_text, true, true);
                    prefix_size = prefix.size();
                    if (item.contains("reference")) {
                        messages.push_back(item.at("reference"));
                        config.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages.dump()));
                        config.add_generation_prompt = false;
                        const auto full = common_chat_templates_apply(templates.get(), config).prompt.str();
                        tokens = common_tokenize(vocab, full, true, true);
                        split = std::mismatch(prefix.begin(), prefix.end(), tokens.begin(), tokens.end()).first - prefix.begin();
                    } else {
                        tokens = prefix;
                        split = prefix.size();
                    }
                }
                std::cout << json({{"id", item.at("id")}, {"task", item.at("task")}, {"token_count", tokens.size()},
                                   {"prefix", prefix_size}, {"split", split}}).dump() << '\n';
            } catch (const std::exception & error) {
                std::cout << json({{"id", item.at("id")}, {"error", error.what()}}).dump() << '\n';
            }
        }
        templates.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
