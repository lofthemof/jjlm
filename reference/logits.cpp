#include "llama.h"

#include <bit>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
class Backend {
public:
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
};
} // namespace

int main(int argc, char **argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    if (argc != 3) throw std::runtime_error("usage: reference-logits MODEL OUTPUT");
    Backend backend;  // Outlives the model, context and batch.
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("context creation failed");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("batch allocation failed");

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(argv[2], std::ios::binary);
    std::cout << "position,token_id,batch_index,vocab_size,argmax\n";
    llama_pos pos = 0;
    auto process = [&](std::initializer_list<llama_token> tokens) {
        llama_batch_ext_clear(batch.get());
        for (auto id : tokens) {
            int i = llama_batch_ext_add_token(batch.get(), 0, id);
            if (i < 0 || !llama_batch_ext_set_pos(batch.get(), i, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), i, true))
                throw std::runtime_error("invalid batch");
            ++pos;
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
            throw std::runtime_error("decode failed");
        int i = 0;
        for (auto id : tokens) {
            const float *row = llama_get_logits_ith(ctx.get(), i);
            if (!row) throw std::runtime_error("missing logits");
            int best = 0;
            for (int j = 0; j < vocab; ++j) {
                if (!std::isfinite(row[j])) throw std::runtime_error("nonfinite logit");
                if (row[j] > row[best]) best = j;
            }
            out.write(reinterpret_cast<const char *>(row), vocab * sizeof(float));
            std::cout << pos - int(tokens.size()) + i << ',' << id << ',' << i
                      << ',' << vocab << ',' << best << '\n';
            ++i;
        }
    };
    process({9707, 11, 1879, 0});
    process({198});
    process({151645});
    out.close();  // Surface delayed write errors while exceptions can propagate.
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
