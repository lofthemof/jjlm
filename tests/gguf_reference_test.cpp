#include "gguf.hpp"
#include "mapped_file.hpp"

#include <gguf.h>

#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <checkpoint.gguf>\n";
    return 1;
  }
  try {
    MappedFile file{argv[1]};
    GgufReader reader{file.mapped_file};
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> reference{
        gguf_init_from_file(argv[1], {.no_alloc = true, .ctx = nullptr}), gguf_free};
    const auto *ref = reference.get();
    if (!ref) {
      throw std::runtime_error("GGML failed to read the checkpoint");
    }

    const auto header = reader.parse_header();
    if (header.metadata_count != static_cast<uint64_t>(gguf_get_n_kv(ref)) ||
        header.tensor_count != static_cast<uint64_t>(gguf_get_n_tensors(ref))) {
      throw std::runtime_error("GGUF header counts disagree with GGML");
    }
    for (uint64_t i = 0; i < header.metadata_count; ++i) {
      reader.parse_metadata_kv();
    }

    for (int64_t i = 0; i < gguf_get_n_tensors(ref); ++i) {
      const auto info = reader.parse_tensor_info();
      if (info.name != gguf_get_tensor_name(ref, i) ||
          static_cast<uint32_t>(info.type) != static_cast<uint32_t>(gguf_get_tensor_type(ref, i)) ||
          info.offset != gguf_get_tensor_offset(ref, i)) {
        throw std::runtime_error("Tensor descriptor mismatch at index " + std::to_string(i));
      }
      if (info.storage_size_bytes() != gguf_get_tensor_size(ref, i)) {
        throw std::runtime_error("Storage size mismatch for " + std::string(info.name));
      }
      const auto *shape = gguf_get_tensor_ne(ref, i);
      for (std::size_t j = 0; j < info.shape.dimensions.size(); ++j) {
        if (info.shape.dimensions[j] != static_cast<uint64_t>(shape[j])) {
          throw std::runtime_error("Shape mismatch for " + std::string(info.name));
        }
      }
    }
    const auto data_offset = reader.tensor_data_offset();
    if (reader.alignment() != gguf_get_alignment(ref) || data_offset != gguf_get_data_offset(ref)) {
      throw std::runtime_error("Tensor data alignment or offset disagrees with GGML");
    }
    std::cout << header.tensor_count
              << " descriptors and storage sizes matched GGML. Descriptor end " << reader.position()
              << ", data start " << data_offset << ", alignment " << reader.alignment() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
