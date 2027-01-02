#include "gguf.hpp"
#include "gguf_file.hpp"
#include "mapped_file.hpp"
#include "weight_decode.hpp"

#include <ggml.h>
#include <gguf.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {
bool metadata_matches(const GgufMetadataValue &value, const gguf_context *ref, std::int64_t i) {
  switch (gguf_get_kv_type(ref, i)) {
    case GGUF_TYPE_UINT32: {
      return std::get<std::uint32_t>(value) == gguf_get_val_u32(ref, i);
    }
    case GGUF_TYPE_INT32: {
      return std::get<std::int32_t>(value) == gguf_get_val_i32(ref, i);
    }
    case GGUF_TYPE_FLOAT32: {
      return std::get<float>(value) == gguf_get_val_f32(ref, i);
    }
    case GGUF_TYPE_BOOL: {
      return std::get<bool>(value) == gguf_get_val_bool(ref, i);
    }
    case GGUF_TYPE_STRING: {
      return std::get<std::string_view>(value) == gguf_get_val_str(ref, i);
    }
    case GGUF_TYPE_ARRAY: {
      const auto &array = std::get<GgufMetadataArrayView>(value);
      return array.count == gguf_get_arr_n(ref, i) &&
             array.element_type == static_cast<GgufMetadataType>(gguf_get_arr_type(ref, i));
    }
    default: {
      return false;
    }
  }
}

void check_decoded_row(
    const TensorView &view, std::size_t row, std::span<const std::byte> bytes,
    const gguf_context *ref, std::int64_t i) {
  const auto columns = gguf_get_tensor_ne(ref, i)[0];
  const auto type = gguf_get_tensor_type(ref, i);
  std::vector<float> expected(static_cast<std::size_t>(columns));
  if (type == GGML_TYPE_F32) {
    std::memcpy(expected.data(), bytes.data(), bytes.size());
  } else {
    const auto to_float = ggml_get_type_traits(type)->to_float;
    if (!to_float) {
      throw std::runtime_error("Missing GGML reference decoder");
    }
    to_float(bytes.data(), expected.data(), columns);
  }

  std::vector<float> actual(expected.size(), std::numeric_limits<float>::quiet_NaN());
  decode_row(view, row, actual);
  for (std::size_t col = 0; col < expected.size(); ++col) {
    if (actual[col] != expected[col]) {
      throw std::runtime_error(
          "Decoded weight mismatch for " + std::string(gguf_get_tensor_name(ref, i)) + " at row " +
          std::to_string(row) + ", column " + std::to_string(col) + ": expected " +
          std::to_string(expected[col]) + ", got " + std::to_string(actual[col]));
    }
  }
}

std::size_t check_rows(
    const TensorView &view, std::span<const std::byte> bytes, const gguf_context *ref,
    std::int64_t i) {
  const auto type = gguf_get_tensor_type(ref, i);
  const auto size = gguf_get_tensor_size(ref, i);
  const auto width = ggml_row_size(type, gguf_get_tensor_ne(ref, i)[0]);
  const auto start = gguf_get_data_offset(ref) + gguf_get_tensor_offset(ref, i);
  const std::string name = gguf_get_tensor_name(ref, i);
  if (start > bytes.size() || size > bytes.size() - start || view.data().size() != size ||
      view.type() != static_cast<TensorType>(type) || view.row_count() != size / width) {
    throw std::runtime_error("Named tensor layout mismatch for " + name);
  }
  std::size_t decoded = 0;
  for (std::size_t row = 0; row < view.row_count(); ++row) {
    const auto actual = view.row(row);
    const auto expected = bytes.subspan(start + row * width, width);
    if (actual.size() != width || std::memcmp(actual.data(), expected.data(), width) != 0) {
      throw std::runtime_error("Payload mismatch for " + name + " at row " + std::to_string(row));
    }
    if (row == 0 || row == view.row_count() / 2 || row == view.row_count() - 1) {
      check_decoded_row(view, row, expected, ref, i);
      ++decoded;
    }
  }
  return decoded;
}
} // namespace

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <checkpoint.gguf>\n";
    return 1;
  }
  try {
    MappedFile file{argv[1]};
    const GgufFile model{argv[1]};
    GgufReader reader{file.mapped_file};
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> reference{
        gguf_init_from_file(argv[1], {.no_alloc = true, .ctx = nullptr}), gguf_free};
    const auto *ref = reference.get();
    if (!ref) {
      throw std::runtime_error("GGML failed to read the checkpoint");
    }

    const auto header = reader.parse_header();
    if (header.metadata_count != static_cast<std::uint64_t>(gguf_get_n_kv(ref)) ||
        header.tensor_count != static_cast<std::uint64_t>(gguf_get_n_tensors(ref))) {
      throw std::runtime_error("GGUF header counts disagree with GGML");
    }
    for (std::int64_t i = 0; i < gguf_get_n_kv(ref); ++i) {
      const auto key = gguf_get_key(ref, i);
      if (reader.parse_metadata_kv().key != key || !metadata_matches(model.metadata(key), ref, i)) {
        throw std::runtime_error("Metadata mismatch for " + std::string(key));
      }
    }

    std::size_t decoded = 0;
    for (std::int64_t i = 0; i < gguf_get_n_tensors(ref); ++i) {
      const auto info = reader.parse_tensor_info();
      if (info.name != gguf_get_tensor_name(ref, i) ||
          static_cast<std::uint32_t>(info.type) !=
              static_cast<std::uint32_t>(gguf_get_tensor_type(ref, i)) ||
          info.offset != gguf_get_tensor_offset(ref, i)) {
        throw std::runtime_error("Tensor descriptor mismatch at index " + std::to_string(i));
      }
      if (info.storage_size_bytes() != gguf_get_tensor_size(ref, i)) {
        throw std::runtime_error("Storage size mismatch for " + std::string(info.name));
      }
      const auto *shape = gguf_get_tensor_ne(ref, i);
      const auto &view = model.tensor(info.name);
      if (view.shape().rank != info.shape.rank ||
          view.shape().dimensions != info.shape.dimensions) {
        throw std::runtime_error("Named tensor shape mismatch for " + std::string(info.name));
      }
      for (std::size_t j = 0; j < info.shape.dimensions.size(); ++j) {
        if (info.shape.dimensions[j] != static_cast<std::uint64_t>(shape[j])) {
          throw std::runtime_error("Shape mismatch for " + std::string(info.name));
        }
      }
      decoded += check_rows(view, file.mapped_file, ref, i);
    }
    const auto data_offset = reader.tensor_data_offset();
    if (reader.alignment() != gguf_get_alignment(ref) || data_offset != gguf_get_data_offset(ref)) {
      throw std::runtime_error("Tensor data alignment or offset disagrees with GGML");
    }
    std::cout << header.metadata_count << " metadata keys, " << header.tensor_count
              << " tensor descriptors, all raw rows and " << decoded
              << " decoded rows matched GGML. Descriptor end " << reader.position()
              << ", data start " << data_offset << ", alignment " << reader.alignment() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
