#include "gguf.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

template <typename T> T GgufReader::read(std::size_t &cursor) const {
  static_assert(std::is_trivially_copyable_v<T>);
  static_assert(!std::is_same_v<T, bool>, "Use read_bool to validate GGUF booleans");
  if (cursor > bytes_.size() || sizeof(T) > bytes_.size() - cursor) {
    throw std::runtime_error("Truncated GGUF data");
  }

  T value;
  std::memcpy(&value, bytes_.data() + cursor, sizeof(T));
  cursor += sizeof(T);
  return value;
}

bool GgufReader::read_bool(std::size_t &cursor) const {
  const auto value = read<std::uint8_t>(cursor);
  if (value > 1) {
    throw std::runtime_error("Invalid GGUF boolean");
  }
  return value == 1;
}

std::string_view GgufReader::read_string(std::size_t &cursor) const {
  const auto length = read<std::uint64_t>(cursor);

  if (length > bytes_.size() - cursor) {
    throw std::runtime_error("Truncated GGUF data");
  }

  std::string_view value{
      reinterpret_cast<const char *>(bytes_.data() + cursor),
      length,
  };

  cursor += length;
  return value;
}

GgufMetadataArrayView GgufReader::read_array(std::size_t &cursor, std::size_t depth) const {
  constexpr std::size_t max_depth = 10;
  if (depth >= max_depth) {
    throw std::runtime_error("GGUF array nesting too deep");
  }

  const GgufMetadataType type = read<GgufMetadataType>(cursor);
  const std::uint64_t count = read<std::uint64_t>(cursor);
  const std::size_t start = cursor;
  const std::size_t remaining = bytes_.size() - start;

  switch (type) {
    case GgufMetadataType::UInt32:
    case GgufMetadataType::Int32:
    case GgufMetadataType::Float32: {
      constexpr std::size_t element_size = sizeof(std::uint32_t);
      if (count > remaining / element_size) {
        throw std::runtime_error("Truncated GGUF array");
      }
      cursor += element_size * count;
      break;
    }
    case GgufMetadataType::Bool: {
      if (count > remaining) {
        throw std::runtime_error("Truncated GGUF array");
      }
      cursor += count;
      break;
    }
    case GgufMetadataType::String: {
      for (std::uint64_t i = 0; i < count; ++i) {
        read_string(cursor);
      }
      break;
    }
    case GgufMetadataType::Array: {
      for (std::uint64_t i = 0; i < count; ++i) {
        read_array(cursor, depth + 1);
      }
      break;
    }
    default: {
      throw std::runtime_error("Unsupported GGUF array element type");
    }
  }

  return {
      .element_type = type,
      .count = count,
      .data = bytes_.subspan(start, cursor - start),
  };
}

GgufHeader GgufReader::parse_header() {
  if (offset_ != 0) {
    throw std::logic_error("GGUF header already parsed");
  }
  if (bytes_.size() < 24) {
    throw std::runtime_error("Truncated GGUF header");
  }

  std::size_t cursor = offset_;

  GgufHeader header{
      .magic = read<std::uint32_t>(cursor),
      .version = read<std::uint32_t>(cursor),
      .tensor_count = read<std::uint64_t>(cursor),
      .metadata_count = read<std::uint64_t>(cursor),
  };

  if (std::memcmp(&header.magic, "GGUF", 4) != 0) {
    throw std::runtime_error("Invalid GGUF magic");
  }
  if (header.version != 3) {
    throw std::runtime_error("Invalid GGUF version");
  }

  remaining_tensors_ = header.tensor_count;
  offset_ = cursor;
  return header;
}

GgufMetadataKV GgufReader::parse_metadata_kv() {
  std::size_t cursor = offset_;

  GgufMetadataKV kv{};
  kv.key = read_string(cursor);

  const auto value_type = read<GgufMetadataType>(cursor);

  switch (value_type) {
    case GgufMetadataType::UInt32: {
      kv.value = read<std::uint32_t>(cursor);
      break;
    }
    case GgufMetadataType::Int32: {
      kv.value = read<std::int32_t>(cursor);
      break;
    }
    case GgufMetadataType::Float32: {
      kv.value = read<float>(cursor);
      break;
    }
    case GgufMetadataType::Bool: {
      kv.value = read_bool(cursor);
      break;
    }
    case GgufMetadataType::String: {
      kv.value = read_string(cursor);
      break;
    }
    case GgufMetadataType::Array: {
      kv.value = read_array(cursor);
      break;
    }
    default: {
      throw std::runtime_error("Unsupported GGUF metadata type");
    }
  }

  if (kv.key == "general.alignment") {
    const auto *value = std::get_if<std::uint32_t>(&kv.value);
    if (alignment_ || !value || !std::has_single_bit(*value)) {
      throw std::runtime_error("Invalid or duplicate GGUF general.alignment");
    }
    alignment_ = *value;
  }

  offset_ = cursor;
  return kv;
}

GgufTensorInfo GgufReader::parse_tensor_info() {
  if (remaining_tensors_ == 0) {
    throw std::logic_error("No GGUF tensor descriptors remaining");
  }
  std::size_t cursor = offset_;
  GgufTensorInfo info{};
  info.name = read_string(cursor);
  if (info.name.empty() || info.name.size() > 64 || info.name.contains('\0')) {
    throw std::runtime_error("Invalid GGUF tensor name");
  }

  auto &shape = info.shape;
  shape.rank = read<std::uint32_t>(cursor);
  if (shape.rank == 0 || shape.rank > shape.dimensions.size()) {
    throw std::runtime_error("Invalid GGUF tensor rank");
  }

  for (std::uint32_t i = 0; i < shape.rank; ++i) {
    shape.dimensions[i] = read<std::uint64_t>(cursor);
  }

  info.type = read<TensorType>(cursor);
  info.offset = read<std::uint64_t>(cursor);
  const auto size = info.storage_size_bytes();
  if (info.offset % alignment() != 0) {
    throw std::runtime_error("Misaligned GGUF tensor offset");
  }
  if (size > UINT64_MAX - info.offset) {
    throw std::runtime_error("GGUF tensor end offset overflow");
  }

  required_data_bytes_ = std::max(required_data_bytes_, info.offset + size);
  --remaining_tensors_;
  offset_ = cursor;
  return info;
}

std::size_t GgufReader::tensor_data_offset() const {
  if (remaining_tensors_ != 0) {
    throw std::logic_error("Incomplete GGUF tensor descriptor table");
  }
  if (required_data_bytes_ == 0) {
    return offset_;
  }
  const auto remainder = offset_ % alignment();
  const auto padding = remainder == 0 ? 0 : alignment() - remainder;
  if (padding > bytes_.size() - offset_) {
    throw std::runtime_error("Truncated GGUF tensor data padding");
  }
  const auto start = offset_ + padding;
  if (required_data_bytes_ > bytes_.size() - start) {
    throw std::runtime_error("GGUF tensor payload exceeds data section");
  }
  return start;
}
