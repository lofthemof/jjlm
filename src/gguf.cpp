#include "gguf.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>

GgufHeader GgufReader::parse_header() {
  if (offset_ != 0) {
    throw std::logic_error("GGUF header already parsed");
  }
  if (bytes_.size() < 24) {
    throw std::runtime_error("Truncated GGUF header");
  }

  std::size_t cursor = offset_;

  GgufHeader header{
      .magic = read<uint32_t>(cursor),
      .version = read<uint32_t>(cursor),
      .tensor_count = read<uint64_t>(cursor),
      .metadata_count = read<uint64_t>(cursor),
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
  case GgufMetadataType::UInt32:
    kv.value = read<uint32_t>(cursor);
    break;
  case GgufMetadataType::Int32:
    kv.value = read<int32_t>(cursor);
    break;
  case GgufMetadataType::Float32:
    kv.value = read<float>(cursor);
    break;
  case GgufMetadataType::Bool:
    kv.value = read_bool(cursor);
    break;
  case GgufMetadataType::String:
    kv.value = read_string(cursor);
    break;
  case GgufMetadataType::Array:
    kv.value = read_array(cursor);
    break;
  default:
    throw std::runtime_error("Unsupported GGUF metadata type");
  }

  if (kv.key == "general.alignment") {
    const auto *value = std::get_if<uint32_t>(&kv.value);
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
  if (info.name.empty() || info.name.size() > 64 ||
      info.name.find('\0') != std::string_view::npos) {
    throw std::runtime_error("Invalid GGUF tensor name");
  }

  info.rank = read<uint32_t>(cursor);
  if (info.rank == 0 || info.rank > info.dimensions.size()) {
    throw std::runtime_error("Invalid GGUF tensor rank");
  }

  for (uint32_t i = 0; i < info.rank; ++i) {
    info.dimensions[i] = read<uint64_t>(cursor);
  }

  info.type = read<GgufTensorType>(cursor);
  info.offset = read<uint64_t>(cursor);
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

std::size_t GgufTensorInfo::storage_size_bytes() const {
  uint64_t elements = 1;
  for (const auto extent : dimensions) {
    if (extent == 0 || extent > INT64_MAX / elements) {
      throw std::runtime_error("Invalid GGUF tensor dimensions");
    }
    elements *= extent;
  }

  constexpr uint64_t q8_block_size = 32;
  uint64_t blocks = elements;
  std::size_t bytes_per_block;
  switch (type) {
  case GgufTensorType::F32:
    bytes_per_block = 4;
    break;
  case GgufTensorType::Q8_0:
    if (dimensions[0] % q8_block_size != 0) {
      throw std::runtime_error("Incomplete Q8_0 block in GGUF tensor row");
    }
    blocks = elements / q8_block_size;
    bytes_per_block = 2 + q8_block_size;
    break;
  default:
    throw std::runtime_error("Unsupported GGUF tensor type");
  }

  if (blocks > SIZE_MAX / bytes_per_block) {
    throw std::runtime_error("GGUF tensor storage size overflow");
  }
  return static_cast<std::size_t>(blocks) * bytes_per_block;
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
