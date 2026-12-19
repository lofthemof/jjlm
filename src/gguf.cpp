#include "gguf.hpp"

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

  offset_ = cursor;
  return kv;
}
