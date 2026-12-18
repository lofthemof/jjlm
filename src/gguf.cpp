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
