#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>

struct GgufHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t tensor_count;
  uint64_t metadata_count;
};

class GgufReader {
private:
  std::span<const std::byte> bytes_;
  std::size_t offset_ = 0;

  template <typename T> T read(std::size_t &cursor) const {
    static_assert(std::is_trivially_copyable_v<T>);
    if (cursor > bytes_.size() || sizeof(T) > bytes_.size() - cursor) {
      throw std::runtime_error("Truncated GGUF data");
    }

    T value;
    std::memcpy(&value, bytes_.data() + cursor, sizeof(T));
    cursor += sizeof(T);
    return value;
  }

public:
  explicit GgufReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  GgufHeader parse_header();
};
