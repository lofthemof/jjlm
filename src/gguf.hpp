#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <variant>

struct GgufHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t tensor_count;
  uint64_t metadata_count;
};

enum class GgufMetadataType : uint32_t {
  UInt32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
};

struct GgufMetadataArrayView {
  GgufMetadataType element_type;
  uint64_t count;
  std::span<const std::byte> data;
};

using GgufMetadataValue =
    std::variant<uint32_t, int32_t, float, bool, std::string_view, GgufMetadataArrayView>;

struct GgufMetadataKV {
  std::string_view key;
  GgufMetadataValue value;
};

class GgufReader {
private:
  std::span<const std::byte> bytes_;
  std::size_t offset_ = 0;

  template <typename T> T read(std::size_t &cursor) const {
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

  bool read_bool(std::size_t &cursor) const {
    const auto value = read<uint8_t>(cursor);
    if (value > 1) {
      throw std::runtime_error("Invalid GGUF boolean");
    }
    return value == 1;
  }

  std::string_view read_string(std::size_t &cursor) const {
    uint64_t length = read<uint64_t>(cursor);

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

  GgufMetadataArrayView read_array(std::size_t &cursor, std::size_t depth = 0) const {
    constexpr std::size_t max_depth = 10;
    if (depth >= max_depth) {
      throw std::runtime_error("GGUF array nesting too deep");
    }

    const GgufMetadataType type = read<GgufMetadataType>(cursor);
    const uint64_t count = read<uint64_t>(cursor);
    const std::size_t start = cursor;
    const std::size_t remaining = bytes_.size() - start;

    switch (type) {
    case GgufMetadataType::UInt32:
    case GgufMetadataType::Int32:
    case GgufMetadataType::Float32: {
      constexpr std::size_t element_size = sizeof(uint32_t);
      if (count > remaining / element_size) {
        throw std::runtime_error("Truncated GGUF array");
      }
      cursor += element_size * count;
      break;
    }
    case GgufMetadataType::Bool:
      if (count > remaining) {
        throw std::runtime_error("Truncated GGUF array");
      }
      cursor += count;
      break;
    case GgufMetadataType::String:
      for (uint64_t i = 0; i < count; i++) {
        read_string(cursor);
      }
      break;
    case GgufMetadataType::Array:
      for (uint64_t i = 0; i < count; i++) {
        read_array(cursor, depth + 1);
      }
      break;
    default:
      throw std::runtime_error("Unsupported GGUF array element type");
    }

    return {
        .element_type = type,
        .count = count,
        .data = bytes_.subspan(start, cursor - start),
    };
  }

public:
  explicit GgufReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  GgufHeader parse_header();

  GgufMetadataKV parse_metadata_kv();
};
