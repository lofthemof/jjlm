#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <variant>

struct GgufHeader {
  std::uint32_t magic;
  std::uint32_t version;
  std::uint64_t tensor_count;
  std::uint64_t metadata_count;
};

enum class GgufMetadataType : std::uint32_t {
  UInt32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
};

struct GgufMetadataArrayView {
  GgufMetadataType element_type;
  std::uint64_t count;
  std::span<const std::byte> data;
};

using GgufMetadataValue =
    std::variant<std::uint32_t, std::int32_t, float, bool, std::string_view, GgufMetadataArrayView>;

struct GgufMetadataKV {
  std::string_view key;
  GgufMetadataValue value;
};

struct GgufTensorInfo {
  std::string_view name;
  TensorShape shape;
  TensorType type;
  std::uint64_t offset;

  std::size_t storage_size_bytes() const { return ::storage_size_bytes(type, shape); }
};

class GgufReader {
private:
  std::span<const std::byte> bytes_;
  std::size_t offset_ = 0;
  std::optional<std::uint32_t> alignment_;
  std::uint64_t remaining_tensors_ = 0;
  std::uint64_t required_data_bytes_ = 0;

  template <typename T> T read(std::size_t &cursor) const;
  bool read_bool(std::size_t &cursor) const;
  std::string_view read_string(std::size_t &cursor) const;
  GgufMetadataArrayView read_array(std::size_t &cursor, std::size_t depth = 0) const;

public:
  explicit GgufReader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  std::size_t position() const noexcept { return offset_; }
  std::size_t alignment() const noexcept { return alignment_.value_or(32); }

  GgufHeader parse_header();

  GgufMetadataKV parse_metadata_kv();

  GgufTensorInfo parse_tensor_info();

  std::size_t tensor_data_offset() const;
};
