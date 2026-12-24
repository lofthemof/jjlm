#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

// Encode little-endian wire values independently of the reader's enum and native layout.
struct GgufFixture {
  std::vector<unsigned char> bytes{'G', 'G', 'U', 'F'};

  explicit GgufFixture(uint64_t metadata_count = 1, uint64_t tensor_count = 0) {
    u32(3);
    u64(tensor_count);
    u64(metadata_count);
  }

  void u32(uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
      bytes.push_back(static_cast<unsigned char>(value >> shift));
    }
  }

  void u64(uint64_t value) {
    u32(static_cast<uint32_t>(value));
    u32(static_cast<uint32_t>(value >> 32));
  }

  void string(std::string_view value) {
    u64(value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
  }

  void key(std::string_view name, uint32_t tag) {
    string(name);
    u32(tag);
  }

  void array(uint32_t element_tag, uint64_t count) {
    u32(element_tag);
    u64(count);
  }

  void tensor(
      std::string_view name, std::initializer_list<uint64_t> dimensions, uint32_t type,
      uint64_t offset) {
    string(name);
    u32(static_cast<uint32_t>(dimensions.size()));
    for (auto extent : dimensions) {
      u64(extent);
    }
    u32(type);
    u64(offset);
  }

  std::span<const std::byte> as_bytes() const { return std::as_bytes(std::span{bytes}); }
};
