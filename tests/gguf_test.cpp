#include "gguf.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {
constexpr std::array<unsigned char, 24> valid_header{
    'G',  'G', 'U', 'F',             // Magic
    3,    0,   0,   0,               // Version
    0x36, 1,   0,   0,   0, 0, 0, 0, // 310 tensors
    28,   0,   0,   0,   0, 0, 0, 0, // 28 metadata entries
};

template <typename Error> void expect_error(GgufReader &reader, const char *failure) {
  try {
    reader.parse_header();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error(failure);
}

void test_valid_header() {
  GgufReader reader{std::as_bytes(std::span{valid_header})};
  const auto header = reader.parse_header();
  if (std::memcmp(&header.magic, "GGUF", 4) != 0 || header.version != 3 ||
      header.tensor_count != 310 || header.metadata_count != 28) {
    throw std::runtime_error("Incorrect GGUF header fields");
  }
  expect_error<std::logic_error>(reader, "Parsed the same header twice");
}

void test_truncated_headers() {
  const auto bytes = std::as_bytes(std::span{valid_header});
  for (std::size_t size = 0; size < bytes.size(); ++size) {
    GgufReader reader{bytes.first(size)};
    expect_error<std::runtime_error>(reader, "Accepted a truncated header");
  }
}

void test_invalid_fields() {
  auto bytes = valid_header;
  GgufReader reader{std::as_bytes(std::span{bytes})};
  bytes[0] = 'X';
  expect_error<std::runtime_error>(reader, "Accepted invalid magic");

  bytes = valid_header;
  bytes[4] = 99;
  expect_error<std::runtime_error>(reader, "Accepted an unsupported version");

  // Failed reads must leave the cursor at the start of the header.
  bytes = valid_header;
  reader.parse_header();
}

// Encode little-endian wire values independently of the reader's enum and native layout.
struct MetadataFile {
  std::vector<unsigned char> bytes{'G', 'G', 'U', 'F'};

  explicit MetadataFile(uint64_t count = 1) {
    u32(3);
    u64(0); // No tensors
    u64(count);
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

  std::span<const std::byte> as_bytes() const { return std::as_bytes(std::span{bytes}); }
};

template <typename T> void expect_pair(GgufReader &reader, std::string_view key, T expected) {
  const auto kv = reader.parse_metadata_kv();
  const auto *value = std::get_if<T>(&kv.value);
  if (kv.key != key || !value || *value != expected) {
    throw std::runtime_error("Incorrect GGUF metadata for " + std::string(key));
  }
}

void test_consecutive_metadata() {
  MetadataFile file{7};
  file.key("general.architecture", 8);
  file.string("qwen3");
  file.key("test.unsigned", 4);
  file.u32(0xfedcba98);
  file.key("test.signed", 5);
  file.u32(0xfffffffe);
  file.key("test.float", 6);
  file.u32(0x3fc00000); // 1.5 in binary32
  file.key("test.off", 7);
  file.bytes.push_back(0);
  file.key("test.on", 7);
  file.bytes.push_back(1);
  file.key("test.empty", 8);
  file.string("");

  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  const auto first = reader.parse_metadata_kv();
  const auto value = std::get<std::string_view>(first.value);
  const auto *base = reinterpret_cast<const char *>(file.bytes.data());
  if (first.key != "general.architecture" || first.key.data() != base + 32 || value != "qwen3" ||
      value.data() != base + 64) {
    throw std::runtime_error("Incorrect GGUF string views");
  }
  expect_pair(reader, "test.unsigned", uint32_t{0xfedcba98});
  expect_pair(reader, "test.signed", int32_t{-2});
  expect_pair(reader, "test.float", 1.5f);
  expect_pair(reader, "test.off", false);
  expect_pair(reader, "test.on", true);
  expect_pair(reader, "test.empty", std::string_view{});
}

void expect_invalid_metadata(std::span<const std::byte> bytes, const char *failure) {
  GgufReader reader{bytes};
  reader.parse_header();
  try {
    reader.parse_metadata_kv();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error(failure);
}

void check_array(uint32_t tag, GgufMetadataType type, uint64_t count, auto write_elements) {
  MetadataFile file{2};
  file.key("test.items", 9);
  file.array(tag, count);
  const auto start = file.bytes.size();
  write_elements(file);
  const auto end = file.bytes.size();
  file.key("test.after", 4);
  file.u32(42);

  const auto bytes = file.as_bytes();
  GgufReader reader{bytes};
  reader.parse_header();
  const auto kv = reader.parse_metadata_kv();
  const auto view = std::get<GgufMetadataArrayView>(kv.value);
  if (kv.key != "test.items" || view.element_type != type || view.count != count ||
      view.data.data() != bytes.data() + start || view.data.size() != end - start) {
    throw std::runtime_error("Incorrect GGUF array view for tag " + std::to_string(tag));
  }
  expect_pair(reader, "test.after", uint32_t{42});

  for (auto size = valid_header.size(); size < end; ++size) {
    expect_invalid_metadata(bytes.first(size), "Accepted truncated array metadata");
  }
}

void test_array_views() {
  const auto numbers = [](MetadataFile &file) {
    file.u32(1);
    file.u32(2);
  };
  check_array(4, GgufMetadataType::UInt32, 2, numbers);
  check_array(5, GgufMetadataType::Int32, 2, numbers);
  check_array(6, GgufMetadataType::Float32, 2, numbers);
  check_array(7, GgufMetadataType::Bool, 3, [](MetadataFile &file) {
    // Array parsing checks bounds only. Leave the invalid byte for typed access.
    file.bytes.insert(file.bytes.end(), {0, 1, 2});
  });
  check_array(8, GgufMetadataType::String, 0, [](MetadataFile &) {});
  check_array(8, GgufMetadataType::String, 2, [](MetadataFile &file) {
    file.string("");
    file.string(std::string_view{"a\0b", 3});
  });
  check_array(9, GgufMetadataType::Array, 2, [](MetadataFile &file) {
    file.array(8, 1);
    file.string("nested");
    file.array(5, 1);
    file.u32(7);
  });
}

void test_array_depth() {
  const auto nested = [](int depth) {
    MetadataFile file;
    file.key("test.nested", 9);
    for (int i = 1; i < depth; ++i) {
      file.array(9, 1);
    }
    file.array(4, 0);
    return file;
  };
  const auto at_limit = nested(10);
  GgufReader reader{at_limit.as_bytes()};
  reader.parse_header();
  reader.parse_metadata_kv();

  const auto too_deep = nested(11);
  expect_invalid_metadata(too_deep.as_bytes(), "Accepted excessive GGUF array nesting");
}

void test_invalid_metadata() {
  MetadataFile unknown;
  unknown.key("test.unknown", 99);
  unknown.u64(0);
  expect_invalid_metadata(unknown.as_bytes(), "Accepted unsupported metadata type");

  MetadataFile unknown_array;
  unknown_array.key("test.unknown", 9);
  unknown_array.array(99, 0);
  expect_invalid_metadata(unknown_array.as_bytes(), "Accepted unsupported array element type");

  MetadataFile large_string;
  large_string.key("test.string", 8);
  large_string.u64(UINT64_MAX);
  expect_invalid_metadata(large_string.as_bytes(), "Accepted overflowing string length");

  MetadataFile large_array;
  large_array.key("test.array", 9);
  large_array.array(4, uint64_t{1} << 62); // Multiplying by four would wrap to zero.
  expect_invalid_metadata(large_array.as_bytes(), "Accepted overflowing array size");
}

void test_metadata_rollback() {
  MetadataFile file{2};
  file.key("test.first", 4);
  file.u32(17);
  file.key("test.flag", 7);
  file.bytes.push_back(2);

  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  expect_pair(reader, "test.first", uint32_t{17});
  try {
    reader.parse_metadata_kv();
  } catch (const std::runtime_error &) {
    // Repair the byte in place and retry the same entry on the same reader.
    file.bytes.back() = 1;
    expect_pair(reader, "test.flag", true);
    return;
  }
  throw std::runtime_error("Accepted invalid scalar boolean");
}
} // namespace

int main() {
  try {
    test_valid_header();
    test_truncated_headers();
    test_invalid_fields();
    test_consecutive_metadata();
    test_array_views();
    test_array_depth();
    test_invalid_metadata();
    test_metadata_rollback();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
