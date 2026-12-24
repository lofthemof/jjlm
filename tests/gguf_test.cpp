#include "gguf.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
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

template <typename T> void expect_pair(GgufReader &reader, std::string_view key, T expected) {
  const auto kv = reader.parse_metadata_kv();
  const auto *value = std::get_if<T>(&kv.value);
  if (kv.key != key || !value || *value != expected) {
    throw std::runtime_error("Incorrect GGUF metadata for " + std::string(key));
  }
}

void test_consecutive_metadata() {
  GgufFixture file{7};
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
  GgufFixture file{2};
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
  const auto numbers = [](GgufFixture &file) {
    file.u32(1);
    file.u32(2);
  };
  check_array(4, GgufMetadataType::UInt32, 2, numbers);
  check_array(5, GgufMetadataType::Int32, 2, numbers);
  check_array(6, GgufMetadataType::Float32, 2, numbers);
  check_array(7, GgufMetadataType::Bool, 3, [](GgufFixture &file) {
    // Array parsing checks bounds only. Leave the invalid byte for typed access.
    file.bytes.insert(file.bytes.end(), {0, 1, 2});
  });
  check_array(8, GgufMetadataType::String, 0, [](GgufFixture &) {});
  check_array(8, GgufMetadataType::String, 2, [](GgufFixture &file) {
    file.string("");
    file.string(std::string_view{"a\0b", 3});
  });
  check_array(9, GgufMetadataType::Array, 2, [](GgufFixture &file) {
    file.array(8, 1);
    file.string("nested");
    file.array(5, 1);
    file.u32(7);
  });
}

void test_array_depth() {
  const auto nested = [](int depth) {
    GgufFixture file;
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
  GgufFixture unknown;
  unknown.key("test.unknown", 99);
  unknown.u64(0);
  expect_invalid_metadata(unknown.as_bytes(), "Accepted unsupported metadata type");

  GgufFixture unknown_array;
  unknown_array.key("test.unknown", 9);
  unknown_array.array(99, 0);
  expect_invalid_metadata(unknown_array.as_bytes(), "Accepted unsupported array element type");

  GgufFixture large_string;
  large_string.key("test.string", 8);
  large_string.u64(UINT64_MAX);
  expect_invalid_metadata(large_string.as_bytes(), "Accepted overflowing string length");

  GgufFixture large_array;
  large_array.key("test.array", 9);
  large_array.array(4, uint64_t{1} << 62); // Multiplying by four would wrap to zero.
  expect_invalid_metadata(large_array.as_bytes(), "Accepted overflowing array size");
}

void test_metadata_rollback() {
  GgufFixture file{2};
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

void test_consecutive_tensors() {
  GgufFixture file{1, 2};
  file.key("general.architecture", 8);
  file.string("qwen3");
  const auto start = file.bytes.size();
  file.tensor("output_norm.weight", {1024}, 0, 0);
  const auto second = file.bytes.size();
  file.tensor("token_embd.weight", {1024, 151936}, 8, 4096);

  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  reader.parse_metadata_kv();
  const auto norm = reader.parse_tensor_info();
  const auto *base = reinterpret_cast<const char *>(file.bytes.data());
  if (norm.name != "output_norm.weight" || norm.name.data() != base + start + 8 ||
      norm.shape.rank != 1 || norm.shape.dimensions != std::array<uint64_t, 4>{1024, 1, 1, 1} ||
      norm.type != TensorType::F32 || norm.offset != 0 || reader.position() != second) {
    throw std::runtime_error("Incorrect F32 descriptor after metadata");
  }
  const auto embedding = reader.parse_tensor_info();
  if (embedding.name != "token_embd.weight" || embedding.shape.rank != 2 ||
      embedding.shape.dimensions != std::array<uint64_t, 4>{1024, 151936, 1, 1} ||
      embedding.type != TensorType::Q8_0 || embedding.offset != 4096 ||
      reader.position() != file.bytes.size()) {
    throw std::runtime_error("Incorrect Q8_0 descriptor after F32 descriptor");
  }
}

void expect_invalid_tensor(std::span<const std::byte> bytes) {
  GgufReader reader{bytes};
  reader.parse_header();
  const auto start = reader.position();
  try {
    reader.parse_tensor_info();
  } catch (const std::runtime_error &) {
    if (reader.position() != start) {
      throw std::runtime_error("Failed tensor read advanced the cursor");
    }
    return;
  }
  throw std::runtime_error("Accepted an invalid tensor descriptor");
}

void test_tensor_boundaries() {
  GgufFixture file{0, 1};
  const std::string name(64, 'a');
  constexpr uint64_t large = uint64_t{1} << 32;
  file.tensor(name, {large, 2, 3, 4}, 8, large + 32);
  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  const auto info = reader.parse_tensor_info();
  if (info.name != name || info.shape.rank != 4 ||
      info.shape.dimensions != std::array<uint64_t, 4>{large, 2, 3, 4} ||
      info.offset != large + 32) {
    throw std::runtime_error("Incorrect tensor descriptor at field limits");
  }
  for (auto size = valid_header.size(); size < file.bytes.size(); ++size) {
    expect_invalid_tensor(file.as_bytes().first(size));
  }
}

void test_invalid_tensors() {
  const auto reject = [](std::string_view name, std::initializer_list<uint64_t> dimensions,
                         uint32_t type) {
    GgufFixture file{0, 1};
    file.tensor(name, dimensions, type, 0);
    expect_invalid_tensor(file.as_bytes());
  };
  reject("", {1}, 0);
  reject(std::string(65, 'a'), {1}, 0);
  reject(std::string_view{"a\0b", 3}, {1}, 0);
  reject("w", {}, 0);
  reject("w", {1, 2, 3, 4, 5}, 0);
  reject("w", {1, 0}, 0);
  reject("w", {UINT64_MAX}, 0);
  reject("w", {uint64_t{1} << 62, 2}, 0);
  reject("w", {SIZE_MAX / 4 + 1}, 0); // Element count fits, F32 byte count overflows.
  reject("w", {32}, 1);               // Unsupported F16
  reject("w", {16, 2}, 8);            // A whole block in total, but only half a block per row.
}

void test_tensor_storage_sizes() {
  const auto check = [](std::initializer_list<uint64_t> shape, uint32_t type,
                        std::size_t expected) {
    GgufFixture file{0, 1};
    file.tensor("w", shape, type, 0);
    GgufReader reader{file.as_bytes()};
    reader.parse_header();
    if (reader.parse_tensor_info().storage_size_bytes() != expected) {
      throw std::runtime_error("Incorrect GGUF tensor storage size");
    }
  };
  check({1024}, 0, 4096);
  check({2, 3, 4, 5}, 0, 480);
  check({SIZE_MAX / 4}, 0, SIZE_MAX - 3);
  check({32}, 8, 34);
  check({1024, 2}, 8, 2176);
  check({32, 2, 3, 4}, 8, 816);
  check({uint64_t{1} << 62}, 8, (uint64_t{1} << 57) * 34);
}

void test_tensor_data_offset() {
  GgufFixture file{0, 1};
  file.tensor("w", {1}, 0, 0); // Descriptor ends at byte 57.
  file.bytes.resize(64 + 4);
  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  reader.parse_tensor_info();
  if (reader.alignment() != 32 || reader.tensor_data_offset() != 64 || reader.position() != 57) {
    throw std::runtime_error("Incorrect default GGUF tensor alignment");
  }

  GgufFixture aligned{0, 1};
  aligned.tensor("weight_0", {1}, 0, 0);
  aligned.bytes.resize(64 + 4);
  GgufReader exact{aligned.as_bytes()};
  exact.parse_header();
  exact.parse_tensor_info();
  if (exact.tensor_data_offset() != 64) {
    throw std::runtime_error("Added padding to an aligned descriptor table");
  }

  GgufFixture custom{1, 1};
  custom.key("general.alignment", 4);
  custom.u32(64);
  custom.tensor("w", {1}, 0, 64);
  custom.bytes.resize(128 + 64 + 4);
  GgufReader overridden{custom.as_bytes()};
  overridden.parse_header();
  overridden.parse_metadata_kv();
  overridden.parse_tensor_info();
  if (overridden.alignment() != 64 || overridden.tensor_data_offset() != 128) {
    throw std::runtime_error("Ignored explicit GGUF tensor alignment");
  }

  GgufFixture empty{0, 0};
  GgufReader metadata_only{empty.as_bytes()};
  metadata_only.parse_header();
  if (metadata_only.tensor_data_offset() != empty.bytes.size()) {
    throw std::runtime_error("Expected padding without tensors");
  }
}

void test_invalid_tensor_offsets() {
  for (const uint64_t offset : {uint64_t{1}, UINT64_MAX - 31}) {
    GgufFixture file{0, 1};
    file.tensor("w", {32}, 8, offset); // The largest aligned offset plus 34 bytes wraps.
    expect_invalid_tensor(file.as_bytes());
  }

  GgufFixture file{1, 1};
  file.key("general.alignment", 4);
  file.u32(64);
  file.tensor("w", {1}, 0, 32);
  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  reader.parse_metadata_kv();
  try {
    reader.parse_tensor_info();
  } catch (const std::runtime_error &) {
    // Retry the same descriptor with an aligned offset.
    file.bytes[file.bytes.size() - 8] = 64;
    reader.parse_tensor_info();
    return;
  }
  throw std::runtime_error("Ignored explicit alignment for a tensor offset");
}

void expect_invalid_data_section(GgufReader &reader) {
  const auto end = reader.position();
  try {
    reader.tensor_data_offset();
  } catch (const std::runtime_error &) {
    if (reader.position() != end) {
      throw std::runtime_error("Failed data section validation advanced the cursor");
    }
    return;
  }
  throw std::runtime_error("Accepted an invalid GGUF data section");
}

void test_tensor_payload_bounds() {
  GgufFixture file{0, 1};
  file.tensor("w", {1}, 0, 0);
  file.bytes.resize(64 + 4);
  // Truncate within the alignment padding or the F32 payload.
  for (std::size_t size = 57; size < file.bytes.size(); ++size) {
    GgufReader reader{file.as_bytes().first(size)};
    reader.parse_header();
    reader.parse_tensor_info();
    expect_invalid_data_section(reader);
  }

  for (const uint64_t offset : {uint64_t{32}, uint64_t{64}, UINT64_MAX - 31}) {
    GgufFixture outside{0, 1};
    outside.tensor("w", {1}, 0, offset);
    outside.bytes.resize(64 + 32);
    GgufReader reader{outside.as_bytes()};
    reader.parse_header();
    reader.parse_tensor_info();
    expect_invalid_data_section(reader);
  }

  // The first descriptor reaches furthest. Its last Q8_0 block needs exactly 34 bytes.
  GgufFixture pair{0, 2};
  pair.tensor("q", {32}, 8, 32);
  pair.tensor("f", {1}, 0, 0);
  pair.bytes.resize(96 + 32 + 34);
  GgufReader reader{pair.as_bytes()};
  reader.parse_header();
  reader.parse_tensor_info();
  try {
    reader.tensor_data_offset();
    throw std::runtime_error("Validated payloads before reading the entire descriptor table");
  } catch (const std::logic_error &) {
  }
  reader.parse_tensor_info();
  if (reader.tensor_data_offset() != 96) {
    throw std::runtime_error("Incorrect GGUF data start for two tensors");
  }

  GgufReader truncated{pair.as_bytes().first(pair.bytes.size() - 1)};
  truncated.parse_header();
  truncated.parse_tensor_info();
  truncated.parse_tensor_info();
  expect_invalid_data_section(truncated);
}

void test_invalid_alignment() {
  const auto reject = [](uint32_t tag, uint32_t value) {
    GgufFixture file;
    file.key("general.alignment", tag);
    file.u32(value);
    expect_invalid_metadata(file.as_bytes(), "Accepted invalid GGUF alignment");
  };
  reject(5, 32); // Signed integer
  reject(4, 0);
  reject(4, 48);

  GgufFixture file{2};
  file.key("general.alignment", 4);
  file.u32(64);
  file.key("general.alignment", 4);
  file.u32(32);
  GgufReader reader{file.as_bytes()};
  reader.parse_header();
  reader.parse_metadata_kv();
  const auto start = reader.position();
  try {
    reader.parse_metadata_kv();
  } catch (const std::runtime_error &) {
    if (reader.position() != start || reader.alignment() != 64) {
      throw std::runtime_error("Duplicate alignment changed the reader state");
    }
    return;
  }
  throw std::runtime_error("Accepted duplicate GGUF alignment");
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
    test_consecutive_tensors();
    test_tensor_boundaries();
    test_invalid_tensors();
    test_tensor_storage_sizes();
    test_tensor_data_offset();
    test_invalid_tensor_offsets();
    test_tensor_payload_bounds();
    test_invalid_alignment();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
