#include "gguf.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>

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
} // namespace

int main() {
  try {
    test_valid_header();
    test_truncated_headers();
    test_invalid_fields();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
