#include "weight_decode.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
template <typename Error> void expect_error(auto operation, const char *failure) {
  try {
    operation();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error(failure);
}

void check_invalid_requests(const TensorView &view) {
  const auto width = view.shape().dimensions[0];
  std::vector<float> output(width, 99.0f);
  const auto original = output;
  expect_error<std::invalid_argument>(
      [&] { decode_row(view, 0, std::span{output}.first(width - 1)); },
      "Accepted short output buffer");
  expect_error<std::out_of_range>(
      [&] { decode_row(view, view.row_count(), output); }, "Accepted invalid row index");
  if (output != original) {
    throw std::runtime_error("Invalid decode modified the output");
  }
}

void test_output_overlap(TensorType type) {
  constexpr std::size_t width = 32;
  const TensorShape shape{2, {width, 2, 1, 1}};
  const auto payload_size = storage_size_bytes(type, shape);
  std::array<float, 4 * width> storage{};
  storage.fill(99.0f);
  const std::span buffer{storage};
  const auto source = buffer.subspan(width, payload_size / sizeof(float));
  std::ranges::fill(source, 1.0f);
  const TensorView view{std::as_bytes(source), type, shape};
  const auto end = width + source.size();
  const auto original = storage;

  const auto reject = [&](std::size_t start) {
    expect_error<std::invalid_argument>(
        [&] { decode_row(view, 0, buffer.subspan(start, width)); },
        "Accepted output overlapping tensor storage");
    if (storage != original) {
      throw std::runtime_error("Rejected decode modified storage");
    }
  };
  reject(width);
  reject(1);
  reject(end - 1);

  decode_row(view, 0, buffer);
  if (!std::ranges::equal(buffer.subspan(width), std::span{original}.subspan(width))) {
    throw std::runtime_error("Decode changed the unused output tail");
  }
  decode_row(view, 0, buffer.subspan(end, width));
  if (!std::ranges::equal(buffer.first(width), buffer.subspan(end, width))) {
    throw std::runtime_error("Adjacent decode results disagree");
  }
}

void test_f32() {
  constexpr std::array<float, 6> values{1.25f, 0.0f, -7.5f, -0.25f, 16.0f, 2.5f};
  alignas(float) std::array<std::byte, 1 + sizeof(values)> storage{};
  const auto bytes = std::span{storage}.subspan(1);
  std::memcpy(bytes.data(), values.data(), bytes.size());
  const TensorView view{bytes, TensorType::F32, {2, {3, 2, 1, 1}}};
  std::array<float, 4> output{};
  output.fill(99.0f);
  decode_row(view, 1, output);
  if (output != std::array{-0.25f, 16.0f, 2.5f, 99.0f}) {
    throw std::runtime_error("Incorrect F32 row or overwritten output tail");
  }
  decode_row(view, 0, std::span{output}.first(3));
  if (output != std::array{1.25f, 0.0f, -7.5f, 99.0f}) {
    throw std::runtime_error("Incorrect first F32 row");
  }
  check_invalid_requests(view);
}

void test_q8_0_block() {
  // Start one byte past alignment. The little-endian FP16 scale 0x3800 is 0.5.
  alignas(2) std::array<unsigned char, 1 + 34> storage{0, 0x00, 0x38, 0xfa, 0, 4, 0x80, 0x7f, 0xff};
  const TensorView view{
      std::as_bytes(std::span{storage}).subspan(1), TensorType::Q8_0, {1, {32, 1, 1, 1}}};
  std::array<float, 32> output{};
  output.fill(99.0f);
  decode_row(view, 0, output);
  if (output != std::array<float, 32>{-3.0f, 0.0f, 2.0f, -64.0f, 63.5f, -0.5f}) {
    throw std::runtime_error("Incorrect Q8_0 scale or signed weights");
  }
  check_invalid_requests(view);
}

void test_q8_0_rows() {
  // Two blocks per row. The same quantized value straddles both block boundaries.
  std::array<unsigned char, 4 * 34> bytes{};
  bytes[1] = 0x3c;       // 1.0
  bytes[34 + 1] = 0x40;  // 2.0
  bytes[68 + 1] = 0x34;  // 0.25
  bytes[102 + 1] = 0xb8; // -0.5
  for (std::size_t offset = 0; offset < bytes.size(); offset += 34) {
    bytes[offset + 2] = 6;
    bytes[offset + 33] = 6;
  }
  const TensorView view{std::as_bytes(std::span{bytes}), TensorType::Q8_0, {2, {64, 2, 1, 1}}};
  std::array<float, 65> output{};
  output.fill(99.0f);
  std::array<float, 65> expected{};
  expected.back() = 99.0f;
  expected[0] = expected[31] = 6.0f;
  expected[32] = expected[63] = 12.0f;
  decode_row(view, 0, output);
  if (output != expected) {
    throw std::runtime_error("Incorrect Q8_0 block boundary or overwritten output tail");
  }
  expected[0] = expected[31] = 1.5f;
  expected[32] = expected[63] = -3.0f;
  decode_row(view, 1, output);
  if (output != expected) {
    throw std::runtime_error("Incorrect second Q8_0 row");
  }
}
} // namespace

int main() {
  try {
    test_f32();
    test_q8_0_block();
    test_q8_0_rows();
    test_output_overlap(TensorType::F32);
    test_output_overlap(TensorType::Q8_0);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
