#include "matvec.hpp"
#include "weight_decode.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>

namespace {
void check_product(const TensorView &weights, const std::array<float, 64> &input) {
  std::array<float, 2> output;
  output.fill(std::numeric_limits<float>::quiet_NaN());
  matvec_q8_0(weights, input, output);

  std::array<float, 64> decoded;
  for (std::size_t row = 0; row < output.size(); ++row) {
    decode_row(weights, row, decoded);
    float expected = 0.0f;
    for (std::size_t i = 0; i < input.size(); ++i) {
      expected += decoded[i] * input[i];
    }
    // Scaling after each block changes FP32 rounding, especially near cancellation.
    const float tolerance = 1e-5f + 1e-5f * std::abs(expected);
    if (!(std::abs(output[row] - expected) <= tolerance)) {
      throw std::runtime_error("Q8_0 matvec disagrees with the decoded dot product");
    }
  }
}

void test_products() {
  // Deliberately misalign the FP16 scales. Each row spans two blocks.
  alignas(2) std::array<std::byte, 1 + 4 * 34> storage{};
  const auto bytes = std::span{storage}.subspan(1);
  constexpr std::array<_Float16, 4> scales{0.03125, -0.09375, 0.015625, 0.0390625};
  for (std::size_t b = 0; b < scales.size(); ++b) {
    const auto block = bytes.subspan(b * 34, 34);
    std::memcpy(block.data(), &scales[b], sizeof(_Float16));
    for (std::size_t j = 0; j < 32; ++j) {
      block[2 + j] = static_cast<std::byte>((b * 73 + j * 17 + 128) % 256);
    }
  }
  const TensorView weights{bytes, TensorType::Q8_0, {2, {64, 2, 1, 1}}};
  std::array<float, 64> input{};
  check_product(weights, input);
  input[31] = -1.0f;
  input[32] = 2.0f;
  check_product(weights, input);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = (static_cast<float>(i) - 30.0f) / 37.0f;
  }
  check_product(weights, input);
}

void test_block_rounding() {
  // With scale 1.5, FP32 loses the unit before cancellation. Scaling each term
  // first would round the middle addition up by 2 instead.
  constexpr std::array<unsigned char, 34> block{0x00, 0x3e, 1, 1, 1};
  const TensorView weights{std::as_bytes(std::span{block}), TensorType::Q8_0, {2, {32, 1, 1, 1}}};
  const std::array<float, 32> input{0x1p24f, 1.0f, -0x1p24f};
  std::array<float, 1> output{99.0f};
  matvec_q8_0(weights, input, output);
  if (output[0] != 0.0f) {
    throw std::runtime_error("Expected FP32 accumulation before block scaling");
  }
}

void test_invalid_requests() {
  std::array<float, 65> storage{};
  storage.fill(99.0f);
  const auto original = storage;
  const auto input = std::span{storage}.first(32);
  const auto output = std::span{storage}.subspan(32, 2);
  const auto bytes = std::as_bytes(std::span{storage});
  const TensorView weights{bytes.last(68), TensorType::Q8_0, {2, {32, 2, 1, 1}}};
  const std::array<float, 64> floats{};
  const TensorView f32{std::as_bytes(std::span{floats}), TensorType::F32, weights.shape()};
  const TensorView rank3{weights.data(), TensorType::Q8_0, {3, {32, 2, 1, 1}}};

  const auto reject = [&](const TensorView &matrix, std::span<const float> x, std::span<float> y) {
    try {
      matvec_q8_0(matrix, x, y);
    } catch (const std::invalid_argument &) {
      if (storage != original) {
        throw std::runtime_error("Invalid matvec modified the output");
      }
      return;
    }
    throw std::runtime_error("Accepted invalid matvec arguments");
  };
  reject(f32, input, output);
  reject(rank3, input, output);
  reject(weights, input.first(31), output);
  reject(weights, std::span{storage}.first(33), std::span{storage}.subspan(33, 2));
  reject(weights, input, output.first(1));
  reject(weights, input, std::span{storage}.subspan(32, 3));
  reject(weights, input, input.first(2));
  reject(weights, input, std::span{storage}.subspan(31, 2));
  reject(weights, input, std::span{storage}.last(2));
  matvec_q8_0(weights, input, output); // Adjacent input and output are valid.
}
} // namespace

int main() {
  try {
    test_products();
    test_block_rounding();
    test_invalid_requests();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
