#include "tensor_view.hpp"

#include <array>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {
constexpr TensorShape matrix_stack{3, {64, 3, 2, 1}};
static_assert(storage_size_bytes(TensorType::F32, matrix_stack) == 1536);
static_assert(storage_size_bytes(TensorType::Q8_0, matrix_stack) == 408);

template <typename Function> void expect_rejection(Function construct) {
  try {
    construct();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("Accepted invalid tensor");
}

void test_views() {
  std::array<std::byte, 1536> bytes{};
  const TensorView dense{bytes, TensorType::F32, matrix_stack};
  if (dense.strides() != std::array<std::size_t, 4>{4, 256, 768, 1536}) {
    throw std::runtime_error("Incorrect F32 strides");
  }

  const auto payload = std::span{bytes}.subspan(32, 408);
  auto shape = matrix_stack;
  const TensorView quantized{payload, TensorType::Q8_0, shape};
  shape.dimensions[0] = 32;
  if (quantized.data().data() != payload.data() || quantized.data().size() != payload.size() ||
      quantized.type() != TensorType::Q8_0 || quantized.shape().rank != matrix_stack.rank ||
      quantized.shape().dimensions != matrix_stack.dimensions ||
      quantized.strides() != std::array<std::size_t, 4>{34, 68, 204, 408}) {
    throw std::runtime_error("Incorrect Q8_0 view");
  }
  for (const auto size : {407u, 409u}) {
    expect_rejection(
        [&] { TensorView{std::span{bytes}.first(size), TensorType::Q8_0, matrix_stack}; });
  }
}

void test_invalid_shapes() {
  for (const auto rank : {0u, 5u}) {
    expect_rejection([&] { storage_size_bytes(TensorType::F32, TensorShape{rank}); });
  }
  expect_rejection([] { storage_size_bytes(TensorType::F32, {1, {2, 3, 1, 1}}); });
  std::array<std::byte, 34> bytes{};
  expect_rejection([&] { TensorView{bytes, TensorType::Q8_0, {2, {16, 2, 1, 1}}}; });
}
} // namespace

int main() {
  try {
    test_views();
    test_invalid_shapes();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
