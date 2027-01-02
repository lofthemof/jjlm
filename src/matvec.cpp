#include "matvec.hpp"

#include "detail/span_overlap.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

void matvec_q8_0(const TensorView &weights, std::span<const float> input, std::span<float> output) {
  const auto &shape = weights.shape();
  if (weights.type() != TensorType::Q8_0 || shape.rank != 2) {
    throw std::invalid_argument("Expected a rank-2 Q8_0 weight matrix");
  }
  if (input.size() != shape.dimensions[0] || output.size() != shape.dimensions[1]) {
    throw std::invalid_argument("Vector lengths do not match the weight matrix");
  }
  const auto output_bytes = std::as_bytes(output);
  if (jjlm::detail::overlaps(output_bytes, std::as_bytes(input)) ||
      jjlm::detail::overlaps(output_bytes, weights.data())) {
    throw std::invalid_argument("Output overlaps input or weights");
  }

  const auto [elements_per_block, bytes_per_block] = block_layout(TensorType::Q8_0);
  const auto blocks_per_row = input.size() / elements_per_block;
  for (std::size_t row = 0; row < output.size(); ++row) {
    const auto bytes = weights.row(row);
    float row_sum = 0.0f;
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
      const auto block = bytes.subspan(b * bytes_per_block, bytes_per_block);
      _Float16 scale;
      std::memcpy(&scale, block.data(), sizeof(scale));

      float block_sum = 0.0f;
      for (std::size_t j = 0; j < elements_per_block; ++j) {
        const auto weight = std::bit_cast<std::int8_t>(block[sizeof(scale) + j]);
        block_sum += weight * input[b * elements_per_block + j];
      }
      row_sum += static_cast<float>(scale) * block_sum;
    }
    output[row] = row_sum;
  }
}
