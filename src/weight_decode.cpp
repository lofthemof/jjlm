#include "weight_decode.hpp"
#include "tensor.hpp"
#include "tensor_view.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

void decode_row(const TensorView &tensor, std::size_t row, std::span<float> output) {
  const auto elements_per_row = tensor.shape().dimensions[0];
  const auto tensor_row = tensor.row(row);
  if (output.size() < elements_per_row) {
    throw std::invalid_argument("Output buffer is too small for the row");
  }

  switch (tensor.type()) {
    case (TensorType::F32): {
      std::memcpy(output.data(), tensor_row.data(), tensor_row.size_bytes());
      break;
    }
    case (TensorType::Q8_0): {
      const auto [elements_per_block, bytes_per_block] = block_layout(TensorType::Q8_0);
      const auto blocks_per_row = elements_per_row / elements_per_block;
      for (std::size_t i = 0; i < blocks_per_row; i++) {
        const auto block = tensor_row.subspan(i * bytes_per_block, bytes_per_block);

        _Float16 scale_fp16;
        std::memcpy(&scale_fp16, block.data(), sizeof(scale_fp16));
        const float scale = static_cast<float>(scale_fp16);

        for (std::size_t j = 0; j < elements_per_block; j++) {
          std::int8_t quantized;
          std::memcpy(&quantized, block.data() + sizeof(scale_fp16) + j, sizeof(quantized));
          const float scaled = scale * quantized;
          output[i * elements_per_block + j] = scaled;
        }
      }
      break;
    }
    default: {
      throw std::runtime_error("Unsupported tensor type");
    }
  };
}
