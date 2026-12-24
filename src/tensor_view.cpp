#include "tensor_view.hpp"

#include <stdexcept>

TensorView::TensorView(std::span<const std::byte> data, TensorType type, TensorShape shape)
    : data_(data), type_(type), shape_(shape) {
  if (data_.size() != storage_size_bytes(type_, shape_)) {
    throw std::runtime_error("Tensor payload size does not match its type and shape");
  }

  const auto [elements_per_block, bytes_per_block] = block_layout(type_);
  strides_[0] = bytes_per_block;
  strides_[1] = bytes_per_block * (shape_.dimensions[0] / elements_per_block);
  for (std::size_t i = 2; i < strides_.size(); ++i) {
    strides_[i] = strides_[i - 1] * shape_.dimensions[i - 1];
  }
}
