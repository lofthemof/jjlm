#include "tensor_view.hpp"

#include <cstddef>
#include <span>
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

std::size_t TensorView::row_count() const noexcept {
  return shape_.dimensions[1] * shape_.dimensions[2] * shape_.dimensions[3];
}

std::span<const std::byte> TensorView::row(std::size_t index) const {
  if (index >= row_count()) {
    throw std::out_of_range("Tensor row index out of range");
  }
  return data_.subspan(index * strides_[1], strides_[1]);
}
