#pragma once

#include "tensor.hpp"

#include <array>
#include <cstddef>
#include <span>

class TensorView {
private:
  std::span<const std::byte> data_;
  TensorType type_;
  TensorShape shape_;
  std::array<std::size_t, 4> strides_;

public:
  TensorView(std::span<const std::byte> data, TensorType type, TensorShape shape);

  std::span<const std::byte> data() const noexcept { return data_; }
  TensorType type() const noexcept { return type_; }
  const TensorShape &shape() const noexcept { return shape_; }
  const std::array<std::size_t, 4> &strides() const noexcept { return strides_; }

  std::size_t row_count() const noexcept;
  std::span<const std::byte> row(std::size_t index) const;
};
