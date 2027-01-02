#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

enum class TensorType : std::uint32_t {
  F32 = 0,
  Q8_0 = 8,
};

struct TensorShape {
  std::uint32_t rank;
  std::array<std::uint64_t, 4> dimensions{1, 1, 1, 1};
};

struct BlockLayout {
  std::size_t elements_per_block;
  std::size_t bytes_per_block;
};

constexpr BlockLayout block_layout(TensorType type) {
  switch (type) {
    case TensorType::F32: {
      return {1, 4};
    }
    case TensorType::Q8_0: {
      return {32, 2 + 32};
    }
  }
  throw std::runtime_error("Unsupported tensor type");
}

constexpr std::size_t storage_size_bytes(TensorType type, const TensorShape &shape) {
  if (shape.rank == 0 || shape.rank > shape.dimensions.size()) {
    throw std::runtime_error("Invalid tensor rank");
  }

  std::uint64_t elements = 1;
  for (std::size_t i = 0; i < shape.dimensions.size(); ++i) {
    const auto extent = shape.dimensions[i];
    if (i >= shape.rank && extent != 1) {
      throw std::runtime_error("Unused tensor dimensions must be one");
    }
    if (extent == 0 || extent > INT64_MAX / elements) {
      throw std::runtime_error("Invalid tensor dimensions");
    }
    elements *= extent;
  }

  const auto [elements_per_block, bytes_per_block] = block_layout(type);
  if (shape.dimensions[0] % elements_per_block != 0) {
    throw std::runtime_error("Incomplete block in tensor row");
  }

  const auto blocks = elements / elements_per_block;
  if (blocks > SIZE_MAX / bytes_per_block) {
    throw std::runtime_error("Tensor storage size overflow");
  }
  return static_cast<std::size_t>(blocks) * bytes_per_block;
}
