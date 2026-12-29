#pragma once

#include "tensor_view.hpp"

#include <cstddef>
#include <span>

void decode_row(const TensorView &tensor, std::size_t row, std::span<float> output);
