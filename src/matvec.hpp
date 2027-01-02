#pragma once

#include "tensor_view.hpp"

#include <span>

void matvec_q8_0(const TensorView &weights, std::span<const float> input, std::span<float> output);
