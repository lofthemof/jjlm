#pragma once

#include <cstddef>
#include <functional>
#include <span>

namespace jjlm::detail {
inline bool overlaps(std::span<const std::byte> a, std::span<const std::byte> b) noexcept {
  if (a.empty() || b.empty()) {
    return false;
  }
  const std::less<const std::byte *> before;
  return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}
} // namespace jjlm::detail
