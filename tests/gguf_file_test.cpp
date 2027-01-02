#include "gguf_file.hpp"
#include "gguf_fixture.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

#include <unistd.h>

namespace {
class TemporaryFile {
public:
  std::string path = (std::filesystem::temp_directory_path() / "gguf-test-XXXXXX").string();

  explicit TemporaryFile(const GgufFixture &fixture) {
    const int fd = mkstemp(path.data());
    if (fd == -1) {
      throw std::runtime_error("Failed to create GGUF fixture");
    }
    const auto written = write(fd, fixture.bytes.data(), fixture.bytes.size());
    if (close(fd) != 0 || written < 0 ||
        static_cast<std::size_t>(written) != fixture.bytes.size()) {
      unlink(path.c_str());
      throw std::runtime_error("Failed to write GGUF fixture");
    }
  }

  ~TemporaryFile() { unlink(path.c_str()); }
  TemporaryFile(const TemporaryFile &) = delete;
  TemporaryFile &operator=(const TemporaryFile &) = delete;
};

template <typename Error> void expect_error(auto operation, const char *failure) {
  try {
    operation();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error(failure);
}

void expect_invalid(const GgufFixture &fixture, const char *failure) {
  const TemporaryFile file{fixture};
  expect_error<std::runtime_error>([&] { GgufFile{file.path}; }, failure);
}

// The descriptors are in reverse storage order. The F32 payload ends exactly at byte 32.
GgufFixture two_tensors(std::string_view matrix_name = "q", std::uint64_t matrix_offset = 32) {
  GgufFixture file{1, 2};
  file.key("general.architecture", 8);
  file.string("qwen3");
  file.tensor(matrix_name, {32, 2}, 8, matrix_offset);
  file.tensor("f", {8}, 0, 0);
  file.bytes.resize((file.bytes.size() + 31) / 32 * 32);
  file.bytes.insert(file.bytes.end(), 32, 0x11);
  file.bytes.insert(file.bytes.end(), 34, 0x22);
  file.bytes.insert(file.bytes.end(), 34, 0x33);
  return file;
}

void test_lookups() {
  const TemporaryFile file{two_tensors()};
  const GgufFile model{file.path};
  if (std::get<std::string_view>(model.metadata("general.architecture")) != "qwen3") {
    throw std::runtime_error("Wrong metadata value");
  }
  const auto &f = model.tensor("f");
  const auto &q = model.tensor("q");
  if (f.type() != TensorType::F32 || f.row_count() != 1 || f.row(0).size() != 32 ||
      f.row(0).front() != std::byte{0x11} || q.type() != TensorType::Q8_0 || q.row_count() != 2 ||
      q.row(0).size() != 34 || q.row(0).front() != std::byte{0x22} ||
      q.row(1).back() != std::byte{0x33}) {
    throw std::runtime_error("Wrong tensor lookup for out-of-order descriptors");
  }
  expect_error<std::out_of_range>([&] { model.metadata("missing"); }, "Accepted missing key");
  expect_error<std::out_of_range>([&] { model.tensor("missing"); }, "Accepted missing tensor");
}

void test_invalid_files() {
  GgufFixture duplicate{2};
  for (std::uint32_t i = 0; i < 2; ++i) {
    duplicate.key("key", 4);
    duplicate.u32(i);
  }
  expect_invalid(duplicate, "Accepted duplicate metadata key");
  expect_invalid(two_tensors("f"), "Accepted duplicate tensor name");
  expect_invalid(two_tensors("q", 0), "Accepted identical tensor offsets");

  // Both offsets are aligned, but a 34-byte block overlaps the next tensor by two bytes.
  GgufFixture overlap{0, 2};
  overlap.tensor("q", {32}, 8, 0);
  overlap.tensor("f", {1}, 0, 32);
  overlap.bytes.resize(96 + 36);
  expect_invalid(overlap, "Accepted partial tensor overlap");

  expect_invalid(GgufFixture{UINT64_MAX, 0}, "Accepted impossible metadata count");
  expect_invalid(GgufFixture{0, UINT64_MAX}, "Accepted impossible tensor count");
  auto truncated = two_tensors();
  truncated.bytes.pop_back();
  expect_invalid(truncated, "Accepted truncated final row");
}
} // namespace

int main() {
  try {
    test_lookups();
    test_invalid_files();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
