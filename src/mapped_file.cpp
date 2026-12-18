#include "mapped_file.hpp"

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
class FileDescriptor {
private:
  int fd_;

public:
  explicit FileDescriptor(const std::string &path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ == -1) {
      throw std::runtime_error(std::string("Failed to open file: ") + std::strerror(errno));
    }
  }

  ~FileDescriptor() { close(fd_); }

  int get() const noexcept { return fd_; }

  FileDescriptor(const FileDescriptor &) = delete;
  FileDescriptor &operator=(const FileDescriptor &) = delete;
};

} // namespace

MappedFile::MappedFile(std::string file_path) {
  FileDescriptor fd{file_path};
  struct stat info{};
  const int result = fstat(fd.get(), &info);
  if (result == -1) {
    throw std::runtime_error(std::string("Failed to get fd stats: ") + std::strerror(errno));
  }

  if (info.st_size < 1) {
    throw std::runtime_error("Empty file");
  }

  size_ = static_cast<std::size_t>(info.st_size);

  addr_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd.get(), 0);
  if (addr_ == MAP_FAILED) {
    throw std::runtime_error(std::string("Failed to get mmap: ") + std::strerror(errno));
  }

  mapped_file = {
      static_cast<const std::byte *>(addr_),
      size_,
  };
}

MappedFile::~MappedFile() {
  munmap(addr_, size_);
}
