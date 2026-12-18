#pragma once

#include <cstddef>
#include <span>
#include <string>

class MappedFile {
private:
  void *addr_;
  std::size_t size_;

public:
  std::span<const std::byte> mapped_file;

  MappedFile(std::string file_path);
  ~MappedFile();

  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;
};
