#include "mapped_file.hpp"

#include <exception>
#include <iostream>

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <filepath>\n";
    return 1;
  }
  try {
    MappedFile file{argv[1]};
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
