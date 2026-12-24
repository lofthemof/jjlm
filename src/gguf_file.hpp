#pragma once

#include "gguf.hpp"
#include "mapped_file.hpp"
#include "tensor_view.hpp"

#include <string>
#include <string_view>
#include <unordered_map>

class GgufFile {
private:
  MappedFile file_;
  std::unordered_map<std::string_view, GgufMetadataValue> metadata_;
  std::unordered_map<std::string_view, TensorView> tensors_;

public:
  GgufFile(std::string file_path);

  const GgufMetadataValue &metadata(std::string_view key) const;
  const TensorView &tensor(std::string_view tensor_name) const;
};
