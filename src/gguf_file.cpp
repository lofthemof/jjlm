#include "gguf_file.hpp"

#include "gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

GgufFile::GgufFile(std::string file_path) : file_(file_path) {
  GgufReader reader{file_.mapped_file};
  const auto header = reader.parse_header();
  for (std::uint64_t i = 0; i < header.metadata_count; ++i) {
    const auto kv = reader.parse_metadata_kv();
    if (!metadata_.try_emplace(kv.key, kv.value).second) {
      throw std::runtime_error("Duplicate GGUF metadata key");
    }
  }
  std::vector<GgufTensorInfo> tensor_infos;
  for (std::uint64_t i = 0; i < header.tensor_count; ++i) {
    tensor_infos.push_back(reader.parse_tensor_info());
  }

  const auto data_offset = reader.tensor_data_offset();
  std::ranges::sort(tensor_infos, {}, &GgufTensorInfo::offset);

  std::uint64_t previous_end = 0;
  tensors_.reserve(tensor_infos.size());
  for (const auto &info : tensor_infos) {
    if (info.offset < previous_end) {
      throw std::runtime_error("Overlapping tensor offset");
    }
    const auto payload_size = info.storage_size_bytes();
    previous_end = info.offset + payload_size;
    const auto absolute_offset = data_offset + info.offset;
    TensorView view{file_.mapped_file.subspan(absolute_offset, payload_size), info.type,
                    info.shape};
    if (!tensors_.try_emplace(info.name, view).second) {
      throw std::runtime_error("Duplicate GGUF tensor name");
    }
  }
}

const TensorView &GgufFile::tensor(std::string_view tensor_name) const {
  return tensors_.at(tensor_name);
}

const GgufMetadataValue &GgufFile::metadata(std::string_view key) const {
  return metadata_.at(key);
}
