#include "sparse_tensor_view.h"

#include <cstdint>
#include <limits>

namespace infini::rt {
namespace {

constexpr auto kMaxIndex = std::numeric_limits<std::ptrdiff_t>::max();

// Check the largest reachable byte offset without touching device memory.
bool ValidComponent(const TensorView& tensor, Device device) {
  if (tensor.device() != device || tensor.strides().size() != tensor.ndim() ||
      tensor.dtype() < DataType::kInt8 || tensor.dtype() > DataType::kBool) {
    return false;
  }
  bool empty = false;
  for (TensorView::Size i = 0; i < tensor.ndim(); ++i) {
    if (tensor.stride(i) < 0 || tensor.size(i) > kMaxIndex) return false;
    empty |= tensor.size(i) == 0;
  }
  if (empty) return true;

  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
  const auto width = tensor.element_size();
  if (address == 0 || address % width != 0) return false;

  std::size_t offset = 0;
  for (TensorView::Size i = 0; i < tensor.ndim(); ++i) {
    const auto extent = tensor.size(i) - 1;
    const auto stride = static_cast<std::size_t>(tensor.stride(i));
    if (extent && stride > (kMaxIndex - offset) / extent) return false;
    offset += extent * stride;
  }
  return offset < kMaxIndex / width &&
         (offset + 1) * width <=
             std::numeric_limits<std::uintptr_t>::max() - address;
}

bool ValidMatrix(const TensorView& values, const TensorView::Shape& shape) {
  const auto& device = values.device();
  return shape.size() == 2 && shape[0] <= kMaxIndex && shape[1] <= kMaxIndex &&
         device.type() >= Device::Type::kCpu &&
         device.type() < Device::Type::kCount && device.index() >= 0 &&
         values.ndim() == 1 &&
         (values.size(0) == 0 || (shape[0] != 0 && shape[1] != 0)) &&
         ValidComponent(values, device);
}

}  // namespace

std::optional<SparseTensorView> SparseTensorView::Coo(const TensorView& indices,
                                                      const TensorView& values,
                                                      const Shape& shape,
                                                      bool is_coalesced) {
  if (!ValidMatrix(values, shape) || indices.ndim() != 2 ||
      indices.size(0) != 2 || indices.size(1) != values.size(0) ||
      indices.dtype() != DataType::kInt64 ||
      !ValidComponent(indices, values.device())) {
    return std::nullopt;
  }
  return SparseTensorView{CooMetadata{indices, is_coalesced}, values, shape};
}

std::optional<SparseTensorView> SparseTensorView::Csr(
    const TensorView& crow_indices, const TensorView& col_indices,
    const TensorView& values, const Shape& shape) {
  const auto type = crow_indices.dtype();
  if (!ValidMatrix(values, shape) || crow_indices.ndim() != 1 ||
      crow_indices.size(0) != shape[0] + 1 || col_indices.ndim() != 1 ||
      col_indices.size(0) != values.size(0) || col_indices.dtype() != type ||
      (type != DataType::kInt32 && type != DataType::kInt64) ||
      (type == DataType::kInt32 &&
       values.size(0) > std::numeric_limits<std::int32_t>::max()) ||
      !ValidComponent(crow_indices, values.device()) ||
      !ValidComponent(col_indices, values.device())) {
    return std::nullopt;
  }
  return SparseTensorView{CsrMetadata{crow_indices, col_indices}, values,
                          shape};
}

}  // namespace infini::rt
