#include <infini/rt/sparse_tensor_view.h>

#include <cstdint>
#include <limits>

namespace infini::rt {
namespace {

using Size = TensorView::Size;

constexpr Size kMaxIndex = std::numeric_limits<std::int32_t>::max();

bool ValidStorage(const TensorView& tensor, Size length) {
  if (length == 0) return true;
  const Size width = tensor.element_size();
  if (tensor.data() == nullptr ||
      length > std::numeric_limits<Size>::max() / width) {
    return false;
  }

  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
  return length * width - 1 <=
         std::numeric_limits<std::uintptr_t>::max() - address;
}

bool ValidVector(const TensorView& tensor, DataType dtype) {
  return tensor.ndim() == 1 && tensor.strides().size() == 1 &&
         tensor.IsContiguous() && tensor.dtype() == dtype &&
         ValidStorage(tensor, tensor.size(0));
}

bool ValidValues(const TensorView& values) {
  const auto& device = values.device();
  return device.type() >= Device::Type::kCpu &&
         device.type() < Device::Type::kCount && device.index() >= 0 &&
         ValidVector(values, DataType::kFloat32);
}

bool ValidCsrIndices(const TensorView& indices, Size length,
                     const Device& device) {
  return indices.device() == device && ValidVector(indices, DataType::kInt32) &&
         indices.size(0) == length;
}

bool ValidCooIndices(const TensorView& indices, Size nnz,
                     const Device& device) {
  if (indices.ndim() != 2 || indices.size(0) != 1 || indices.size(1) != nnz ||
      indices.strides().size() != 2 || indices.dtype() != DataType::kInt32 ||
      indices.device() != device || !ValidStorage(indices, nnz)) {
    return false;
  }

  // The default strides for [1, 0] are [0, 1]. Dense contiguity rejects
  // that leading zero stride as a broadcast.
  if (nnz == 0) {
    return (indices.stride(0) == 0 || indices.stride(0) == 1) &&
           indices.stride(1) == 1;
  }
  return indices.IsContiguous();
}

}  // namespace

std::optional<SparseTensorView> SparseTensorView::Coo(const TensorView& indices,
                                                      const TensorView& values,
                                                      const Shape& size) {
  if (size.size() != 1 || !ValidValues(values)) return std::nullopt;

  const Size nnz = values.size(0);
  // Zero-based coordinates can address one more entry than the maximum index.
  if (nnz > size[0] || nnz > kMaxIndex + 1 ||
      !ValidCooIndices(indices, nnz, values.device())) {
    return std::nullopt;
  }
  return SparseTensorView{size, indices, values, std::nullopt};
}

std::optional<SparseTensorView> SparseTensorView::Csr(
    const TensorView& crow_indices, const TensorView& col_indices,
    const TensorView& values, const Shape& size) {
  if (size.size() != 2 || !ValidValues(values)) return std::nullopt;

  const Size rows = size[0];
  const Size cols = size[1];
  const Size nnz = values.size(0);
  // The final int32 offset stores `nnz`. Avoid overflow in `rows * cols`.
  if (rows == std::numeric_limits<Size>::max() || nnz > kMaxIndex ||
      (nnz != 0 && (cols == 0 || (nnz - 1) / cols >= rows)) ||
      !ValidCsrIndices(crow_indices, rows + 1, values.device()) ||
      !ValidCsrIndices(col_indices, nnz, values.device())) {
    return std::nullopt;
  }
  return SparseTensorView{size, col_indices, values, crow_indices};
}

}  // namespace infini::rt
