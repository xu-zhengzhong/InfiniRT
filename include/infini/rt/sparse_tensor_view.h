#ifndef INFINI_RT_SPARSE_TENSOR_VIEW_H_
#define INFINI_RT_SPARSE_TENSOR_VIEW_H_

#include <infini/rt/detail/tensor_view.h>

#include <optional>

namespace infini::rt {

enum class SparseLayout { kCoo, kCsr };

/// Owns the logical shape and component metadata. The caller keeps all buffers
/// alive until the last use on every participating stream has completed.
class SparseTensorView {
 public:
  using Size = TensorView::Size;

  using Shape = TensorView::Shape;

  using ShapeView = TensorView::ShapeView;

  /// Describes a vector with `indices` of shape [1, nnz] and scalar values.
  /// Invalid metadata yields `std::nullopt`. No component data is read.
  [[nodiscard]] static std::optional<SparseTensorView> Coo(
      const TensorView& indices, const TensorView& values, const Shape& size);

  /// Describes a matrix with one row offset per row plus a final offset.
  /// Invalid metadata yields `std::nullopt`. No component data is read.
  [[nodiscard]] static std::optional<SparseTensorView> Csr(
      const TensorView& crow_indices, const TensorView& col_indices,
      const TensorView& values, const Shape& size);

  SparseLayout layout() const noexcept {
    return crow_indices_ ? SparseLayout::kCsr : SparseLayout::kCoo;
  }

  ShapeView shape() const& noexcept { return {shape_.data(), shape_.size()}; }

  Shape shape() const&& { return shape_; }

  Size ndim() const noexcept { return shape_.size(); }

  /// Counts stored entries, including explicit zeros.
  Size nnz() const noexcept { return values_.size(0); }

  DataType dtype() const { return values_.dtype(); }

  Device device() const { return values_.device(); }

  const TensorView& values() const& noexcept { return values_; }

  /// Layout-specific accessors return `nullptr` for the other layout.
  const TensorView* indices() const& noexcept {
    return crow_indices_ ? nullptr : &indices_;
  }

  const TensorView* crow_indices() const& noexcept {
    return crow_indices_ ? &*crow_indices_ : nullptr;
  }

  const TensorView* col_indices() const& noexcept {
    return crow_indices_ ? &indices_ : nullptr;
  }

  const TensorView& values() const&& = delete;

  const TensorView* indices() const&& = delete;

  const TensorView* crow_indices() const&& = delete;

  const TensorView* col_indices() const&& = delete;

 private:
  SparseTensorView(const Shape& size, const TensorView& indices,
                   const TensorView& values,
                   const std::optional<TensorView>& crow_indices)
      : shape_{size},
        indices_{indices},
        values_{values},
        crow_indices_{crow_indices} {}

  const Shape shape_;

  const TensorView indices_;

  const TensorView values_;

  const std::optional<TensorView> crow_indices_;
};

}  // namespace infini::rt

#endif
