#ifndef INFINI_RT_SPARSE_TENSOR_VIEW_H_
#define INFINI_RT_SPARSE_TENSOR_VIEW_H_

#include <optional>
#include <variant>

#include "tensor_view.h"

namespace infini::rt {

enum class SparseLayout { kCoo, kCsr };

// A two-dimensional matrix with scalar entries. The view owns its descriptors
// and borrows the component buffers. Factories never read index contents.
class SparseTensorView {
 public:
  using Shape = TensorView::Shape;
  using Size = TensorView::Size;

  struct CooMetadata {
    TensorView indices;

    // The caller guarantees sorted, unique coordinates when true.
    bool is_coalesced;
  };

  struct CsrMetadata {
    TensorView crow_indices;

    TensorView col_indices;
  };

  static std::optional<SparseTensorView> Coo(const TensorView& indices,
                                             const TensorView& values,
                                             const Shape& shape,
                                             bool is_coalesced = false);

  static std::optional<SparseTensorView> Csr(const TensorView& crow_indices,
                                             const TensorView& col_indices,
                                             const TensorView& values,
                                             const Shape& shape);

  SparseLayout layout() const {
    return coo() ? SparseLayout::kCoo : SparseLayout::kCsr;
  }

  Size ndim() const { return shape_.size(); }

  Size nnz() const { return values_.size(0); }

  Shape shape() const { return shape_; }

  DataType dtype() const { return values_.dtype(); }

  Device device() const { return values_.device(); }

  const TensorView& values() const& { return values_; }

  const CooMetadata* coo() const& {
    return std::get_if<CooMetadata>(&indices_);
  }

  const CsrMetadata* csr() const& {
    return std::get_if<CsrMetadata>(&indices_);
  }

  const TensorView& values() const&& = delete;

  const CooMetadata* coo() const&& = delete;

  const CsrMetadata* csr() const&& = delete;

 private:
  using Indices = std::variant<CooMetadata, CsrMetadata>;

  SparseTensorView(Indices indices, const TensorView& values,
                   const Shape& shape)
      : indices_{std::move(indices)}, values_{values}, shape_{shape} {}

  Indices indices_;

  TensorView values_;

  Shape shape_;
};

}  // namespace infini::rt

#endif  // INFINI_RT_SPARSE_TENSOR_VIEW_H_
