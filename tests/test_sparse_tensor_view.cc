#include <infini/rt.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#include "test_helper.h"

using infini::rt::DataType;
using infini::rt::Device;
using infini::rt::SparseLayout;
using infini::rt::SparseTensorView;
using infini::rt::TensorView;

static_assert(!std::is_constructible_v<TensorView, SparseTensorView>);
static_assert(!std::is_constructible_v<SparseTensorView, TensorView>);

int main() {
  infini::rt::test::TestContext test;
  const Device cpu{Device::Type::kCpu};
  constexpr auto i64 = DataType::kInt64;
  constexpr auto i32 = DataType::kInt32;
  constexpr auto fp32 = DataType::kFloat32;
  std::int64_t coordinates[]{0, 1, 0, 1, 2};
  std::int32_t rows[]{0, 1, 1, 2}, columns[]{1, 2};
  float data[]{0, 99, 3};
  const TensorView indices{coordinates, {2, 2}, i64, cpu, {3, 1}};
  const TensorView values{data, {2}, fp32, cpu, {2}};
  const TensorView crow{rows, {4}, i32, cpu};
  const TensorView col{columns, {2}, i32, cpu};
  const TensorView::Shape shape{3, 4};

  const auto coo = SparseTensorView::Coo(indices, values, shape, true);
  const auto csr = SparseTensorView::Csr(crow, col, values, shape);
  if (!test.Expect(coo && csr, "Valid sparse views must construct.")) return 1;
  const auto copy = *coo;
  test.Expect(copy.layout() == SparseLayout::kCoo && copy.coo() &&
                  !copy.csr() && copy.coo()->is_coalesced &&
                  copy.coo()->indices.data() == coordinates &&
                  copy.coo()->indices.stride(0) == 3,
              "COO metadata must survive a copy.");
  test.Expect(csr->layout() == SparseLayout::kCsr && !csr->coo() &&
                  csr->csr() && csr->csr()->crow_indices.data() == rows &&
                  csr->csr()->col_indices.data() == columns,
              "CSR must retain both index views.");
  for (const auto* view : {&copy, &*csr}) {
    test.Expect(view->shape() == shape && view->ndim() == 2 &&
                    view->nnz() == 2 && view->values().data() == data &&
                    view->values().stride(0) == 2 && view->dtype() == fp32 &&
                    view->device() == cpu,
                "Views must borrow storage and count explicit zeros.");
  }

  const TensorView empty{nullptr, {0}, DataType::kFloat64, cpu};
  const auto zero =
      SparseTensorView::Coo({nullptr, {2, 0}, i64, cpu}, empty, {0, 5});
  test.Expect(zero && zero->nnz() == 0 && zero->dtype() == DataType::kFloat64,
              "Empty COO can borrow null buffers.");
  test.Expect(SparseTensorView::Csr({coordinates, {1}, i64, cpu},
                                    {nullptr, {0}, i64, cpu}, empty, {0, 0})
                  .has_value(),
              "Empty CSR still needs one row pointer.");
  test.Expect(
      !SparseTensorView::Coo(indices, values, {3}) &&
          !SparseTensorView::Coo(indices, values, {0, 4}) &&
          !SparseTensorView::Coo(indices, values, {1, 3, 4}) &&
          !SparseTensorView::Coo(indices, {data, {2, 1}, fp32, cpu}, shape),
      "Only matrices with scalar values are accepted.");
  test.Expect(
      !SparseTensorView::Coo({coordinates, {2, 1}, i64, cpu}, values, shape) &&
          !SparseTensorView::Coo({rows, {2, 2}, i32, cpu}, values, shape) &&
          !SparseTensorView::Coo({nullptr, {2, 2}, i64, cpu}, values, shape),
      "COO must validate index length, dtype and storage.");
  test.Expect(
      !SparseTensorView::Csr(col, col, values, shape) &&
          !SparseTensorView::Csr(crow, crow, values, shape) &&
          !SparseTensorView::Csr(crow, {coordinates, {2}, i64, cpu}, values,
                                 shape) &&
          !SparseTensorView::Csr({nullptr, {4}, i32, cpu}, col, values, shape),
      "CSR must validate the lengths, storage and matching index types.");
  const Device gpu{Device::Type::kNvidia, 1};
  const TensorView gpu_values{data, {2}, fp32, gpu};
  test.Expect(!SparseTensorView::Coo(indices, gpu_values, shape) &&
                  !SparseTensorView::Csr(
                      crow, col, {data, {2}, fp32, {cpu.type(), 1}}, shape),
              "A sparse view cannot mix devices or device indices.");
  test.Expect(
      SparseTensorView::Coo({coordinates, {2, 2}, i64, gpu}, gpu_values, shape)
          .has_value(),
      "Construction must not depend on an active device.");
  constexpr auto limit = std::numeric_limits<TensorView::Stride>::max();
  test.Expect(
      !SparseTensorView::Coo(indices, {data, {2}, fp32, cpu, {-1}}, shape) &&
          !SparseTensorView::Coo(indices, {data, {2}, fp32, cpu, {limit}},
                                 shape) &&
          !SparseTensorView::Coo({coordinates, {2, 2}, i64, cpu, {limit, 2}},
                                 values, shape),
      "Reject negative strides and overflowing byte offsets.");
  return test.ExitCode();
}
