#include <infini/rt.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "test_helper.h"

namespace {

using infini::rt::DataType;
using infini::rt::Device;
using infini::rt::SparseLayout;
using infini::rt::SparseTensorView;
using infini::rt::TensorView;
using infini::rt::test::TestContext;
using Shape = TensorView::Shape;
using Size = TensorView::Size;

constexpr auto kInt = DataType::kInt32;
constexpr auto kFloat = DataType::kFloat32;
const Device kCpu{Device::Type::kCpu};

static_assert(!std::is_constructible_v<TensorView, SparseTensorView>);
static_assert(!std::is_constructible_v<SparseTensorView, TensorView>);
static_assert(!std::is_convertible_v<const SparseTensorView&, TensorView>);
static_assert(!std::is_convertible_v<TensorView, SparseTensorView>);

using View = const SparseTensorView&;
static_assert(std::is_same_v<decltype(std::declval<View>().shape()),
                             TensorView::ShapeView>);
static_assert(
    std::is_same_v<decltype(std::declval<SparseTensorView>().shape()), Shape>);
static_assert(std::is_same_v<
              decltype(std::declval<const SparseTensorView>().shape()), Shape>);
static_assert(std::is_same_v<decltype(std::declval<View>().dtype()), DataType>);
static_assert(std::is_same_v<decltype(std::declval<View>().device()), Device>);

template <typename T>
using Values = decltype(std::declval<T>().values());

template <typename T>
using Indices = decltype(std::declval<T>().indices());

template <typename T>
using Crow = decltype(std::declval<T>().crow_indices());

template <typename T>
using Col = decltype(std::declval<T>().col_indices());

template <typename T>
using Data = decltype(std::declval<T>().data());

template <typename T>
using Strides = decltype(std::declval<T>().strides());

template <template <typename> class Access, typename T, typename = void>
inline constexpr bool kCanBorrow = false;

template <template <typename> class Access, typename T>
inline constexpr bool kCanBorrow<Access, T, std::void_t<Access<T>>> = true;

template <template <typename> class Access, typename Result>
inline constexpr bool kReadOnlyBorrow =
    std::is_same_v<Access<View>, Result> &&
    std::is_same_v<Access<SparseTensorView&>, Result> &&
    !kCanBorrow<Access, SparseTensorView&&> &&
    !kCanBorrow<Access, const SparseTensorView&&>;

static_assert(kReadOnlyBorrow<Values, const TensorView&>);
static_assert(kReadOnlyBorrow<Indices, const TensorView*>);
static_assert(kReadOnlyBorrow<Crow, const TensorView*>);
static_assert(kReadOnlyBorrow<Col, const TensorView*>);
static_assert(!kCanBorrow<Data, SparseTensorView&>);
static_assert(!kCanBorrow<Strides, SparseTensorView&>);

void TestCoo(TestContext* test) {
  std::int32_t indices[]{0, 2, 5};
  float values[]{3, 0, -2};
  Shape size{6};
  auto original = SparseTensorView::Coo({indices, {1, 3}, kInt, kCpu},
                                        {values, {3}, kFloat, kCpu}, size);
  static_assert(
      std::is_same_v<decltype(original), std::optional<SparseTensorView>>);
  if (!test->Expect(original.has_value(), "COO construction should succeed."))
    return;

  size[0] = 0;
  auto copy = *original;
  original.reset();
  const auto view = std::move(copy);
  test->Expect(view.layout() == SparseLayout::kCoo && view.ndim() == 1 &&
                   view.shape() == Shape{6} && view.nnz() == 3 &&
                   view.dtype() == kFloat && view.device() == kCpu,
               "COO should own its shape and count explicit zeros.");
  test->Expect(view.indices() && view.indices()->data() == indices &&
                   view.indices()->shape() == Shape{1, 3} &&
                   view.indices()->strides() == TensorView::Strides{3, 1} &&
                   !view.crow_indices() && !view.col_indices(),
               "COO should expose only the original coordinate view.");
  test->Expect(
      view.values().data() == values && view.values().shape() == Shape{3},
      "COO copies and moves should borrow the same values.");
}

void TestCsr(TestContext* test) {
  std::int32_t rows[]{0, 2, 2, 4};
  std::int32_t cols[]{0, 1, 1, 3};
  float values[]{1, 2, -1, 3};
  auto original =
      SparseTensorView::Csr({rows, {4}, kInt, kCpu}, {cols, {4}, kInt, kCpu},
                            {values, {4}, kFloat, kCpu}, {3, 4});
  static_assert(
      std::is_same_v<decltype(original), std::optional<SparseTensorView>>);
  if (!test->Expect(original.has_value(), "CSR should allow empty rows."))
    return;

  auto copy = *original;
  original.reset();
  const auto view = std::move(copy);
  test->Expect(view.layout() == SparseLayout::kCsr && view.ndim() == 2 &&
                   view.shape() == Shape{3, 4} && view.nnz() == 4 &&
                   view.dtype() == kFloat && view.device() == kCpu,
               "CSR should preserve the logical matrix metadata.");
  test->Expect(!view.indices() && view.crow_indices() && view.col_indices() &&
                   view.crow_indices()->data() == rows &&
                   view.col_indices()->data() == cols &&
                   view.values().data() == values,
               "CSR copies and moves should borrow all three buffers.");

  std::int32_t output_rows[4], output_cols[4];
  float output_values[4];
  test->Expect(SparseTensorView::Csr({output_rows, {4}, kInt, kCpu},
                                     {output_cols, {4}, kInt, kCpu},
                                     {output_values, {4}, kFloat, kCpu}, {3, 2})
                   .has_value(),
               "Allocated CSR output buffers may be uninitialized.");
}

void TestEmpty(TestContext* test) {
  const TensorView values{nullptr, {0}, kFloat, kCpu};
  const TensorView indices{nullptr, {1, 0}, kInt, kCpu};
  const auto empty = SparseTensorView::Coo(indices, values, {0});
  test->Expect(empty && empty->nnz() == 0 && empty->indices() &&
                   empty->indices()->strides() == TensorView::Strides{0, 1},
               "Zero-length COO should accept its default strides.");
  test->Expect(
      SparseTensorView::Coo({nullptr, {1, 0}, kInt, kCpu, {1, 1}}, values, {6})
          .has_value(),
      "Empty COO should accept unit strides.");
  test->Expect(!SparseTensorView::Coo({nullptr, {1, 0}, kInt, kCpu, {1, 2}},
                                      values, {6}),
               "Empty COO should reject a non-unit inner stride.");

  std::int32_t rows[]{0, 0, 0};
  const TensorView cols{nullptr, {0}, kInt, kCpu};
  for (const Shape& size :
       {Shape{0, 0}, Shape{0, 3}, Shape{2, 0}, Shape{2, 3}}) {
    const auto csr = SparseTensorView::Csr({rows, {size[0] + 1}, kInt, kCpu},
                                           cols, values, size);
    test->Expect(csr && csr->nnz() == 0 && csr->shape() == size,
                 "Empty CSR should preserve both dimensions.");
  }
  test->Expect(
      !SparseTensorView::Csr({nullptr, {1}, kInt, kCpu}, cols, values, {0, 3}),
      "Zero-row CSR still requires one stored row pointer.");
}

void TestInvalidMetadata(TestContext* test) {
  std::int32_t rows[]{0, 1, 2}, cols[]{0, 1};
  float data[]{0, 1};
  const TensorView indices{cols, {1, 2}, kInt, kCpu};
  const TensorView crow{rows, {3}, kInt, kCpu};
  const TensorView col{cols, {2}, kInt, kCpu};
  const TensorView values{data, {2}, kFloat, kCpu};
  const Shape size{2, 2};

  test->Expect(!SparseTensorView::Coo(indices, values, {}) &&
                   !SparseTensorView::Coo(indices, values, size) &&
                   !SparseTensorView::Coo(indices, values, {1}),
               "COO requires a vector large enough for distinct indices.");
  test->Expect(!SparseTensorView::Csr(crow, col, values, {2}) &&
                   !SparseTensorView::Csr(crow, col, values, {2, 2, 1}) &&
                   !SparseTensorView::Csr(crow, col, values, {2, 0}) &&
                   !SparseTensorView::Csr(col, col, values, {1, 1}),
               "CSR requires a matrix large enough for distinct entries.");

  const auto bad_indices = [&](const TensorView& t) {
    return !SparseTensorView::Coo(t, values, {2});
  };
  test->Expect(bad_indices(col) && bad_indices({cols, {2, 1}, kInt, kCpu}) &&
                   bad_indices({cols, {1, 1}, kInt, kCpu}),
               "COO coordinates must have shape `[1, nnz]`.");
  test->Expect(bad_indices({cols, {1, 2}, DataType::kInt64, kCpu}) &&
                   bad_indices({nullptr, {1, 2}, kInt, kCpu}) &&
                   bad_indices({cols, {1, 2}, kInt, kCpu, {2}}) &&
                   bad_indices({cols, {1, 2}, kInt, kCpu, {4, 2}}),
               "COO should reject invalid coordinate metadata.");

  const auto bad_csr = [&](const TensorView& r, const TensorView& c) {
    return !SparseTensorView::Csr(r, c, values, size);
  };
  test->Expect(bad_csr(col, col) && bad_csr(crow, crow) &&
                   bad_csr({rows, {1, 3}, kInt, kCpu}, col) &&
                   bad_csr(crow, indices),
               "CSR should reject invalid row and column shapes.");
  test->Expect(bad_csr({rows, {3}, DataType::kInt64, kCpu}, col) &&
                   bad_csr(crow, {cols, {2}, DataType::kUInt32, kCpu}) &&
                   bad_csr({rows, {3}, kInt, kCpu, {0}}, col) &&
                   bad_csr(crow, {cols, {2}, kInt, kCpu, {-1}}) &&
                   bad_csr(crow, {nullptr, {2}, kInt, kCpu}),
               "CSR should reject invalid index metadata.");

  const auto bad_values = [&](const TensorView& t) {
    return !SparseTensorView::Coo(indices, t, {2}) &&
           !SparseTensorView::Csr(crow, col, t, size);
  };
  test->Expect(
      bad_values({data, {1, 2}, kFloat, kCpu}) &&
          bad_values({data, {1}, kFloat, kCpu}) &&
          bad_values({data, {2}, kInt, kCpu}) &&
          bad_values({nullptr, {2}, kFloat, kCpu}) &&
          bad_values({data, {2}, kFloat, kCpu, {2}}) &&
          bad_values({data, {2}, kFloat, kCpu, {1, 1}}),
      "Both layouts require a contiguous FP32 vector of length `nnz`.");
  const Device gpu{Device::Type::kMetax};
  const Device other{Device::Type::kCpu, 1};
  for (const Device& device : {gpu, other}) {
    test->Expect(bad_values({data, {2}, kFloat, device}) &&
                     bad_csr({rows, {3}, kInt, device}, col) &&
                     bad_csr(crow, {cols, {2}, kInt, device}),
                 "All components must share a device type and index.");
  }
  for (const Device& device :
       {Device{Device::Type::kCount}, Device{Device::Type::kCpu, -1}}) {
    const TensorView invalid{data, {2}, kFloat, device};
    test->Expect(
        !SparseTensorView::Coo({cols, {1, 2}, kInt, device}, invalid, {2}) &&
            !SparseTensorView::Csr({rows, {3}, kInt, device},
                                   {cols, {2}, kInt, device}, invalid, size),
        "Matching invalid devices should be rejected.");
  }
}

void TestLimits(TestContext* test) {
  constexpr Size kMax = std::numeric_limits<Size>::max();
  constexpr Size kIndexCount =
      Size{std::numeric_limits<std::int32_t>::max()} + 1;
  std::int32_t rows[]{0, 1}, col[]{0};
  float data[]{1};
  const TensorView values{data, {1}, kFloat, kCpu};
  const TensorView cols{col, {1}, kInt, kCpu};

  test->Expect(SparseTensorView::Coo({col, {1, 1}, kInt, kCpu}, values,
                                     {kIndexCount + 1}) &&
                   SparseTensorView::Csr({rows, {2}, kInt, kCpu}, cols, values,
                                         {1, kIndexCount + 1}),
               "Logical dimensions may exceed the signed index range.");
  test->Expect(!SparseTensorView::Csr({rows, {0}, kInt, kCpu}, cols, values,
                                      {kMax, 1}) &&
                   !SparseTensorView::Csr({rows, {kMax}, kInt, kCpu}, cols,
                                          values, {kMax - 1, 1}),
               "CSR should reject overflowing row counts and byte sizes.");

  // Only the metadata is exercised. No large buffers are allocated or read.
  if constexpr (sizeof(Size) > sizeof(std::int32_t)) {
    test->Expect(SparseTensorView::Coo({col, {1, kIndexCount}, kInt, kCpu},
                                       {data, {kIndexCount}, kFloat, kCpu},
                                       {kIndexCount})
                     .has_value(),
                 "COO can store every nonnegative int32 coordinate once.");
    test->Expect(SparseTensorView::Csr({rows, {2}, kInt, kCpu},
                                       {col, {kIndexCount - 1}, kInt, kCpu},
                                       {data, {kIndexCount - 1}, kFloat, kCpu},
                                       {1, kIndexCount - 1})
                     .has_value(),
                 "The largest int32 row offset should be accepted.");
  }
  test->Expect(!SparseTensorView::Csr(
                   {rows, {2}, kInt, kCpu}, {col, {kIndexCount}, kInt, kCpu},
                   {data, {kIndexCount}, kFloat, kCpu}, {1, kIndexCount}),
               "The final CSR row pointer must fit in int32.");
  test->Expect(!SparseTensorView::Coo({col, {1, kIndexCount + 1}, kInt, kCpu},
                                      {data, {kIndexCount + 1}, kFloat, kCpu},
                                      {kIndexCount + 1}),
               "Distinct COO coordinates must fit in nonnegative int32.");
}

}  // namespace

int main() {
  TestContext test;
  TestCoo(&test);
  TestCsr(&test);
  TestEmpty(&test);
  TestInvalidMetadata(&test);
  TestLimits(&test);
  return test.ExitCode();
}
