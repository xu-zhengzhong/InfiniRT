# Core Types

Core types are available through:

```cpp
#include <infini/rt.h>
```

## Device

`infini::rt::Device` identifies a backend type and an index.

```cpp
infini::rt::Device device{infini::rt::Device::Type::kCpu, 0};
auto type = device.type();
auto index = device.index();
```

Known device types include:

- `Device::Type::kCpu`
- `Device::Type::kNvidia`
- `Device::Type::kIluvatar`
- `Device::Type::kMetax`
- `Device::Type::kMars`
- `Device::Type::kMoore`
- `Device::Type::kHygon`
- `Device::Type::kCambricon`
- `Device::Type::kAscend`

## DataType

`infini::rt::DataType` describes tensor element types.

Supported values include signed integers, unsigned integers, reduced precision
floating point, and standard floating point types:

- `kInt8`, `kInt16`, `kInt32`, `kInt64`
- `kUInt8`, `kUInt16`, `kUInt32`, `kUInt64`
- `kFloat16`, `kBFloat16`, `kFloat32`, `kFloat64`

## TensorView

`infini::rt::TensorView` is a non-owning description of tensor memory that owns
its shape and stride metadata.

```cpp
std::vector<float> data(16);

infini::rt::TensorView tensor{
    data.data(),
    std::vector<std::size_t>{4, 4},
    infini::rt::DataType::kFloat32,
    infini::rt::Device{infini::rt::Device::Type::kCpu, 0},
    std::vector<std::ptrdiff_t>{4, 1}};

auto elements = tensor.numel();
auto bytes_per_element = tensor.element_size();
auto contiguous = tensor.IsContiguous();
```

`TensorView` stores:

- data pointer
- shape
- data type
- device
- strides

It does not own the tensor data it references. Shape and strides are stored
inline for ranks 0 through 8; rank 9 and above use owned heap fallback storage.
Construction from `std::vector` and other compatible contiguous ranges remains
supported.

On an lvalue `TensorView`, `shape()` and `strides()` return lightweight
contiguous views by value. Those views borrow metadata from the `TensorView` and
must not outlive it. Calling the accessors on an rvalue returns owning metadata
so a view cannot dangle from a temporary.

## SparseLayout and SparseTensorView

`infini::rt::SparseTensorView` describes a sparse vector or matrix with one
FP32 scalar per stored position. Both factories return
`std::optional<SparseTensorView>`. Check the result before accessing the view.
Invalid metadata returns `std::nullopt` in both Debug and Release builds.

| Layout | Factory | Logical size | int32 components | FP32 component |
| --- | --- | --- | --- | --- |
| `SparseLayout::kCoo` | `Coo(indices, values, size)` | `[N]` | `indices [1, nnz]` | `values [nnz]` |
| `SparseLayout::kCsr` | `Csr(crow_indices, col_indices, values, size)` | `[M, N]` | `crow_indices [M+1]`, `col_indices [nnz]` | `values [nnz]` |

The vector below stores an explicit zero at position 2. The matrix has an
empty second row.

```cpp
#include <infini/rt.h>

#include <cstdint>

int main() {
  using namespace infini::rt;
  const Device cpu{Device::Type::kCpu};
  std::int32_t indices[]{0, 2, 5};
  float x[]{3, 0, -2};
  const auto vector =
      SparseTensorView::Coo({indices, {1, 3}, DataType::kInt32, cpu},
                            {x, {3}, DataType::kFloat32, cpu}, {6});

  std::int32_t rows[]{0, 2, 2, 4};
  std::int32_t cols[]{0, 1, 1, 3};
  float a[]{1, 2, -1, 3};
  const auto matrix = SparseTensorView::Csr(
      {rows, {4}, DataType::kInt32, cpu}, {cols, {4}, DataType::kInt32, cpu},
      {a, {4}, DataType::kFloat32, cpu}, {3, 4});

  if (!vector || !matrix) return 1;
  if (vector->nnz() != 3 || vector->indices()->data() != indices) return 1;
  if (matrix->shape()[0] != 3 || matrix->values().data() != a) return 1;
  return 0;
}
```

### Construction and index contents

Pass the logical size as a `TensorView::Shape`. All components must be
contiguous and share a device type and nonnegative device index. Only
zero-length components may have null data pointers. An empty COO index tensor
of shape `[1, 0]` accepts strides `[0, 1]` or `[1, 1]`. A zero-row CSR matrix
still needs one row offset.

Logical dimensions use `TensorView::Size`. The stored count must fit the
logical shape and the index representation. COO can use all `INT32_MAX + 1`
nonnegative coordinates. CSR can store at most `INT32_MAX` entries because
the last row offset holds the count. The factories reject overflow in row
pointer length and component byte ranges.

Construction checks metadata without reading buffers, querying devices or
synchronizing streams. Allocated output buffers may be uninitialized. Before
using a view as input, the caller must ensure that all indices are zero-based
and in bounds. COO coordinates must increase strictly. CSR row offsets must
start at zero, never decrease and end at `nnz`. Column indices must increase
strictly within each row.

### Access and lifetime

`layout()`, `shape()`, `ndim()`, `nnz()`, `dtype()` and `device()` describe the
logical view. Explicit zeros count toward `nnz()`. On an lvalue, `shape()`
borrows the view's metadata. On an rvalue it returns an owning shape.

`values()` returns a `const TensorView&`. The layout-specific accessors
`indices()`, `crow_indices()` and `col_indices()` return a `const TensorView*`
or `nullptr` for the other layout. Component access requires an lvalue.
Keep the factory result or its contained view alive while borrowing metadata.
In particular, a pointer obtained through a temporary optional's `operator->`
can dangle at the end of the expression.

The view owns its shape and component descriptors. Copies and moves preserve
the original buffer addresses. The caller owns all data and must keep it
alive until every stream using it finishes. The sparse view has no shared
`data()` or `strides()` and does not implicitly convert to `TensorView`.
