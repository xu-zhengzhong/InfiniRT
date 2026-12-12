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

## SparseTensorView

`infini::rt::SparseTensorView` describes a two-dimensional COO or CSR matrix
with one scalar per stored entry. It owns the logical shape and component
descriptors. The caller keeps all buffers alive until the last operation on
them completes.

```cpp
using namespace infini::rt;
Device cpu{Device::Type::kCpu};
std::int64_t coordinates[]{0, 1, 1, 2};
float data[]{4, 5};
TensorView indices{coordinates, {2, 2}, DataType::kInt64, cpu};
TensorView values{data, {2}, DataType::kFloat32, cpu};
auto matrix = SparseTensorView::Coo(indices, values, {2, 3}, true);
```

Both factories return an empty `std::optional` for invalid metadata. Specify
the logical shape `{rows, columns}` even for an empty matrix. The components
must share a device and index, have nonnegative strides and have aligned,
addressable storage for nonempty buffers. Creating a view only checks
metadata. The caller guarantees the following index contents.

- `Coo(indices, values, shape, is_coalesced = false)` uses INT64 coordinates
  of shape `[2, nnz]`. Coordinates must be in bounds. Duplicate coordinates
  contribute additively. Setting `is_coalesced` asserts lexicographically
  sorted, unique coordinates.
- `Csr(crow_indices, col_indices, values, shape)` uses matching INT32 or INT64
  index vectors of lengths `rows + 1` and `nnz`. Row offsets start at zero,
  never decrease and end at `nnz`. Column indices must be in bounds and
  strictly increasing within each row.

`values()` has shape `[nnz]`. The stored entry count includes explicit zeros
and repeated coordinates. Use `layout()`, `shape()`, `ndim()`, `nnz()`, `dtype()`
and `device()` for metadata. The borrowed `coo()` and `csr()` pointers are null
for a different layout. Component references and pointers must not outlive
the view.
