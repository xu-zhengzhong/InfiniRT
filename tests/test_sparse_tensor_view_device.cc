#include <infini/rt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>

#include "test_helper.h"

namespace {

namespace runtime = infini::rt::runtime;

using infini::rt::DataType;
using infini::rt::Device;
using infini::rt::SparseTensorView;
using infini::rt::TensorView;
using infini::rt::test::TestContext;

struct Components {
  std::array<std::int32_t, 4> rows;

  std::array<std::int32_t, 3> indices;

  std::array<float, 3> values;
};

void CheckViews(TestContext* context, Device device, void* allocation) {
  auto* base = static_cast<unsigned char*>(allocation);
  auto* rows = base + offsetof(Components, rows);
  auto* indices = base + offsetof(Components, indices);
  auto* data = base + offsetof(Components, values);
  const TensorView values{data, {3}, DataType::kFloat32, device};
  const auto coo = SparseTensorView::Coo(
      {indices, {1, 3}, DataType::kInt32, device}, values, {6});
  const auto csr = SparseTensorView::Csr(
      {rows, {4}, DataType::kInt32, device},
      {indices, {3}, DataType::kInt32, device}, values, {3, 6});
  context->Expect(coo && coo->device() == device && coo->indices() &&
                      coo->indices()->data() == indices &&
                      coo->values().data() == data,
                  "COO should borrow the device buffers.");
  context->Expect(
      csr && csr->device() == device && csr->crow_indices() &&
          csr->crow_indices()->data() == rows && csr->col_indices() &&
          csr->col_indices()->data() == indices && csr->values().data() == data,
      "CSR should borrow the device buffers.");
}

}  // namespace

int main() {
  TestContext context;
  const Device device{INFINI_RT_TEST_DEVICE_TYPE, 0};
  infini::rt::set_runtime_device_type(device.type());
  int count = 0;
  if (!context.Expect(infini::rt::runtime_device_type() == device.type() &&
                          runtime::GetDeviceCount(&count) == runtime::kSuccess,
                      "Failed to query the requested backend.")) {
    return 1;
  }
  if (count == 0) {
    std::cout << "Skipping sparse views on " << device.ToString()
              << " because no device is available.\n";
    return 77;
  }
  if (!context.Expect(runtime::SetDevice(device.index()) == runtime::kSuccess,
                      "Failed to select the test device.")) {
    return 1;
  }

  const Components input{{0, 2, 2, 3}, {0, 2, 5}, {3.0f, 0.0f, -2.0f}};
  void* allocation = nullptr;
  if (!context.Expect(
          runtime::Malloc(&allocation, sizeof(input)) == runtime::kSuccess &&
              allocation,
          "Failed to allocate sparse components.")) {
    return 1;
  }
  if (context.Expect(
          runtime::Memcpy(allocation, &input, sizeof(input),
                          runtime::kMemcpyHostToDevice) == runtime::kSuccess,
          "Failed to upload sparse components.")) {
    CheckViews(&context, device, allocation);

    Components output{};
    context.Expect(
        runtime::Memcpy(&output, allocation, sizeof(output),
                        runtime::kMemcpyDeviceToHost) == runtime::kSuccess,
        "Failed to read back the caller's allocation.");
    context.Expect(output.rows == input.rows &&
                       output.indices == input.indices &&
                       output.values == input.values,
                   "All components should survive view destruction unchanged.");
  }
  context.Expect(runtime::Free(allocation) == runtime::kSuccess,
                 "The caller should be able to free the buffers.");
  if (context.ExitCode() == 0) {
    std::cout << "COO and CSR buffer checks passed on " << device.ToString()
              << ".\n";
  }
  return context.ExitCode();
}
