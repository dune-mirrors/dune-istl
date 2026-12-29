// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

#ifndef DUNE_ISTL_EXPERIMENTAL_TEST_SIZECHECKINGALLOCATOR_HH
#define DUNE_ISTL_EXPERIMENTAL_TEST_SIZECHECKINGALLOCATOR_HH

#include <dune/common/test/testsuite.hh>

#include <cstddef>
#include <map>
#include <memory>
#include <string>

namespace Dune::Experimental::Test {

//! Live allocations and wrong releases, shared by SizeCheckingAllocator of all types. Not thread-safe.
struct AllocationRecord
{
  static inline std::map<void*, std::size_t> sizes; // in bytes
  static inline int errors = 0;
};

/**
 * \brief Allocator that checks that storage is released with the size it was allocated with
 *
 * Wrong releases are only counted, use checkAllReleased() to report them:
 * \code
 * {
 *   BCRSMatrix<double, unsigned, SizeCheckingAllocator<double>> matrix;
 *   // ... use the matrix
 * }
 * checkAllReleased(test, "my test case");
 * \endcode
 */
template<class T>
struct SizeCheckingAllocator
{
  using value_type = T;

  SizeCheckingAllocator() = default;
  template<class U>
  SizeCheckingAllocator(const SizeCheckingAllocator<U>&) {}

  T* allocate(std::size_t n)
  {
    T* ptr = std::allocator<T>{}.allocate(n);
    AllocationRecord::sizes[ptr] = n * sizeof(T);
    return ptr;
  }

  void deallocate(T* ptr, std::size_t n)
  {
    auto it = AllocationRecord::sizes.find(ptr);
    // release with the recorded size, so that a wrong size is only reported
    if (it == AllocationRecord::sizes.end() || it->second != n * sizeof(T))
      ++AllocationRecord::errors;
    if (it != AllocationRecord::sizes.end()) {
      n = it->second / sizeof(T);
      AllocationRecord::sizes.erase(it);
    }
    std::allocator<T>{}.deallocate(ptr, n);
  }

  template<class U>
  friend bool operator==(const SizeCheckingAllocator&, const SizeCheckingAllocator<U>&) { return true; }
};

//! Check that all storage was released with its own size, and reset the record.
//! All objects that use a SizeCheckingAllocator must be destroyed before.
inline void checkAllReleased(Dune::TestSuite& test, const std::string& name)
{
  test.check(AllocationRecord::errors == 0, name + ": storage is released with its allocated size");
  test.check(AllocationRecord::sizes.empty(), name + ": all storage is released");
  AllocationRecord::errors = 0;
  AllocationRecord::sizes.clear();
}

} // namespace Dune::Experimental::Test

#endif // DUNE_ISTL_EXPERIMENTAL_TEST_SIZECHECKINGALLOCATOR_HH
