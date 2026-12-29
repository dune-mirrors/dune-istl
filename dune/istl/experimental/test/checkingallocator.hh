// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

#ifndef DUNE_ISTL_EXPERIMENTAL_TEST_CHECKINGALLOCATOR_HH
#define DUNE_ISTL_EXPERIMENTAL_TEST_CHECKINGALLOCATOR_HH

#include <dune/common/test/testsuite.hh>

#include <cstddef>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <type_traits>

namespace Dune::Experimental::Test {

/**
 * \brief Live allocations and wrong releases, shared by CheckingAllocator of all types. Not thread-safe.
 *
 * A release is wrong if its size or allocator id differs from the one of the allocation.
 */
struct AllocationRecord
{
  struct Allocation
  {
    std::size_t bytes;
    int id;
  };

  static inline std::map<void*, Allocation> allocations; // not yet released
  static inline std::set<int> ids; // of all allocators that allocated, also if already released
  static inline int errors = 0;
  static inline std::optional<int> budget; // if set, number of allocations until they fail

  template<class T>
  static T* allocate(std::size_t n, int id)
  {
    if (budget && (*budget)-- <= 0)
      throw std::bad_alloc();
    T* ptr = std::allocator<T>{}.allocate(n);
    allocations[ptr] = {n * sizeof(T), id};
    ids.insert(id);
    return ptr;
  }

  template<class T>
  static void deallocate(T* ptr, std::size_t n, int id)
  {
    auto it = allocations.find(ptr);
    if (it == allocations.end() || it->second.bytes != n * sizeof(T) || it->second.id != id)
      ++errors;
    // release with the recorded size, so that a wrong size is only reported
    if (it != allocations.end()) {
      n = it->second.bytes / sizeof(T);
      allocations.erase(it);
    }
    std::allocator<T>{}.deallocate(ptr, n);
  }
};

/**
 * \brief Allocator with state that checks that storage is released correctly
 *
 * Storage must be released with the size it was allocated with, and by an equal allocator. Two allocators are
 * equal if they have the same id. The id never propagates on assignment or swap.
 *
 * Wrong releases are only counted, use checkAllReleased() to report them:
 * \code
 * {
 *   using Alloc = CheckingAllocator<double>;
 *   BCRSMatrix<double, unsigned, Alloc> matrix(Alloc(1));
 *   // ... use the matrix
 * }
 * checkAllReleased(test, "my test case", 1);
 * \endcode
 *
 * \note Default constructed allocators have id 0. Use another id, and pass it to checkAllReleased(), to notice
 * when a container falls back to them.
 */
template<class T>
struct CheckingAllocator
{
  using value_type = T;
  using propagate_on_container_copy_assignment = std::false_type;
  using propagate_on_container_move_assignment = std::false_type;
  using propagate_on_container_swap = std::false_type;
  using is_always_equal = std::false_type;

  CheckingAllocator() = default;
  explicit CheckingAllocator(int id_) : id(id_) {}
  CheckingAllocator(const CheckingAllocator&) = default;
  // Allocators that do not propagate need not be assignable, e.g., std::pmr::polymorphic_allocator
  CheckingAllocator& operator=(const CheckingAllocator&) = delete;
  template<class U>
  CheckingAllocator(const CheckingAllocator<U>& other) noexcept : id(other.id) {}

  T* allocate(std::size_t n)
  {
    return AllocationRecord::allocate<T>(n, id);
  }

  void deallocate(T* ptr, std::size_t n)
  {
    AllocationRecord::deallocate(ptr, n, id);
  }

  template<class U>
  bool operator==(const CheckingAllocator<U>& other) const { return id == other.id; }

  int id = 0;
};

/**
 * \brief Check that all storage was released with its own size and allocator, and reset the record
 *
 * All objects that use a CheckingAllocator must be destroyed before.
 *
 * \param id If given, also check that storage was allocated, and only by allocators with this id.
 */
inline void checkAllReleased(Dune::TestSuite& test, const std::string& name, std::optional<int> id = std::nullopt)
{
  if (id)
    test.check(AllocationRecord::ids == std::set<int>{*id}, name + ": all storage is allocated with the given allocator");
  test.check(AllocationRecord::errors == 0, name + ": storage is released with the size and allocator it was allocated with");
  test.check(AllocationRecord::allocations.empty(), name + ": all storage is released");
  AllocationRecord::errors = 0;
  AllocationRecord::allocations.clear();
  AllocationRecord::ids.clear();
}

/**
 * \brief Check that nothing is leaked or wrongly released when an allocation fails
 *
 * Runs the scenario repeatedly. In the n-th run, the n-th allocation and all later ones throw std::bad_alloc,
 * until a run needs fewer allocations.
 *
 * \param scenario Nullary functor that creates, uses and destroys objects with a CheckingAllocator.
 */
template<class Scenario>
void checkFailedAllocations(Dune::TestSuite& test, const std::string& name, Scenario&& scenario)
{
  bool failed = true;
  for (int n = 0; failed; ++n) {
    AllocationRecord::budget = n;
    try {
      scenario();
      failed = false;
    } catch (const std::bad_alloc&) {}
    AllocationRecord::budget.reset();
    checkAllReleased(test, name + ", " + std::to_string(n) + " successful allocations");
    test.check(failed || n > 0, name + ": the scenario allocates");
  }
}

} // namespace Dune::Experimental::Test

#endif // DUNE_ISTL_EXPERIMENTAL_TEST_CHECKINGALLOCATOR_HH
