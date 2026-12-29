// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

#include "../matrix.hh"
#include "checkingallocator.hh"
#include "../../bvector.hh"
#include "../../test/matrixtest.hh"

#include <dune/common/exceptions.hh>
#include <dune/common/test/testsuite.hh>
#include <dune/common/ftraits.hh>

#include <memory>
#include <scoped_allocator>
#include <string>
#include <utility>
#include <vector>

namespace {

using Dune::Experimental::Test::CheckingAllocator;

struct AllocAwareBlock {
  using allocator_type = CheckingAllocator<AllocAwareBlock>;

  AllocAwareBlock() = default;

  explicit AllocAwareBlock(int value_) : value(value_) {}

  AllocAwareBlock(std::allocator_arg_t, const allocator_type& alloc)
    : allocatorId(alloc.id)
  {}

  AllocAwareBlock(std::allocator_arg_t, const allocator_type& alloc, const AllocAwareBlock& other)
    : allocatorId(alloc.id)
    , value(other.value)
  {}

  AllocAwareBlock(std::allocator_arg_t, const allocator_type& alloc, AllocAwareBlock&& other)
    : allocatorId(alloc.id)
    , value(other.value)
  {}

  int allocatorId = -1;
  int value = 0;
};

//! Block that owns storage, which is only released if the matrix destroys its blocks
struct OwningBlock {
  OwningBlock() : values(2, 0) {}
  OwningBlock& operator=(int value) { values.assign(2, value); return *this; }
  bool operator==(int value) const { return values == decltype(values)(2, value); }

  std::vector<int, CheckingAllocator<int>> values;
};

} // namespace

namespace Dune {

template<>
struct FieldTraits<AllocAwareBlock>
{
  using field_type = int;
  using real_type = int;
};

template<>
struct FieldTraits<OwningBlock>
{
  using field_type = int;
  using real_type = int;
};

} // namespace Dune

namespace {

template<class Alloc = std::allocator<uint_least32_t>>
Dune::Experimental::SparseIndexRanges<uint_least32_t, Alloc> makeDiagonalPattern(std::size_t n, const Alloc& alloc = Alloc())
{
  Dune::Experimental::UnsequencedSparseIndexRangeBuilder<Alloc> builder(n, n, 1, alloc);
  for (std::size_t i = 0; i < n; ++i)
    builder.setSize(i, 1);
  for (std::size_t i = 0; i < n; ++i)
    builder.addIndex(i, i);
  return Dune::Experimental::SparseIndexRanges<uint_least32_t, Alloc>(std::move(builder));
}

void testMoveConstructors(Dune::TestSuite& test)
{
  using Pattern = Dune::Experimental::SparseIndexRanges<uint_least32_t>;
  using Matrix = Dune::Experimental::Matrix<double, Pattern, CheckingAllocator<double>>;

  Matrix matrix(makeDiagonalPattern(2), CheckingAllocator<double>(1));
  matrix[0][0] = 1.5;
  matrix[1][1] = 2.5;

  Matrix moved(std::move(matrix));
  test.check(moved.N() == 2 && moved.M() == 2, "move constructor preserves matrix dimensions");
  test.check(moved[0][0] == 1.5 && moved[1][1] == 2.5,
             "move constructor preserves matrix entries");

  Matrix movedWithAllocator(std::move(moved), CheckingAllocator<double>(2));
  test.check(movedWithAllocator.N() == 2 && movedWithAllocator.M() == 2,
             "move constructor with allocator preserves matrix dimensions");
  test.check(movedWithAllocator[0][0] == 1.5 && movedWithAllocator[1][1] == 2.5,
             "move constructor with allocator preserves matrix entries");
  test.check(movedWithAllocator.get_allocator() == CheckingAllocator<double>(2),
             "move constructor with allocator uses target allocator");
}

void testSwapRejectsUnequalAllocators(Dune::TestSuite& test)
{
  using Pattern = Dune::Experimental::SparseIndexRanges<uint_least32_t>;
  using Matrix = Dune::Experimental::Matrix<double, Pattern, CheckingAllocator<double>>;

  Matrix lhs(makeDiagonalPattern(1), CheckingAllocator<double>(1));
  Matrix rhs(makeDiagonalPattern(1), CheckingAllocator<double>(2));
  lhs[0][0] = 3.0;
  rhs[0][0] = 4.0;

  bool thrown = false;
  try {
    lhs.swap(rhs);
  } catch (const Dune::Exception&) {
    thrown = true;
  }

  test.check(thrown, "swap throws for unequal allocators when propagate_on_container_swap is false");
  test.check(lhs[0][0] == 3.0 && rhs[0][0] == 4.0,
             "failed swap leaves both matrices unchanged");
}

//! As in the standard containers, it is up to the allocator whether the blocks receive one
void testAllocatorAwareBlocks(Dune::TestSuite& test)
{
  using Pattern = Dune::Experimental::SparseIndexRanges<>;
  using Alloc = CheckingAllocator<AllocAwareBlock>;
  {
    Dune::Experimental::Matrix<AllocAwareBlock, Pattern, Alloc> matrix(makeDiagonalPattern(2), Alloc(7));
    test.check(matrix[0][0].allocatorId == -1 && matrix[1][1].allocatorId == -1,
               "blocks do not receive the allocator of the matrix by default");
  }
  {
    using ScopedAlloc = std::scoped_allocator_adaptor<Alloc, Alloc>; // for the matrix, for the blocks
    using Matrix = Dune::Experimental::Matrix<AllocAwareBlock, Pattern, ScopedAlloc>;
    Matrix matrix(makeDiagonalPattern(2), ScopedAlloc(Alloc(7), Alloc(8)));
    test.check(matrix[0][0].allocatorId == 8 && matrix[1][1].allocatorId == 8,
               "blocks receive the inner allocator of std::scoped_allocator_adaptor");
    Matrix moved(std::move(matrix), ScopedAlloc(Alloc(5), Alloc(6)));
    test.check(moved[0][0].allocatorId == 6 && moved[1][1].allocatorId == 6,
               "blocks moved to another allocator receive its inner allocator");
  }
}

//! Assignment and swap must destroy or transfer the replaced blocks, which own storage here
void testReplaceBlocks(Dune::TestSuite& test)
{
  using Pattern = Dune::Experimental::SparseIndexRanges<>;
  using Alloc = CheckingAllocator<OwningBlock>;
  using Matrix = Dune::Experimental::Matrix<OwningBlock, Pattern, Alloc>;

  // the matrices have different sizes, so that mixed up sizes are detected
  const auto make = [](std::size_t n, int value, int allocatorId) {
    Matrix matrix(makeDiagonalPattern(n), Alloc(allocatorId));
    for (std::size_t i = 0; i < n; ++i)
      matrix[i][i] = value;
    return matrix;
  };
  const auto isDiagonal = [](const Matrix& matrix, std::size_t n, int value) {
    bool equal = matrix.N() == n && matrix.nonzeroes() == n;
    for (std::size_t i = 0; equal && i < n; ++i)
      equal = matrix[i][i] == value;
    return equal;
  };

  // With equal allocators (1) move assignment takes the storage, otherwise (2) it moves each block
  for (int sourceId : {1, 2}) {
    const std::string name = sourceId == 1 ? "equal allocators" : "unequal allocators";

    Matrix source = make(3, 1, sourceId);
    Matrix target = make(5, 2, 1);
    target = source;
    test.check(isDiagonal(target, 3, 1) && isDiagonal(source, 3, 1), name + ": copy assignment");

    target = make(5, 2, 1);
    target = std::move(source);
    test.check(isDiagonal(target, 3, 1), name + ": move assignment");
    test.check(target.get_allocator() == Alloc(1), name + ": move assignment keeps the allocator");

    source = make(2, 3, 1);
    test.check(isDiagonal(source, 2, 3), name + ": a moved-from matrix can be assigned");

    const Matrix empty{Alloc(sourceId)};
    target = empty;
    test.check(target.nonzeroes() == 0, name + ": assignment of an empty matrix");
    target = source;
    test.check(isDiagonal(target, 2, 3), name + ": assignment to an empty matrix");
  }

  {
    Matrix lhs = make(3, 1, 1);
    Matrix rhs = make(5, 2, 1);
    lhs.swap(rhs);
    test.check(isDiagonal(lhs, 5, 2) && isDiagonal(rhs, 3, 1), "swap exchanges the matrices");
  }
  Dune::Experimental::Test::checkAllReleased(test, "replaced blocks");

  // The blocks allocate too, so this also fails while only some of them are constructed
  for (int sourceId : {1, 2})
    Dune::Experimental::Test::checkFailedAllocations(test, "replace blocks, allocator " + std::to_string(sourceId), [&]{
      Matrix source = make(3, 1, sourceId);
      Matrix target = make(5, 2, 1);
      const Matrix copy(source);
      target = copy;
      target = std::move(source);
    });
}

void testMatrixInterface(Dune::TestSuite&)
{
  using Pattern = Dune::Experimental::SparseIndexRanges<uint_least32_t>;
  using Matrix = Dune::Experimental::Matrix<double, Pattern, CheckingAllocator<double>>;

  Matrix matrix(makeDiagonalPattern(3), CheckingAllocator<double>(3));
  matrix[0][0] = 1.0;
  matrix[1][1] = 2.0;
  matrix[2][2] = 3.0;

  Dune::BlockVector<double> x(3);
  Dune::BlockVector<double> y(3);
  x = 0.0;
  y = 0.0;

  Dune::testMatrix(matrix, x, y);
}

} // namespace

int main()
{
  Dune::TestSuite test("matrix base");

  using Dune::Experimental::Test::checkAllReleased;
  testMatrixInterface(test);
  checkAllReleased(test, "matrix interface");
  testMoveConstructors(test);
  checkAllReleased(test, "move constructors");
  testSwapRejectsUnequalAllocators(test);
  checkAllReleased(test, "rejected swap");
  testAllocatorAwareBlocks(test);
  checkAllReleased(test, "allocator-aware blocks");
  testReplaceBlocks(test);

  return test.exit();
}
