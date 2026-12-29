// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception
// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:

#include "../bcrsmatrix.hh"
#include "checkingallocator.hh"
#include "../../bvector.hh"
#include "../../test/laplacian.hh"
#include "../../test/matrixtest.hh"

#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>
#include <dune/common/float_cmp.hh>
#include <dune/common/timer.hh>
#include <dune/common/classname.hh>
#include <dune/common/exceptions.hh>
#include <dune/common/mallocallocator.hh>
#include <dune/common/test/testsuite.hh>

#include <array>
#include <memory>
#include <scoped_allocator>
#include <string>
#include <type_traits>
#include <utility>
#include <version>

// not available in older versions of libc++
#if __cpp_lib_memory_resource
#include <memory_resource>
#endif


using namespace Dune;

template<class T>
struct CustomAllocator : std::allocator<T>
{
  using Base = std::allocator<T>;
  using Base::Base;
};

template<class T, class U>
bool operator==(const CustomAllocator<T>&, const CustomAllocator<U>&)
{
  return true;
}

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

int testInheritedBaseConstructors()
{
  Dune::TestSuite test("IBCRS inherited/base constructors");

  using Index = uint_least32_t;
  using Pattern = Dune::Experimental::SparseIndexRanges<Index>;
  using BaseMatrix = Dune::Experimental::Matrix<double, Pattern>;
  using Matrix = Dune::Experimental::BCRSMatrix<double, Index>;

  // Inherited allocator constructor from Matrix.
  Matrix allocatorConstructed(std::allocator<double>{});
  test.check(allocatorConstructed.N() == 0 && allocatorConstructed.M() == 0,
             "allocator constructor creates an empty matrix");
  test.check(allocatorConstructed.nonzeroes() == 0,
             "allocator constructor leaves matrix with zero entries");

  // Inherited constructor from shared pattern.
  auto sharedPattern = std::make_shared<Pattern>(makeDiagonalPattern(3));
  Matrix sharedPatternConstructed(sharedPattern);
  test.check(sharedPatternConstructed.N() == 3 && sharedPatternConstructed.M() == 3,
             "shared-pattern constructor preserves matrix dimensions");
  test.check(sharedPatternConstructed.nonzeroes() == 3,
             "shared-pattern constructor allocates matrix entries");

  // Inherited constructor from rvalue pattern.
  Matrix movedPatternConstructed(makeDiagonalPattern(2));
  test.check(movedPatternConstructed.N() == 2 && movedPatternConstructed.M() == 2,
             "rvalue-pattern constructor preserves matrix dimensions");
  test.check(movedPatternConstructed.nonzeroes() == 2,
             "rvalue-pattern constructor allocates matrix entries");

  // Constructors from Matrix base class instances.
  BaseMatrix baseCopySource(makeDiagonalPattern(2));
  baseCopySource[0][0] = 1.5;
  baseCopySource[1][1] = 2.5;
  Matrix fromBaseCopy(baseCopySource);
  test.check(fromBaseCopy.N() == 2 && fromBaseCopy.M() == 2,
             "constructor from base copy preserves dimensions");
  test.check(fromBaseCopy[0][0] == 1.5 && fromBaseCopy[1][1] == 2.5,
             "constructor from base copy preserves entries");

  BaseMatrix baseMoveSource(makeDiagonalPattern(2));
  baseMoveSource[0][0] = 3.5;
  baseMoveSource[1][1] = 4.5;
  Matrix fromBaseMove(std::move(baseMoveSource));
  test.check(fromBaseMove.N() == 2 && fromBaseMove.M() == 2,
             "constructor from base move preserves dimensions");
  test.check(fromBaseMove[0][0] == 3.5 && fromBaseMove[1][1] == 4.5,
             "constructor from base move preserves entries");

  return test.exit();
}

//! BCRSMatrix allocates its pattern builders, and must release them however a build ends.
//! The storage of finished matrices and of the index ranges is covered by their own tests.
int testBuilderStorage()
{
  using namespace Dune::Experimental;
  using Matrix = Dune::Experimental::BCRSMatrix<double, uint_least32_t, Test::CheckingAllocator<double>>;
  Dune::TestSuite test("BCRSMatrix builder storage");
  const Test::CheckingAllocator<double> alloc(1);

  const auto buildDiagonal = [](Matrix& matrix, typename Matrix::BuildMode mode, std::size_t n) {
    matrix.setBuildMode(mode);
    matrix.setSize(n, n, n);
    if (mode == Matrix::row_wise) {
      for (auto row = matrix.createbegin(); row != matrix.createend(); ++row)
        row.insert(row.index());
    } else {
      for (std::size_t i = 0; i < n; ++i)
        matrix.entry(i, i);
      matrix.compress();
    }
  };

  for (auto mode : {Matrix::row_wise, Matrix::implicit}) {
    const std::string name = mode == Matrix::row_wise ? "row-wise" : "implicit";

    {
      Matrix matrix(alloc);
      buildDiagonal(matrix, mode, 2);
      buildDiagonal(matrix, mode, 5);
      test.check(matrix.N() == 5 && matrix.nonzeroes() == 5, name + ": rebuild replaces the matrix");
    }
    Test::checkAllReleased(test, name + ", rebuild", 1);

    {
      Matrix matrix(3, 3, 3, mode, alloc);
      matrix.setSize(5, 5, 5); // replaces the builder
      Matrix moved(std::move(matrix));
      test.check(moved.buildMode() == mode, name + ": moving preserves the build mode");
      Matrix other(2, 2, 2, mode, alloc);
      other.swap(moved);
      // start to insert indices, but never finish the build
      if (mode == Matrix::row_wise)
        other.createbegin().insert(4);
      else
        other.addindex(0, 4);
    }
    Test::checkAllReleased(test, name + ", unfinished build", 1);

    Test::checkFailedAllocations(test, name + ", failed allocations", [&]{
      Matrix matrix(2, 2, 2, mode, alloc);
      buildDiagonal(matrix, mode, 5);
      Matrix copy(matrix);
      buildDiagonal(copy, mode, 3);
    });
  }

  return test.exit();
}

//! Copies and moves get their allocator from the source, unless another one is given.
int testAllocatorPropagation()
{
  using namespace Dune::Experimental;
  using Alloc = Test::CheckingAllocator<double>;
  using Matrix = Dune::Experimental::BCRSMatrix<double, uint_least32_t, Alloc>;
  using Base = Dune::Experimental::Matrix<double, typename Matrix::pattern_type, Alloc>;
  Dune::TestSuite test("BCRSMatrix allocator propagation");

  const Alloc alloc(1), otherAlloc(2);

  // makeSource returns the matrix to construct from: a BCRSMatrix or its base class
  const auto checkConstructors = [&](const auto& makeSource, const std::string& name) {
    {
      auto source = makeSource();
      const double* block = &source[0][0];

      Matrix copy(std::as_const(source));
      test.check(copy.get_allocator() == alloc, name + ": copy gets the allocator of the source");
      test.check(&copy[0][0] != block && copy[2][2] == 3., name + ": copy has its own blocks");

      Matrix copyOther(std::as_const(source), otherAlloc);
      test.check(copyOther.get_allocator() == otherAlloc, name + ": copy uses the given allocator");

      Matrix moved(std::move(source));
      test.check(moved.get_allocator() == alloc, name + ": move takes over the allocator");
      test.check(&moved[0][0] == block, name + ": move takes over the blocks");
    }
    {
      auto source = makeSource();
      const double* block = &source[0][0];
      Matrix moved(std::move(source), otherAlloc);
      test.check(moved.get_allocator() == otherAlloc, name + ": move uses the given allocator");
      test.check(&moved[0][0] != block && moved[2][2] == 3., name + ": move to another allocator needs new blocks");
    }
    // CheckingAllocator records its allocations: whoever owns the storage after a move must release
    // it once, with its size and with an allocator equal to the one that allocated it.
    Test::checkAllReleased(test, name); // uses two allocators
  };

  const auto fill = [](auto matrix) {
    for (std::size_t i = 0; i < 3; ++i)
      matrix[i][i] = i + 1.;
    return matrix;
  };
  const auto pattern = [] { return makeDiagonalPattern(3, Test::CheckingAllocator<uint_least32_t>(1)); };
  checkConstructors([&] { return fill(Matrix(pattern(), alloc)); }, "BCRSMatrix");
  checkConstructors([&] { return fill(Base(pattern(), alloc)); }, "Matrix");

  {
    Matrix source(3, 3, 3, Matrix::implicit, alloc);
    source.entry(0, 1);
    Matrix moved(std::move(source));
    moved.entry(2, 0);
    moved.compress();
    test.check(moved.get_allocator() == alloc, "allocator is kept when moving during a build");
    test.check(moved.nonzeroes() == 2, "indices are kept when moving during a build");
  }
  Test::checkAllReleased(test, "move during a build", 1);

  return test.exit();
}

/**
 * \brief Matrices as blocks receive an allocator as in the standard containers
 *
 * \param alloc, otherAlloc Unequal allocators of the outer matrix
 * \param blockAlloc, otherBlockAlloc The allocators that they are expected to pass to the blocks
 */
template<class Alloc, class BlockAlloc>
void testNestedMatrix(Dune::TestSuite& test, const std::string& name,
                      const Alloc& alloc, const BlockAlloc& blockAlloc,
                      const Alloc& otherAlloc, const BlockAlloc& otherBlockAlloc)
{
  using Block = Dune::Experimental::BCRSMatrix<double, uint_least32_t, BlockAlloc>;
  using Matrix = Dune::Experimental::BCRSMatrix<Block, uint_least32_t, Alloc>;

  const auto makeDiagonal = []<class M>(std::type_identity<M>, const typename M::allocator_type& a, const auto& value) {
    M matrix(2, 2, 2, M::implicit, a);
    matrix.entry(0, 0);
    matrix.entry(1, 1);
    matrix.compress();
    matrix[0][0] = value;
    matrix[1][1] = value;
    return matrix;
  };
  const auto make = [&] {
    return makeDiagonal(std::type_identity<Matrix>{}, alloc, makeDiagonal(std::type_identity<Block>{}, blockAlloc, 3.));
  };
  const auto check = [&](const Matrix& matrix, const BlockAlloc& expected, const std::string& what) {
    for (std::size_t i = 0; i < 2; ++i) {
      test.check(matrix[i][i].get_allocator() == expected, name + ", " + what + ": allocator of the blocks");
      test.check(matrix[i][i][1][1] == 3., name + ", " + what + ": value of the blocks");
    }
  };

  Matrix matrix = make();
  check(matrix, blockAlloc, "build");
  check(Matrix(matrix, otherAlloc), otherBlockAlloc, "copy to another allocator");
  Matrix assigned(otherAlloc);
  assigned = matrix;
  check(assigned, otherBlockAlloc, "copy assignment");
  check(Matrix(std::move(matrix), otherAlloc), otherBlockAlloc, "move to another allocator");
  assigned = make();
  check(assigned, otherBlockAlloc, "move assignment");
}

int testNestedMatrices()
{
  namespace Test = Dune::Experimental::Test;
  using BlockAlloc = Test::CheckingAllocator<double>;
  using Alloc = Test::CheckingAllocator<Experimental::BCRSMatrix<double, uint_least32_t, BlockAlloc>>;
  using ScopedAlloc = std::scoped_allocator_adaptor<Alloc, BlockAlloc>; // for the matrix, for the blocks
  Dune::TestSuite test("nested BCRSMatrix");

  const auto testPlain = [&] {
    testNestedMatrix(test, "CheckingAllocator", Alloc(1), BlockAlloc(), Alloc(3), BlockAlloc());
  };
  const auto testScoped = [&] {
    testNestedMatrix(test, "scoped_allocator_adaptor", ScopedAlloc(Alloc(1), BlockAlloc(2)), BlockAlloc(2),
                     ScopedAlloc(Alloc(3), BlockAlloc(4)), BlockAlloc(4));
  };
  testPlain();
  Test::checkAllReleased(test, "nested, CheckingAllocator");
  testScoped();
  Test::checkAllReleased(test, "nested, scoped_allocator_adaptor");

  // Here, moving a block to another allocator allocates, so it can fail after some blocks were moved
  Test::checkFailedAllocations(test, "nested, CheckingAllocator", testPlain);
  Test::checkFailedAllocations(test, "nested, scoped_allocator_adaptor", testScoped);

#if __cpp_lib_memory_resource
  {
    using PmrBlockAlloc = std::pmr::polymorphic_allocator<double>;
    using PmrAlloc = std::pmr::polymorphic_allocator<Experimental::BCRSMatrix<double, uint_least32_t, PmrBlockAlloc>>;
    std::pmr::monotonic_buffer_resource resource, other;
    testNestedMatrix(test, "std::pmr", PmrAlloc(&resource), PmrBlockAlloc(&resource), PmrAlloc(&other), PmrBlockAlloc(&other));
  }
#endif

  return test.exit();
}

} // namespace

template <class Matrix, class Vector>
int testBCRSMatrix(int size, const typename Matrix::allocator_type& alloc = {})
{
  Matrix mat(alloc);
  setupLaplacian(mat, size);
  testVectorSpaceOperations(mat);
  testNorms(mat);
  testMatrixConstructibility<Matrix>();
  // Test the matrix vector products
  Vector domain(mat.M());
  domain = 0;
  Vector range(mat.N());

  testMatrixVectorProducts(mat,domain,range);

  return 0;
}

int main(int argc, char** argv)
{
  std::size_t size = 10;
  if (argc > 1)
    size = std::stoul(argv[1]);

  int ret = 0;
  ret += testInheritedBaseConstructors();
  int rep = 3;
  // Test scalar matrices and vectors
  for (int i = 0; i != rep; ++i)
    ret += testBCRSMatrix<Experimental::BCRSMatrix<double>, BlockVector<double> >(size);

  // Test block matrices and vectors with trivial blocks
  for (int i = 0; i != rep; ++i)
    ret += testBCRSMatrix<Experimental::BCRSMatrix<FieldMatrix<double,1,1> >, BlockVector<FieldVector<double,1> > >(size);

  for (int i = 0; i != rep; ++i)
    ret += testBCRSMatrix<Experimental::BCRSMatrix<double>, BlockVector<double> >(size);

  // Test scalar matrices with complex numbers
  ret += testBCRSMatrix<Experimental::BCRSMatrix<std::complex<double>>, BlockVector<std::complex<double>>>(10);

  // All storage must be allocated with the given allocator, and released correctly
  {
    using Alloc = Experimental::Test::CheckingAllocator<double>;
    Dune::TestSuite test("BCRSMatrix with CheckingAllocator");
    ret += testBCRSMatrix<Experimental::BCRSMatrix<double, uint_least32_t, Alloc>, BlockVector<double> >(size, Alloc(1));
    Experimental::Test::checkAllReleased(test, "Laplacian", 1);
    ret += test.exit();
  }
  ret += testBuilderStorage();
  ret += testAllocatorPropagation();
  ret += testNestedMatrices();

#if __cpp_lib_memory_resource
  // This allocator cannot be assigned, and constructs objects with itself as an extra argument if they support it
  {
    using Matrix = Experimental::BCRSMatrix<double, uint_least32_t, std::pmr::polymorphic_allocator<double>>;
    std::pmr::monotonic_buffer_resource resource;
    ret += testBCRSMatrix<Matrix, BlockVector<double>>(size, &resource);

    Dune::TestSuite test("BCRSMatrix with std::pmr::polymorphic_allocator");
    Matrix matrix(2, 2, 2, Matrix::implicit, &resource);
    matrix.entry(0, 1);
    matrix.compress();
    Matrix moved(std::move(matrix));
    test.check(moved.nonzeroes() == 1 && moved.get_allocator().resource() == &resource, "move keeps the memory resource");
    Matrix other(2, 2, 2, Matrix::row_wise, &resource);
    swap(moved, other);
    test.check(other.nonzeroes() == 1 && moved.buildMode() == Matrix::row_wise, "swap exchanges matrices and builders");
    moved = std::move(other);
    test.check(moved.nonzeroes() == 1 && moved.buildMode() == Matrix::unknown, "move assignment replaces the builder");
    ret += test.exit();
  }
#endif

  // Dimension-sensitive check: non-square matrix catches swapped domain/range arguments.
  {
    using Matrix = Experimental::BCRSMatrix<double>;
    constexpr std::size_t rows = 4;
    constexpr std::size_t cols = 7;

    Matrix mat;
    mat.setBuildMode(Matrix::row_wise);
    mat.setSize(rows, cols, rows * 3);

    for (auto row = mat.createbegin(); row != mat.createend(); ++row)
    {
      const std::size_t i = row.index();
      const std::array<std::size_t, 3> pattern = {i % cols, (i + 2) % cols, (i + 4) % cols};
      for (const auto j : pattern)
        row.insert(j);
    }

    for (auto row = mat.begin(); row != mat.end(); ++row)
      for (auto col = row->begin(); col != row->end(); ++col)
        *col = 0.2 * static_cast<double>(1 + row.index() + 2 * col.index());

    BlockVector<double> domain(cols);
    BlockVector<double> range(rows);
    testMatrixVectorProducts(mat, domain, range);
  }

  // ////////////////////////////////////////////////////////////
  //   Test the BCRSMatrix class -- a sparse dynamic matrix
  // ////////////////////////////////////////////////////////////

  {
    Experimental::BCRSMatrix<double> bcrsMatrix(4,4, Experimental::BCRSMatrix<double>::random);

    bcrsMatrix.setrowsize(0,2);
    bcrsMatrix.setrowsize(1,3);
    bcrsMatrix.setrowsize(2,3);
    bcrsMatrix.setrowsize(3,2);

    bcrsMatrix.endrowsizes();

    bcrsMatrix.addindex(0, 0);
    bcrsMatrix.addindex(0, 1);

    bcrsMatrix.addindex(1, 0);
    bcrsMatrix.addindex(1, 1);
    bcrsMatrix.addindex(1, 2);

    bcrsMatrix.addindex(2, 1);
    bcrsMatrix.addindex(2, 2);
    bcrsMatrix.addindex(2, 3);

    bcrsMatrix.addindex(3, 2);
    bcrsMatrix.addindex(3, 3);

    bcrsMatrix.endindices();

    for (auto row = bcrsMatrix.begin(); row != bcrsMatrix.end(); ++row)
      for (auto col = row->begin(); col != row->end(); ++col)
        *col = 1.0 + static_cast<double>(row.index()) * static_cast<double>(col.index());

    BlockVector<double> x(4), y(4);
    testMatrix(bcrsMatrix, x, y);

    // Test whether matrix resizing works
    int resize = 3;
    bcrsMatrix.setBuildMode(Experimental::BCRSMatrix<double>::random);
    bcrsMatrix.setSize(resize, resize, resize);

    for (int i = 0; i < resize; i++)
      bcrsMatrix.setrowsize(i, 1);
    bcrsMatrix.endrowsizes();

    for (int i = 0; i < resize; i++)
      bcrsMatrix.addindex(i, i);
    bcrsMatrix.endindices();

    for (int i = 0; i < resize; i++)
      bcrsMatrix[i][i] = 1.0;

    x.resize(resize);
    y.resize(resize);
    testMatrix(bcrsMatrix, x, y);
  }

  // ////////////////////////////////////////////////////////////
  //   Test the BCRSMatrix class with FieldMatrix entries
  // ////////////////////////////////////////////////////////////

  {
    Experimental::BCRSMatrix<FieldMatrix<double,2,2>> bcrsMatrix2x2(4, 4, Experimental::BCRSMatrix<FieldMatrix<double,2,2>>::random);

    bcrsMatrix2x2.setrowsize(0,2);
    bcrsMatrix2x2.setrowsize(1,3);
    bcrsMatrix2x2.setrowsize(2,3);
    bcrsMatrix2x2.setrowsize(3,2);

    bcrsMatrix2x2.endrowsizes();

    bcrsMatrix2x2.addindex(0, 0);
    bcrsMatrix2x2.addindex(0, 1);

    bcrsMatrix2x2.addindex(1, 0);
    bcrsMatrix2x2.addindex(1, 1);
    bcrsMatrix2x2.addindex(1, 2);

    bcrsMatrix2x2.addindex(2, 1);
    bcrsMatrix2x2.addindex(2, 2);
    bcrsMatrix2x2.addindex(2, 3);

    bcrsMatrix2x2.addindex(3, 2);
    bcrsMatrix2x2.addindex(3, 3);

    bcrsMatrix2x2.endindices();

    for (auto row = bcrsMatrix2x2.begin(); row != bcrsMatrix2x2.end(); ++row)
      for (auto col = row->begin(); col != row->end(); ++col)
        *col = 1.0 + static_cast<double>(row.index()) * static_cast<double>(col.index());

    testSuperMatrix(bcrsMatrix2x2);

    // Test whether matrix resizing works
    int resize = 3;
    bcrsMatrix2x2.setBuildMode(Experimental::BCRSMatrix<FieldMatrix<double,2,2>>::random);
    bcrsMatrix2x2.setSize(resize, resize, resize);

    for (int i = 0; i < resize; i++)
      bcrsMatrix2x2.setrowsize(i, 1);
    bcrsMatrix2x2.endrowsizes();

    for (int i = 0; i < resize; i++)
      bcrsMatrix2x2.addindex(i, i);
    bcrsMatrix2x2.endindices();

    for (int i = 0; i < resize; i++)
      bcrsMatrix2x2[i][i] = 1.0;

    testSuperMatrix(bcrsMatrix2x2);
  }

  // ////////////////////////////////////////////////////////////
  //   Regression tests for BCRSMatrix state handling
  // ////////////////////////////////////////////////////////////

  {
    using Matrix = Experimental::BCRSMatrix<double>;

    Matrix mat;
    if (mat.buildMode() != Matrix::unknown) {
      std::cerr << "ERROR: Default-constructed matrix must report BuildMode::unknown" << std::endl;
      ++ret;
    }

    mat.setBuildMode(Matrix::row_wise);
    if (mat.buildMode() != Matrix::row_wise) {
      std::cerr << "ERROR: setBuildMode(row_wise) not reflected by buildMode()" << std::endl;
      ++ret;
    }

    mat.setBuildMode(Matrix::implicit);
    if (mat.buildMode() != Matrix::implicit) {
      std::cerr << "ERROR: setBuildMode(implicit) not reflected by buildMode()" << std::endl;
      ++ret;
    }

    mat.setBuildMode(Matrix::unknown);
    if (mat.buildMode() != Matrix::unknown) {
      std::cerr << "ERROR: setBuildMode(unknown) not reflected by buildMode()" << std::endl;
      ++ret;
    }

    mat.setBuildMode(Matrix::row_wise);
    mat.setSize(0, 0, 0);

    // Without rows there is nothing to iterate over, but the build must be finalized.
    for (std::size_t nnz : {0, 4}) {
      Matrix noRows(0, 5, nnz, Matrix::row_wise);
      std::size_t iterations = 0;
      for (auto row = noRows.createbegin(); row != noRows.createend(); ++row)
        ++iterations;
      if (iterations != 0 || noRows.N() != 0 || noRows.M() != 5 || noRows.nonzeroes() != 0 || noRows.buildMode() != Matrix::unknown) {
        std::cerr << "ERROR: row-wise build without rows must give a finalized matrix" << std::endl;
        ++ret;
      }
    }

    // Finalizing a build must keep matrix data and reset build mode to unknown.
    mat.setBuildMode(Matrix::implicit);
    mat.setSize(2, 2, 2);
    mat.setrowsize(0, 1);
    mat.setrowsize(1, 1);
    mat.endrowsizes();
    mat.addindex(0, 0);
    mat.addindex(1, 1);
    mat.endindices();
    mat[0][0] = 3.0;
    mat[1][1] = 4.0;

    if (mat.buildMode() != Matrix::unknown) {
      std::cerr << "ERROR: finalized matrix must report BuildMode::unknown" << std::endl;
      ++ret;
    }
    if (mat.N() != 2 || mat.M() != 2 || mat[0][0] != 3.0 || mat[1][1] != 4.0) {
      std::cerr << "ERROR: finalizing build must preserve constructed matrix" << std::endl;
      ++ret;
    }

    // Self-assignment must be a no-op and keep the matrix usable.
    mat = mat;
    if (mat.N() != 2 || mat.M() != 2 || mat[0][0] != 3.0 || mat[1][1] != 4.0 || mat.buildMode() != Matrix::unknown) {
      std::cerr << "ERROR: self-copy-assignment must preserve matrix state" << std::endl;
      ++ret;
    }
  }

  {
    using Matrix = Experimental::BCRSMatrix<double>;

    Matrix rowWise;
    rowWise.setBuildMode(Matrix::row_wise);
    rowWise.setSize(3, 3, 6);

    Matrix implicit;
    implicit.setBuildMode(Matrix::implicit);
    implicit.setSize(3, 3, 6);

    rowWise.swap(implicit);

    if (rowWise.buildMode() != Matrix::implicit) {
      std::cerr << "ERROR: swap() must swap active builder state (expected implicit)" << std::endl;
      ++ret;
    }

    if (implicit.buildMode() != Matrix::row_wise) {
      std::cerr << "ERROR: swap() must swap active builder state (expected row_wise)" << std::endl;
      ++ret;
    }

    try {
      rowWise.setrowsize(0, 2);
      rowWise.setrowsize(1, 1);
      rowWise.setrowsize(2, 1);
      rowWise.endrowsizes();
      rowWise.addindex(0, 0);
      rowWise.addindex(0, 1);
      rowWise.addindex(1, 1);
      rowWise.addindex(2, 2);
      rowWise.endindices();
    } catch (const Dune::Exception& e) {
      std::cerr << "ERROR: swapped implicit builder became unusable: " << e.what() << std::endl;
      ++ret;
    }

    try {
      for (auto row = implicit.createbegin(); row != implicit.createend(); ++row) {
        row.insert(row.index());
      }
    } catch (const Dune::Exception& e) {
      std::cerr << "ERROR: swapped row-wise builder became unusable: " << e.what() << std::endl;
      ++ret;
    }
  }

  // Allocator propagation must be correct for copy and move assignment.
  {
    using Alloc = CustomAllocator<double>;
    using Matrix = Experimental::BCRSMatrix<double, uint_least32_t, Alloc>;

    Matrix mat1(Alloc{});
    mat1.setBuildMode(Matrix::implicit);
    mat1.setSize(2, 2, 2);
    mat1.setrowsize(0, 1);
    mat1.setrowsize(1, 1);
    mat1.endrowsizes();
    mat1.addindex(0, 0);
    mat1.addindex(1, 1);
    mat1.endindices();
    mat1[0][0] = 5.0;
    mat1[1][1] = 6.0;

    Matrix mat2(std::allocator_traits<Alloc>::select_on_container_copy_construction(mat1.get_allocator()));
    mat2 = mat1;

    if (mat2.N() != 2 || mat2.M() != 2 || mat2[0][0] != 5.0 || mat2[1][1] != 6.0) {
      std::cerr << "ERROR: copy assignment must preserve matrix state" << std::endl;
      ++ret;
    }

    Matrix mat3(std::allocator_traits<Alloc>::select_on_container_copy_construction(mat1.get_allocator()));
    mat3 = std::move(mat1);

    if (mat3.N() != 2 || mat3.M() != 2 || mat3[0][0] != 5.0 || mat3[1][1] != 6.0) {
      std::cerr << "ERROR: move assignment must preserve matrix state" << std::endl;
      ++ret;
    }
  }
  return ret;
}
