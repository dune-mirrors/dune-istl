// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception
// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:

/** \file
 * \brief The option to solve rows without off-diagonal entries in pre() of AMG, KAMG and FastAMG.
 */

#include "config.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>

#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>

#include <dune/istl/bcrsmatrix.hh>
#include <dune/istl/bvector.hh>
#include <dune/istl/operators.hh>
#include <dune/istl/preconditioners.hh>
#include <dune/istl/solvers.hh>
#include <dune/istl/paamg/amg.hh>
#include <dune/istl/paamg/fastamg.hh>
#include <dune/istl/paamg/kamg.hh>
#include <dune/istl/test/laplacian.hh>

template<int blockSize>
struct Problem
{
  using Matrix = Dune::BCRSMatrix<Dune::FieldMatrix<double,blockSize,blockSize>>;
  using Vector = Dune::BlockVector<Dune::FieldVector<double,blockSize>>;
  using Operator = Dune::MatrixAdapter<Matrix,Vector,Vector>;

  static constexpr std::size_t dirichletRow = 7;
  static constexpr double dirichletValue = 5;

  Problem()
  {
    setupLaplacian(matrix, 30);
    // Row without off-diagonal entries, and not scaled to one: the solution there is dirichletValue.
    matrix[dirichletRow] = 0;
    for (int i = 0; i < blockSize; ++i)
      matrix[dirichletRow][dirichletRow][i][i] = 2;
    b.resize(matrix.N());
    b = 1;
    b[dirichletRow] = 2*dirichletValue;
    op = std::make_shared<Operator>(matrix);
  }

  Matrix matrix;
  Vector b;
  std::shared_ptr<Operator> op;
};

// Check which entries pre() changes, and that the solver converges to the same solution in both cases.
template<class P, class AMG>
Dune::TestSuite check(const P& problem, AMG& amg, bool presolve, const std::string& name)
{
  using Vector = typename P::Vector;
  Dune::TestSuite t(name + (presolve ? " with" : " without") + " pre-solve");

  Vector x(problem.matrix.N()), b(problem.b);
  x = 3;
  amg.pre(x, b);
  for (std::size_t i = 0; i < x.N(); ++i) {
    typename Vector::block_type expected(presolve && i == P::dirichletRow ? P::dirichletValue : 3.);
    expected -= x[i];
    t.check(expected.infinity_norm() < 1e-14) << "Wrong value in row " << i << " after pre()";
  }
  amg.post(x);

  b = problem.b;
  x = 3;
  // KAMG is not a linear preconditioner, so the solver has to be a flexible one.
  Dune::RestartedFlexibleGMResSolver<Vector> solver(*problem.op, amg, 1e-10, 50, 200, 0);
  Dune::InverseOperatorResult res;
  solver.apply(x, b, res);
  t.check(res.converged) << "The solver did not converge";
  Vector defect(problem.b);
  problem.op->applyscaleadd(-1, x, defect);
  t.check(defect.infinity_norm() < 1e-6) << "Wrong solution";
  return t;
}

template<int blockSize>
Dune::TestSuite testBlockSize()
{
  using P = Problem<blockSize>;
  using Matrix = typename P::Matrix;
  using Vector = typename P::Vector;
  using Operator = typename P::Operator;
  using Smoother = Dune::SeqSSOR<Matrix,Vector,Vector>;
  using SmootherArgs = typename Dune::Amg::SmootherTraits<Smoother>::Arguments;
  using Criterion = Dune::Amg::CoarsenCriterion<Dune::Amg::SymmetricCriterion<Matrix,Dune::Amg::FirstDiagonal>>;
  using AMG = Dune::Amg::AMG<Operator,Vector,Smoother>;

  Dune::TestSuite t("block size " + std::to_string(blockSize));
  const P problem;

  t.check(Dune::Amg::Parameters().getDirichletPresolve()) << "The pre-solve has to be the default";

  for (bool presolve : {true, false}) {
    Criterion criterion(15, 50);
    criterion.setDebugLevel(0);
    // FastAMG does at most one smoothing step.
    criterion.setNoPreSmoothSteps(1);
    criterion.setNoPostSmoothSteps(1);
    criterion.setDirichletPresolve(presolve);

    AMG amg(*problem.op, criterion, SmootherArgs());
    t.require(amg.levels() > 1) << "The test needs several levels";
    t.subTest(check(problem, amg, presolve, "AMG"));

    AMG copy(amg);
    t.subTest(check(problem, copy, presolve, "Copy of AMG"));

    Dune::Amg::KAMG<Operator,Vector,Smoother> kamg(*problem.op, criterion, SmootherArgs());
    t.subTest(check(problem, kamg, presolve, "KAMG"));

    Dune::Amg::FastAMG<Operator,Vector> fastamg(problem.op, criterion, criterion);
    t.subTest(check(problem, fastamg, presolve, "FastAMG"));

    Dune::ParameterTree config;
    config["coarsenTarget"] = "50";
    config["dirichletPresolve"] = presolve ? "true" : "false";
    AMG configured(problem.op, config);
    t.subTest(check(problem, configured, presolve, "AMG from ParameterTree"));
  }

  AMG configured(problem.op, Dune::ParameterTree());
  t.subTest(check(problem, configured, true, "AMG from empty ParameterTree"));
  return t;
}

int main()
{
  Dune::TestSuite t;
  t.subTest(testBlockSize<1>());
  t.subTest(testBlockSize<2>());
  return t.exit();
}
