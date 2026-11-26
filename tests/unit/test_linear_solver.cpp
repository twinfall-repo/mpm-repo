// LinearSolver::solve tries CHOLMOD Cholesky first and falls back to UMFPACK LU when the matrix
// is not symmetric positive definite. Both paths are exercised on small 1D systems whose
// solution is known to be well defined:
//   spd_cholesky:     the 1D Laplacian tridiag(-1, 2, -1), symmetric positive definite
//   nonsymmetric_lu:  the same plus an upwind convection term, nonsymmetric, so Cholesky is
//                     rejected by the symmetry check and LU is used

#include <Eigen/Sparse>
#include "LinearSolver.h"
#include "fixtures.h"

namespace {

// Sparse n x n matrix tridiag(-1 - a, 2 + a, -1): a = 0 is the 1D Laplacian, a > 0 adds an
// upwind convection term and makes it nonsymmetric.
Eigen::SparseMatrix<double> tridiagonal(int n, double convection) {
    std::vector<Eigen::Triplet<double>> entries;
    for (int i = 0; i < n; ++i) {
        entries.emplace_back(i, i, 2.0 + convection);
        if (i > 0) entries.emplace_back(i, i - 1, -1.0 - convection);
        if (i + 1 < n) entries.emplace_back(i, i + 1, -1.0);
    }
    Eigen::SparseMatrix<double> K(n, n);
    K.setFromTriplets(entries.begin(), entries.end());
    return K;
}

// ||K x - f|| / ||f||: round-off for a correct solve of these well-conditioned systems.
double relative_residual(const Eigen::SparseMatrix<double>& K, const Eigen::VectorXd& x,
                         const Eigen::VectorXd& f) {
    return (K * x - f).norm() / f.norm();
}

// The arguments of solve() not under test: the penalty matrix (only used by the commented-out
// export), the problem name and step (used in the log and for the "skip Cholesky" bookkeeping)
// and the output folder (export only)
const std::string problem = "test";
const std::string no_output_dir = "";

}  // namespace

// Parameterized over the convection coefficient: 0 (SPD, Cholesky) and 0.5 (nonsymmetric, LU).
class LinearSolverSystems : public testing::TestWithParam<double> {};

// Whichever path the solver takes, the solution satisfies the system up to round-off.
TEST_P(LinearSolverSystems, SolvesToRoundOff) {
    const int n = 50;
    const auto K = tridiagonal(n, GetParam());
    const Eigen::VectorXd f = Eigen::VectorXd::LinSpaced(n, 1.0, 2.0);

    LinearSolver solver;
    const Eigen::VectorXd x = solver.solve(K, K, f, problem, 1, no_output_dir);

    // a size mismatch would mean the solver returned an empty or wrong vector
    ASSERT_EQ(x.size(), n);
    EXPECT_LT(relative_residual(K, x, f), 1e-12);
}

// After Cholesky fails on a problem, the solver goes straight to LU for the rest of that step.
// A second solve in the same step must still give the same solution.
TEST_P(LinearSolverSystems, SecondSolveInTheSameStepAgrees) {
    const int n = 30;
    const int step = 7;
    const auto K = tridiagonal(n, GetParam());
    const Eigen::VectorXd f = Eigen::VectorXd::Ones(n);

    LinearSolver solver;
    // the first call may reject Cholesky and record it for this step; the second then skips it
    const Eigen::VectorXd first = solver.solve(K, K, f, problem, step, no_output_dir);
    const Eigen::VectorXd second = solver.solve(K, K, f, problem, step, no_output_dir);

    EXPECT_LT((first - second).norm(), 1e-12 * first.norm());
}

// Known issue, code review of 2026-11-05, finding 2: when both UMFPACK and SparseLU fail, solve()
// prints an error and returns a zero vector, and the run goes on (c = 0 everywhere for the
// phase field). Proposed behaviour: throw, so that main() writes the emergency checkpoint and
// stops. Enable once the fix is agreed.
TEST(LinearSolverKnownIssue, DISABLED_SingularSystemThrows) {
    Eigen::SparseMatrix<double> zero(3, 3);   // no entry at all: singular
    const Eigen::VectorXd f = Eigen::VectorXd::Ones(3);
    LinearSolver solver;
    EXPECT_THROW(solver.solve(zero, zero, f, problem, 1, no_output_dir), std::exception);
}

INSTANTIATE_TEST_SUITE_P(Systems, LinearSolverSystems, testing::Values(0.0, 0.5),
                         [](const auto& info) {
                             return info.param == 0.0 ? "spd_cholesky" : "nonsymmetric_lu";
                         });
