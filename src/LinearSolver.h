#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <Eigen/CholmodSupport>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <map>
#include <memory>
#include <string>

class LinearSolver {
public:
    enum class Strategy {
        LDLT_FIRST,
        LLT_FIRST
    };

    // Constructor
    LinearSolver();
    
    // Destructor
    ~LinearSolver() = default;
    
    // Extreme eigenvalues of the free block of K, estimated on request (diagnostic only)
    struct ConditioningEstimate {
        bool valid = false;          // false if not requested or the iteration broke down
        std::string solver;          // factorization the estimate used
        double backward_err = 0.0;   // |K x - f| / (|K| |x| + |f|) of the solve itself
        double lambda_max = 0.0;
        double lambda_min = 0.0;
        int it_max = 0;              // power iterations used for lambda_max
        int it_min = 0;              // inverse iterations used for lambda_min
        Eigen::VectorXd v_min;       // unit eigenvector of lambda_min (full system size)
    };

    // Select factorization strategy for the sparse solver chain
    void set_strategy(Strategy strategy);

    // Estimate the extreme eigenvalues at the next solve() only, on the leading
    // n_free x n_free block (the trailing rows must be decoupled, e.g. Dirichlet identity rows)
    void request_conditioning_estimate(Eigen::Index n_free);

    // Result of the last solve(); valid == false if no estimate was requested for it
    const ConditioningEstimate& last_conditioning() const { return cond_; }

    // Solve sparse linear system K * u = f: CHOLMOD Cholesky first, UMFPACK LU (then SparseLU)
    // as fallback. If Cholesky fails for a problem, it is skipped for that problem for the
    // rest of the time step.
    Eigen::VectorXd solve(const Eigen::SparseMatrix<double>& K,
                          const Eigen::SparseMatrix<double>& Kpenalty,
                          const Eigen::VectorXd& f,
                          const std::string& prob_name,
                          int time_step,
                          const std::string& output_dir);

    // Frees the cached Cholesky factors (call at the end of a time step: they hold the
    // memory of a full factor between solves)
    void release_factorizations() { cholesky_cache_.clear(); }

private:
    // Per problem: the CHOLMOD symbolic analysis is redone only when the sparsity pattern
    // changes; otherwise only the numerical factorization is computed
    struct CholeskyCache {
        std::unique_ptr<Eigen::CholmodSupernodalLLT<Eigen::SparseMatrix<double>>> llt;
        Eigen::Index n = -1;
        Eigen::Index nnz = -1;
        std::uint64_t pattern_hash = 0;
    };
    std::map<std::string, CholeskyCache> cholesky_cache_;

    // Cholesky is tried only if |K - K^T| / |K| is below this, since CHOLMOD reads one triangle
    static constexpr double symmetry_rel_tol_ = 1e-12;
    // Cholesky solution accepted if |K x - f| / (|K| |x| + |f|) is below this
    static constexpr double cholesky_backward_err_tol_ = 1e-10;
    // Added to the denominator of the backward error, to avoid 0/0 when K, x and f vanish
    static constexpr double backward_err_denom_floor_ = 1e-300;

    // Eigenvalue iterations stop at this relative change of the Rayleigh quotient
    static constexpr double eig_rel_tol_ = 1e-3;
    // Matrix-vector products are cheap, solves are not: separate iteration caps
    static constexpr int power_max_it_ = 100;
    static constexpr int inverse_max_it_ = 30;

    // Returns false (and leaves x untouched) if K is not symmetric, not positive definite,
    // or the solution fails the backward-error check. With estimate = true, also fills cond_
    // from the Cholesky factor on success.
    bool try_cholesky(const Eigen::SparseMatrix<double>& K,
                      const Eigen::VectorXd& f,
                      Eigen::VectorXd& x,
                      std::string& reason,
                      bool estimate,
                      const std::string& prob_name);

    Strategy strategy_ = Strategy::LDLT_FIRST;
    std::map<std::string, int> cholesky_skipped_at_step_;

    bool estimate_next_ = false;
    Eigen::Index cond_n_free_ = 0;
    ConditioningEstimate cond_;
};
