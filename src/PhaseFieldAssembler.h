#ifndef PHASE_FIELD_ASSEMBLER_H
#define PHASE_FIELD_ASSEMBLER_H

#include <vector>
#include <map>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "particles.h"
#include "DofMapping.h"
#include "ElasticityAssembler.h"

using idx_t = dof::idx_t;
using PhaseFieldDOFMapping = dof::ScalarDOFMapping;

class PhaseFieldAssembler {
public:
    // constructor
    PhaseFieldAssembler();
    
    //destructor
    ~PhaseFieldAssembler() = default;

    PhaseFieldDOFMapping compute_phasefield_dof_mapping(const particles_t& p) const;

    Eigen::VectorXd map_gridvar_to_dof_vec(
        const std::map<std::string, std::vector<double>>& grid_vars,
        std::string var_name,
        const PhaseFieldDOFMapping& dof_map) const;

    void map_dof_vec_to_gridvar(
        const Eigen::VectorXd& var_dof,
        std::map<std::string, std::vector<double>>& grid_vars,
        std::string var_name,
        const PhaseFieldDOFMapping& dof_map) const;
    
    // threshold = false: reaction 1 + 4 l0 (1-k) (H_I/Gc + H_II/Gc_II)              (AT2)
    // threshold = true : reaction 1 + zeta_p <(H_I + H_II)/psi_c - 1>, psi_c = sigmac_p^2/(2E)
    Eigen::SparseMatrix<double> assemble_matrix(
        const particles_t& p,
        const std::map<std::string, std::vector<double>>& grid_vars,
        const PhaseFieldDOFMapping& dof_map,
        const ParticleHistoryState* history_state = nullptr,
        double diag_reg = 0.0,
        bool threshold = false
    );

private:
    // Cell matrix entries with |k_IJ| below this are not assembled
    static constexpr double matrix_entry_drop_tol_ = 1e-15;
    // Diagonal entries with |K_ii| below this (inactive DOFs) are set to 1
    static constexpr double zero_diagonal_tol_ = 1e-15;
};

#endif // PHASE_FIELD_ASSEMBLER_H
