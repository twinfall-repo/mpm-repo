#pragma once

#include <Eigen/Dense>     
#include <Eigen/Sparse>     
#include <particles.h>     
#include "mpm_data.h"      
#include "DofMapping.h"
#include <vector>           
#include <map>
#include <tuple>
#include <array>

using idx_t = dof::idx_t;
using ElasticityDOFCounts = dof::VectorDOFCounts;
using ElasticityPivotArrays = dof::VectorPivotArrays;
using ElasticityDOFMapping = dof::VectorDOFMapping;

struct ParticleNodeBMatrix {
    idx_t node;
    Eigen::Matrix<double, 3, 2> matrix;

    ParticleNodeBMatrix() {
        matrix.setZero();
    }
};

using ParticleLocalBMatrixSet = std::array<ParticleNodeBMatrix, 4>;
using particle_Bmatrices = std::vector<ParticleLocalBMatrixSet>;

struct ParticleStrainState {
        std::vector<double> exx;
        std::vector<double> eyy;
        std::vector<double> gxy;

        ParticleStrainState() = default;
        explicit ParticleStrainState(idx_t num_particles)
                : exx(num_particles, 0.0),
                    eyy(num_particles, 0.0),
                    gxy(num_particles, 0.0) {}
};

struct ParticleStressState {
        std::vector<double> sxx;
        std::vector<double> syy;
        std::vector<double> sxy;

        ParticleStressState() = default;
        explicit ParticleStressState(idx_t num_particles)
                : sxx(num_particles, 0.0),
                     syy(num_particles, 0.0),
                    sxy(num_particles, 0.0) {}
};

// Deformation gradient F per particle (2D, full non-symmetric tensor)
struct ParticleDefGradState {
        std::vector<double> Fxx;
        std::vector<double> Fxy;
        std::vector<double> Fyx;
        std::vector<double> Fyy;

        ParticleDefGradState() = default;
        explicit ParticleDefGradState(idx_t num_particles)
                : Fxx(num_particles, 1.0),
                    Fxy(num_particles, 0.0),
                    Fyx(num_particles, 0.0),
                    Fyy(num_particles, 1.0) {}
};

struct ParticleHistoryState {
        std::vector<double> h;
        std::vector<double> h_I;    // mode I part of h, taken when h was last updated
        std::vector<double> h_II;   // mode II part of h

        ParticleHistoryState() = default;
        explicit ParticleHistoryState(idx_t num_particles)
                : h(num_particles, 0.0),
                  h_I(num_particles, 0.0),
                  h_II(num_particles, 0.0) {}
};

class ElasticityAssembler {
public:
    // Constructor
    ElasticityAssembler();
    
    // Destructor
    ~ElasticityAssembler() = default;

    // Function to map a grid variable to a dof-ordered Eigen vector
    Eigen::VectorXd map_gridvar_to_dof_vec(const std::map<std::string, 
                                            std::vector<double>>& grid_vars,
                                            std::string var_name,
                                            idx_t component,
                                            const ElasticityDOFMapping& dof_map);

    void map_dof_vec_to_gridvar(const Eigen::VectorXd& var_dof,
                                std::map<std::string, std::vector<double>>& grid_vars,
                                std::string var_name,
                                idx_t component,
                                const ElasticityDOFMapping& dof_map);
    
    // Precomputes strain-displacement B-matrices for all particles
    particle_Bmatrices compute_B_matrices(particles_t& p);
    
    // Computes the DOF mapping.
    //
    // A node is activated when a particle's cell touches it, which admits nodes holding almost
    // no material: V_I can fall to ~1e-10 against a cell volume of 1.6e-5. Such a node still
    // carries a full DOF pair, its stiffness row scales with V_I, and K becomes near-singular
    // there (the MPM analogue of the cut-FEM small-cell problem). nodal_volume/min_nodal_volume
    // suppress those: a free DOF whose V_I falls below min_nodal_volume is left inactive
    // (pivot 0), which the assembly and the DOF<->grid maps already treat as a homogeneous
    // Dirichlet condition. Prescribed (Dirichlet) DOFs are never suppressed, so no boundary
    // condition can be dropped this way. min_nodal_volume <= 0 disables the test entirely.
    ElasticityDOFMapping compute_elasticity_dof_mapping(particles_t& p,
        const std::map<std::string, std::vector<int>>& node_info,
        const std::map<std::string, std::vector<double>>& node_info_val,
        const std::vector<double>& nodal_volume,
        double min_nodal_volume);
    
    // Maps from grid node and component to global DOF index
    idx_t grid_to_dof_mapping(
        idx_t node_id, 
        int component, 
        const ElasticityDOFMapping& dof_map) const;
    
    // Maps from global DOF index to grid node and component  
    std::pair<idx_t, int> dof_to_grid_mapping(
        idx_t dof_index,
        const ElasticityDOFMapping& dof_map) const;
    
    // Assembles global external force vector in blocked DOF ordering.
    // body_force_factor scales b_x_p/b_y_p only (the gravity ramp load factor); tractions are
    // always applied in full. It is applied on the fly, so dprops keeps the unscaled body force
    // and restart checkpoints stay independent of where the ramp happened to be.
    Eigen::VectorXd assemble_global_force_vector(
        particles_t& p,
        std::map<std::string, std::vector<double>>& grid_vars,
        const ElasticityDOFMapping& dof_map,
        double body_force_factor = 1.0);

    // Computes nodal momentum (mom_x_g, mom_y_g) from particle mass and velocity via p2g.
    // Assumes nodal mass (M_g) has already been mapped to grid_vars.
    void compute_nodal_momentum(
        particles_t& p,
        std::map<std::string, std::vector<double>>& grid_vars);

    // updates nodal momentum from external and internal forces
    void update_nodal_momentum(
        std::map<std::string, std::vector<double>>& grid_vars,
        double dt);

    void compute_nodal_velocity(
        particles_t& p,
        std::map<std::string, std::vector<double>>& grid_vars,
        const std::map<std::string, std::vector<int>>& bc_info);

    // Computes the updated deformation gradient F^{n+1} = (I + dt * L) * F^n for all particles,
    // with the velocity gradient L_ij = dv_i/dx_j = sum_I v_I,i * dN_I/dx_j from the grid velocity
    // currently in vx_g / vy_g. F^n is read from dprops (F_xx_p, F_xy_p, F_yx_p, F_yy_p).
    void compute_deformation_gradient(
        particles_t& p,
        const std::map<std::string, std::vector<double>>& grid_vars,
        const particle_Bmatrices& particle_Bmatrices,
        double dt,
        ParticleDefGradState& F_state);

    // Updates particle velocities (vx_p, vy_p) from the grid with a PIC/FLIP blend:
    // v_p = (1 - FLIP_weight) * v_PIC + FLIP_weight * v_FLIP (1 = pure FLIP, 0 = pure PIC).
    // vx_g/vy_g must hold v^{n+1}; vx_g_old/vy_g_old are the grid velocities v^n.
    void update_particle_velocity(
        particles_t& p,
        std::map<std::string, std::vector<double>>& grid_vars,
        const std::vector<double>& vx_g_old,
        const std::vector<double>& vy_g_old,
        double FLIP_weight);

    // Computes constitutive matrices for all particles
    void compute_constitutive_matrices(particles_t& p,
                                       const ParticleStrainState* strain_state,
                                       bool is_plane_stress,
                                       std::vector<Eigen::Matrix3d>& D_matrices);

    // Assembles the global stiffness matrix K = [K_ff 0; 0 I] using DOF mapping.
    // The free-row/Dirichlet-column block K_fc is returned separately (same size as K)
    // so that K_fc * u_D can be moved to the right-hand side.
    std::pair<Eigen::SparseMatrix<double>, Eigen::SparseMatrix<double>> assemble_global_stiffness_matrix(
        particles_t& p,
        const particle_Bmatrices& particle_Bmatrices,
        const std::vector<Eigen::Matrix3d>& D_matrices,
        const ElasticityDOFMapping& dof_map,
        double diag_reg);

    // Increments displacement and stores it in grid_vars, returns updated displacement vector
    Eigen::VectorXd increment_displacement(
        const Eigen::VectorXd& du,
        Eigen::VectorXd& u,
        std::map<std::string, std::vector<double>>& grid_vars,
        const ElasticityDOFMapping& dof_map);

    // Computes strains from displacement and fills strain_state in place
    void compute_strain(
        const std::map<std::string, std::vector<double>>& grid_vars,
        particles_t& p,
        const particle_Bmatrices& particle_Bmatrices,
        ParticleStrainState& strain_state);

    // Computes stress from provided strain state and fills stress_state in place
    void compute_stress(
        particles_t& p,
        const ParticleStrainState& strain_state,
        const std::vector<Eigen::Matrix3d>& D_matrices,
        ParticleStressState& stress_state);

    // Computes internal force from stress_state
    Eigen::VectorXd compute_internal_forces(
        particles_t& p,
        const ParticleStressState& stress_state,
        const particle_Bmatrices& particle_Bmatrices,
        std::map<std::string, std::vector<double>>& grid_vars,
        const ElasticityDOFMapping& dof_map);
        
    // Computes history field H for all particles and fills history_state in place.
    // tensile_stress_driver: H = max(H, <sigma1>^2/(2E)) of the undamaged stress, all in H_I;
    // otherwise psi+ of the spectral split of the strain.
    void compute_History_Field(
        particles_t& p,
        ParticleStrainState& strain_state,
        bool is_plane_stress,
        ParticleHistoryState& history_state,
        bool tensile_stress_driver = false);

    // Returns (f_ext_penalty, f_int_penalty, K_penalty, K_penalty_fc). Dirichlet rows are left
    // out; the free-row/Dirichlet-column block is returned in K_penalty_fc, as for the stiffness.
    using PenaltyTerms = std::tuple<Eigen::VectorXd, Eigen::VectorXd,
                                    Eigen::SparseMatrix<double>, Eigen::SparseMatrix<double>>;

    PenaltyTerms assemble_penalty_terms(
        particles_t& p,
        Eigen::VectorXd& displacement,
        const ElasticityDOFMapping& dof_map,
        int current_step = -1);

private:
    // Grid nodes with mass below this times the largest nodal mass get zero velocity
    static constexpr double nodal_mass_rel_tol_ = 1e-10;
    // Degradation g with |g - 1| below this: undamaged, the isotropic D without the split
    static constexpr double undegraded_tol_ = 1e-12;
    // Shear strain with |gamma_xy| below this: diagonal strain, the axes are the eigenvectors
    static constexpr double shear_strain_zero_tol_ = 1e-12;
    // Principal strains closer than this are treated as repeated in the projector P+
    static constexpr double eigenvalue_coincidence_tol_ = 1e-12;
    // Lower bound of the shape functions in the penalty operator of the weak BCs
    static constexpr double shape_function_floor_ = 1e-16;
    // Penalty matrix entries with magnitude below this are not assembled
    static constexpr double penalty_entry_drop_tol_ = 1e-15;
};