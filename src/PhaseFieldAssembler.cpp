#include "PhaseFieldAssembler.h"
#include <iostream>
#include <algorithm>
#include <array>

PhaseFieldAssembler::PhaseFieldAssembler() {
}

PhaseFieldDOFMapping PhaseFieldAssembler::compute_phasefield_dof_mapping(const particles_t& p) const {
    idx_t num_nodes = p.grid.num_global_nodes();
    PhaseFieldDOFMapping dof_map;
    dof_map.pivot.assign(num_nodes, 0);

    idx_t ndofs = 0;
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        auto icell = p.grid[p.ptcl_to_grd[ip]];
        for (int inode = 0; inode < 4; ++inode) {
            idx_t gnode = icell.gt(inode);
            if (dof_map.pivot[gnode] == 0) {
                dof_map.pivot[gnode] = ++ndofs;
            }
        }
    }

    dof_map.ndofs = ndofs;
    dof_map.total_size = ndofs;
    return dof_map;
}

Eigen::VectorXd PhaseFieldAssembler::map_gridvar_to_dof_vec(
    const std::map<std::string, std::vector<double>>& grid_vars,
    std::string var_name,
    const PhaseFieldDOFMapping& dof_map) const {

    const auto& var_grid = grid_vars.at(var_name);
    Eigen::VectorXd var_dof(dof_map.total_size);
    var_dof.setZero();

    for (idx_t inode = 0; inode < var_grid.size(); ++inode) {
        idx_t pivot_val = dof_map.pivot[inode];
        if (pivot_val > 0) {
            var_dof[pivot_val - 1] = var_grid[inode];
        }
    }

    return var_dof;
}

void PhaseFieldAssembler::map_dof_vec_to_gridvar(
    const Eigen::VectorXd& var_dof,
    std::map<std::string, std::vector<double>>& grid_vars,
    std::string var_name,
    const PhaseFieldDOFMapping& dof_map) const {

    auto& var_grid = grid_vars[var_name];

    for (idx_t inode = 0; inode < var_grid.size(); ++inode) {
        idx_t pivot_val = dof_map.pivot[inode];
        if (pivot_val > 0) {
            var_grid[inode] = var_dof[pivot_val - 1];
        } else {
            var_grid[inode] = 0.0;
        }
    }
}

Eigen::SparseMatrix<double> PhaseFieldAssembler::assemble_matrix(
    const particles_t& p,
    const std::map<std::string, std::vector<double>>& grid_vars,
    const PhaseFieldDOFMapping& dof_map,
    const ParticleHistoryState* history_state,
    double diag_reg,
    bool threshold
){

    const auto& V_p = p.dprops.at("V_p");
    const auto& ell0_p = p.dprops.at("ell0_p");
    const auto& k_p = p.dprops.at("k_p");
    const auto& H_I = history_state ? history_state->h_I : p.dprops.at("H_I_p");
    const auto& H_II = history_state ? history_state->h_II : p.dprops.at("H_II_p");
    const auto& Gc_p = p.dprops.at("Gc_p");
    const auto& Gc_II_p = p.dprops.at("Gc_II_p");
    const std::vector<double>* sigmac_p = threshold ? &p.dprops.at("sigmac_p") : nullptr;
    const std::vector<double>* zeta_p = threshold ? &p.dprops.at("zeta_p") : nullptr;
    const std::vector<double>* Young_p = threshold ? &p.dprops.at("Young_p") : nullptr;

    // Particles in a cell share the same 16 entries: sum them per cell, emit triplets once
    const idx_t num_cells = p.grid.num_rows() * p.grid.num_cols();
    std::vector<std::array<double, 16>> K_cell(num_cells);
    std::vector<char> cell_used(num_cells, 0);

    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        const double l0 = ell0_p[ip];
        double F_p;
        if (threshold) {
            const double sc = (*sigmac_p)[ip];
            const double psi_c = sc * sc / (2.0 * (*Young_p)[ip]);
            F_p = 1.0 + (*zeta_p)[ip] * std::max(0.0, (H_I[ip] + H_II[ip]) / psi_c - 1.0);
        } else {
            F_p = 4.0 * l0 * (1.0 - k_p[ip]) * (H_I[ip] / Gc_p[ip] + H_II[ip] / Gc_II_p[ip]) + 1.0;
        }
        const double grad_coef = 4.0 * l0 * l0;

        const idx_t c = p.ptcl_to_grd[ip];
        const auto icell = p.grid[c];
        double N[4], dNdx[4], dNdy[4];
        for (int i = 0; i < 4; ++i) {
            N[i] = icell.shp(p.x[ip], p.y[ip], i);
            dNdx[i] = icell.shg(p.x[ip], p.y[ip], 0, i);
            dNdy[i] = icell.shg(p.x[ip], p.y[ip], 1, i);
        }

        auto& Ke = K_cell[c];
        cell_used[c] = 1;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                Ke[4 * i + j] += (F_p * N[i] * N[j]
                                  + grad_coef * (dNdx[i] * dNdx[j] + dNdy[i] * dNdy[j])) * V_p[ip];
            }
        }
    }

    std::vector<Eigen::Triplet<double>> mat_triplets;
    mat_triplets.reserve(16 * num_cells + (diag_reg != 0.0 ? dof_map.total_size : 0));
    for (idx_t c = 0; c < num_cells; ++c) {
        if (!cell_used[c]) continue;
        const auto icell = p.grid[c];
        for (int i = 0; i < 4; ++i) {
            const idx_t row_dof = dof_map.pivot[icell.gt(i)];
            if (row_dof <= 0) continue;
            for (int j = 0; j < 4; ++j) {
                const idx_t col_dof = dof_map.pivot[icell.gt(j)];
                const double k_IJ = K_cell[c][4 * i + j];
                if (col_dof > 0 && std::abs(k_IJ) > matrix_entry_drop_tol_) {
                    mat_triplets.emplace_back(row_dof - 1, col_dof - 1, k_IJ);
                }
            }
        }
    }

    // Tikhonov regularization on every diagonal entry (same pattern as elasticity assembler)
    if (diag_reg != 0.0) {
        for (idx_t i = 0; i < dof_map.total_size; ++i)
            mat_triplets.emplace_back(i, i, diag_reg);
    }

     // Create sparse matrix
    Eigen::SparseMatrix<double> K(dof_map.total_size, dof_map.total_size);
    K.setFromTriplets(mat_triplets.begin(), mat_triplets.end());

    // Check for zero diagonal entries and set them to identity
    for (idx_t i = 0; i < dof_map.total_size; ++i) {
        if (std::abs(K.coeff(i, i)) < zero_diagonal_tol_) {
            K.coeffRef(i, i) = 1.0;
        }
    }
    
    return K;
}



