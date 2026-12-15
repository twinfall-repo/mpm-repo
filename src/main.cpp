#include <tuple>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <unordered_set>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <json.hpp>
#include <particles.h>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "mpm_data.h"
#include "ElasticityAssembler.h"
#include "Aggregation.h"
#include "LinearSolver.h"
#include "PhaseFieldAssembler.h"
#include "PhaseFieldJacobi.h"
#include "utils.h"
#include "RunConfig.h"

using idx_t = quadgrid_t<std::vector<double>>::idx_t;

extern "C" void openblas_set_num_threads(int num_threads);

int main(int argc, char** argv) {

    // CHOLMOD's supernodes are small in 2D: threaded BLAS is slower and its timing erratic
    openblas_set_num_threads(1);

    using clock = std::chrono::steady_clock;
    using sec = std::chrono::duration<double>;

    const char* BOLD = "\033[1m";
    const char* RESET = "\033[0m";

    /*==================================
                RUN CONFIGURATION
    ====================================*/
    // Config-file / restart-checkpoint resolution and creation of the per-run
    // RUN_<timestamp>/ output folder all happen in resolve_run_settings() (see RunConfig.h).
    RunConfig settings;
    try {
        settings = resolve_run_settings(argc, argv);
    } catch (const std::exception&) {
        return 1;   // resolve_run_settings already reported the specific error
    }

    
    /*=================================================
            STEP 1: DATA LOADING and INITIALIZATION
    ===================================================*/
    // 1a) Load JSON file (plain or gzip)
    nlohmann::json jfile;
    try {
        jfile = nlohmann::json::parse(read_input_file(settings.data_file));
    } catch (const std::exception& e) {
        std::cerr << "ERROR: could not read input file " << settings.data_file << "\n  "
                  << e.what() << "\n";
        return 1;
    }
    // A checkpoint records the step it was saved at: catch a renamed or mismatched file
    if (settings.start_step > 0 && jfile.contains("saved_step")
        && jfile["saved_step"].get<int>() != settings.start_step) {
        std::cerr << "ERROR: start_step = " << settings.start_step << " but "
                  << settings.data_file << " was saved at step "
                  << jfile["saved_step"].get<int>() << "\n";
        return 1;
    }

    // 1b) Initialize grid from JSON
    quadgrid_t<std::vector<double>> grid(jfile["grid_properties"]);

    // 1c) Pass JSON to particles_t constructor
    particles_t ptcls(jfile, grid);
    // 1c.1) Optional override of the phase-field residual stiffness k_p (no-op when 0).
    apply_k_p_override(ptcls, settings.k_p_override);
    // 1c.2) Deformation gradient F and reference volume V0 (V = det F * V0, explicit dynamics).
    // Created when the input file does not carry them (fresh run): F = I, V0 = initial V_p.
    // A restart checkpoint saves all dprops, so on restart they are read back instead.
    if (ptcls.dprops.find("F_xx_p") == ptcls.dprops.end()) {
        ptcls.dprops["F_xx_p"].assign(ptcls.num_particles, 1.0);
        ptcls.dprops["F_xy_p"].assign(ptcls.num_particles, 0.0);
        ptcls.dprops["F_yx_p"].assign(ptcls.num_particles, 0.0);
        ptcls.dprops["F_yy_p"].assign(ptcls.num_particles, 1.0);
    }
    if (ptcls.dprops.find("V0_p") == ptcls.dprops.end()) {
        ptcls.dprops["V0_p"] = ptcls.dprops.at("V_p");
    }
    // Mixed-mode fields missing from older inputs: single-Gc model, existing H taken as mode I
    if (ptcls.dprops.find("H_I_p") == ptcls.dprops.end()) {
        ptcls.dprops["H_I_p"] = ptcls.dprops.at("H_p");
        ptcls.dprops["H_II_p"].assign(ptcls.num_particles, 0.0);
    }
    if (ptcls.dprops.find("Gc_II_p") == ptcls.dprops.end()) {
        ptcls.dprops["Gc_II_p"] = ptcls.dprops.at("Gc_p");
    }
    if (settings.pf_driver == PhaseFieldDriver::TensileStressThreshold) {
        for (const std::string name : {"sigmac_p", "zeta_p"}) {
            const auto it = ptcls.dprops.find(name);
            if (it == ptcls.dprops.end())
                throw std::runtime_error("pf_driver = \"tensile_stress_threshold\" needs " + name + " in the data file");
            for (double v : it->second)
                if (!(v > 0.0)) throw std::runtime_error(name + " must be > 0 on every particle");
        }
    }
    // 1c.3) Water pressure: flag of the initial crack (seed of the wet region) and force fields
    if (settings.water_pressure) {
        const idx_t n_crack0 = ensure_initial_crack_flag(ptcls);
        std::cout << "Water pressure: " << n_crack0 << " particles flagged as initial crack (crack0_p)\n";
        if (n_crack0 == 0) {
            std::cerr << "ERROR: water_pressure = true but no particle has crack0_p = 1 (H_p > 0)\n";
            return 1;
        }
        ptcls.dprops["f_w_x_p"].assign(ptcls.num_particles, 0.0);
        ptcls.dprops["f_w_y_p"].assign(ptcls.num_particles, 0.0);
        ptcls.dprops["p_w_p"].assign(ptcls.num_particles, 0.0);
    }


    // 1d) Load grid variables and node information (boundary conditions)
    std::map<std::string, std::vector<double>> grid_vars=
    jfile["grid_vars"].get<std::map<std::string, std::vector<double>>>();

    std::map<std::string, std::vector<int>> bc_info=
    jfile["node_info"].get<std::map<std::string, std::vector<int>>>();

    // Optional double-valued node_info (prescribed Dirichlet values)
    std::map<std::string, std::vector<double>> bc_info_val;
    if (jfile.contains("node_info_val")) {
        bc_info_val = jfile["node_info_val"].get<std::map<std::string, std::vector<double>>>();
    }

    // 1d.1) Jacobi phase-field solver: the nodal c is kept from step to step
    const bool pf_jacobi = settings.phasefield_solver == PhaseFieldSolver::Jacobi;
    if (pf_jacobi)
        init_jacobi_phase_field(grid_vars, ptcls.grid.num_global_nodes(), settings.start_step > 0);

    // 1e) Export initial conditions to paraview (time = start_step)
    export_state(ptcls, grid_vars, settings, settings.start_step);

    //  1f) create instance of assemblers and linear solver
    ElasticityAssembler EL_assembler;
    PhaseFieldAssembler PF_assembler;
    LinearSolver linear_solver;

    Eigen::VectorXd F_ext;

    TimingBreakdown cumulative_timing;
    int completed_steps = 0;
    
    // Initialize accumulated load path values (depends if this is a restart or a fresh run)
    double F_load_top_accumulated_x =
        (settings.start_step > 0 && jfile.contains("F_load_top_accumulated_x"))
        ? jfile["F_load_top_accumulated_x"].get<double>() : 0.0;
    double F_load_top_accumulated_y =
        (settings.start_step > 0 && jfile.contains("F_load_top_accumulated_y"))
        ? jfile["F_load_top_accumulated_y"].get<double>() : 0.0;
    // Work of the external forces (transient only), carried through restarts
    double W_ext = settings.start_step > 0 ? jfile.value("W_ext", 0.0) : 0.0;

    // Only grid_properties is needed after setup: release the rest of the parsed input
    const nlohmann::json grid_properties = jfile["grid_properties"];
    jfile = nullptr;

    //  CSV logs, opened only where they get data: the residuals and the equilibrium defect are
    //  of the quasi-static solver; writes to a stream left closed are no-ops.
    std::ofstream res_el_out, res_ph_out, eq_defect_out;
    if (!settings.is_transient) {
        res_el_out = open_csv_log(settings.output_dir + "residuals_elasticity.csv",
                                  "step,ext_it,int_it,res_norm");
        eq_defect_out = open_csv_log(settings.output_dir + "equilibrium_defect.csv",
                                     "step,load_factor_prev,defect_norm,f_ext_norm,defect_rel");
        if (settings.is_phase_field)
            res_ph_out = open_csv_log(settings.output_dir + "residuals_phasefield.csv",
                                      "step,ext_it,res_norm");
    }

    // The load path is the reaction where a displacement is imposed (weak_bc_x/y = 1): without
    // one it is zero, and it is neither computed nor written.
    const auto& weak_bc_x_p = ptcls.iprops.at("weak_bc_x");
    const auto& weak_bc_y_p = ptcls.iprops.at("weak_bc_y");
    const bool has_imposed_displacement =
        std::any_of(weak_bc_x_p.begin(), weak_bc_x_p.end(), [](auto v) { return v == 1; })
        || std::any_of(weak_bc_y_p.begin(), weak_bc_y_p.end(), [](auto v) { return v == 1; });
    if (has_imposed_displacement && settings.start_step == 0) {
        append_load_path_row(settings.output_dir, 0, 0.0);
    }

    // Nodes with a strongly prescribed, nonzero displacement increment: their internal force is
    // the reaction of the imposed displacement, logged to reaction_force.csv (only if any exist)
    std::vector<idx_t> loaded_nodes_x, loaded_nodes_y;
    for (const auto& [bc, val, out] : {std::tuple{"bc_x", "bc_x_val", &loaded_nodes_x},
                                       std::tuple{"bc_y", "bc_y_val", &loaded_nodes_y}}) {
        const auto it_bc = bc_info.find(bc);
        const auto it_val = bc_info_val.find(val);
        if (it_bc == bc_info.end() || it_val == bc_info_val.end()) continue;
        for (size_t n = 0; n < it_bc->second.size() && n < it_val->second.size(); ++n)
            if (it_bc->second[n] == 1 && it_val->second[n] != 0.0) out->push_back(static_cast<idx_t>(n));
    }
    const bool log_reaction = !loaded_nodes_x.empty() || !loaded_nodes_y.empty();

    /*========================================
                STEP 2: TIME LOOP
    ========================================*/
    for (int time_it = 0; time_it < settings.n_time_it; ++time_it) {
        const int current_step = settings.start_step + time_it + 1;
        const auto t_step_start = clock::now();
        TimingBreakdown step_timing;

        // Particles whose updated position would fall outside the grid. They are frozen
        // for this step: the stepper is not applied and their state is not committed.
        std::vector<char> particle_out_of_grid(ptcls.num_particles, 0);

        auto add_timing = [&](const std::string& label, const clock::time_point& t0) {
            step_timing.add(label, sec(clock::now() - t0).count());
        };

        std::cout << "\n";
        std::cout << BOLD << "===== TIME ITERATION " << (time_it + 1) << "/" << settings.n_time_it
                  << " (global step " << current_step << ") =====" << RESET << "\n\n";

        // 2a) Create particle <-> grid connectivity
        const auto t_mesh_start = clock::now();
        ptcls.init_particle_mesh ();
        add_timing("mesh_connectivity", t_mesh_start);
        idx_t num_nodes = ptcls.grid.num_global_nodes();

        // 2b) compute B-matrices for all particles
        const auto t_bmats_start = clock::now();
        auto particle_Bmatrices = EL_assembler.compute_B_matrices(ptcls);
        add_timing("B_matrix_precompute", t_bmats_start);

        // 2b.1) Nodal support volume, needed by the DOF mapping below to screen out nodes that
        // hold almost no material. 
        const std::vector<double> nodal_volume = compute_nodal_volume(ptcls, num_nodes);
        const double min_nodal_volume =
            settings.min_nodal_volume_frac * ptcls.grid.hx() * ptcls.grid.hy();

        // 2c) Compute DOF mapping for elasticity [active_x, active_y, dirichlet_x, dirichlet_y].
        // With aggregation every touched node keeps its DOFs (full layout) and the weak ones
        // are extended through T instead of being pinned.
        const bool aggregate = settings.aggregate_weak_nodes && !settings.is_transient;
        const auto t_dof_el_start = clock::now();
        // Prescribed increments of this step; checkpoints keep the unscaled bc_info_val
        const double bc_factor = bc_increment_factor(current_step, settings.bc_increment_schedule);
        std::map<std::string, std::vector<double>> bc_info_val_scaled;
        if (bc_factor != 1.0) {
            bc_info_val_scaled = bc_info_val;
            for (auto& [name, vals] : bc_info_val_scaled)
                for (double& v : vals) v *= bc_factor;
        }
        const auto& bc_info_val_step = bc_factor != 1.0 ? bc_info_val_scaled : bc_info_val;
        auto EL_dof_map = EL_assembler.compute_elasticity_dof_mapping(
            ptcls, bc_info, bc_info_val_step, nodal_volume, aggregate ? 0.0 : min_nodal_volume);
        WeakNodeAggregation aggregation;
        if (aggregate) {
            aggregation = build_weak_node_aggregation(ptcls, EL_dof_map, nodal_volume, min_nodal_volume);
        }
        add_timing("dof_mapping_elasticity", t_dof_el_start);
        idx_t EL_system_size = EL_dof_map.total_size;

        // 2d) Compute DOF mapping for phase field [active]
        const auto t_dof_pf_start = clock::now();
        auto PF_dof_map = PF_assembler.compute_phasefield_dof_mapping(ptcls);
        add_timing("dof_mapping_phasefield", t_dof_pf_start);

        // 2f) clean grid variables
        for (auto& [name, values] : grid_vars) {
            if (pf_jacobi && name == "ph_field_g") continue;   // initial guess of the sweeps
            std::fill(values.begin(), values.end(), 0.0);
        }

        // 2g) publish the nodal volume computed at 2b.1 for diagnostic export (the particle
        // positions have not moved since, so it is the same field)
        grid_vars["V_I_g"] = nodal_volume;

        const double body_force_factor = gravity_load_factor(current_step, settings.gravity_ramp_steps);
        if (settings.gravity_ramp_steps > 0) {
            std::cout << "  Gravity load factor: " << std::fixed << std::setprecision(4)
                      << body_force_factor << std::defaultfloat << "\n";
        }

        // 2h) External force at the start of the step: previous load factor, current particle
        // positions. Same configuration as F_int_0, so their difference is the true equilibrium
        // defect of the committed state.
        const double load_factor_prev = current_step > 1
            ? gravity_load_factor(current_step - 1, settings.gravity_ramp_steps) : 0.0;
        Eigen::VectorXd F_ext_0 = Eigen::VectorXd::Zero(EL_system_size);
        if (!settings.is_transient && current_step > 1) {
            F_ext_0 = EL_assembler.assemble_global_force_vector(ptcls, grid_vars, EL_dof_map,
                                                                load_factor_prev);
            for (const char* g : {"f_ext_x_g", "f_ext_y_g"})   // p2g accumulates
                std::fill(grid_vars[g].begin(), grid_vars[g].end(), 0.0);
        }

        // External force for the current step
        F_ext =EL_assembler.assemble_global_force_vector(ptcls, grid_vars, EL_dof_map,
                                                          body_force_factor);
        // increment of external forces  -  non zero only in the degrees of freedom
        Eigen::VectorXd DF_ext = F_ext - F_ext_0;
        DF_ext.segment(EL_dof_map.ndofs.x + EL_dof_map.ndofs.y, EL_dof_map.ndir.x + EL_dof_map.ndir.y).setZero();

        Eigen::VectorXd res_u = DF_ext; // initialize residual with external force increment (will be updated with internal forces in the loop)
     
        /*=========================================================
                STEP 3: EXTERNAL LOOP: fixed point for phase field
          ==========================================================*/

        int max_ext_it = settings.is_phase_field ? settings.n_ext_it : 1;
        Eigen::SparseMatrix<double> K_ph;
        Eigen::VectorXd c;
        Eigen::VectorXd F_ph;

        if (settings.is_phase_field && !pf_jacobi) {
            const auto t_pf_assembly_start = clock::now();
            // 3a) Assemble phase field right-hand side vector 
            ptcls.p2g(grid_vars, {"V_p"}, {"f_ph_g"});
            F_ph = PF_assembler.map_gridvar_to_dof_vec(grid_vars, "f_ph_g", PF_dof_map);

            // 3b) Assemble phase field stiffness matrix
            K_ph = PF_assembler.assemble_matrix(ptcls, grid_vars, PF_dof_map, nullptr, settings.phasefield_diag_reg,
                                                   settings.pf_driver == PhaseFieldDriver::TensileStressThreshold);
            add_timing("phasefield_initial_assembly", t_pf_assembly_start);

        }

        // Save committed stress from previous step and compute internal forces at the beginning of the time step
        ParticleStressState committed_stress_state(ptcls.num_particles);
        committed_stress_state.sxx = ptcls.dprops.at("sigma_xx_p");
        committed_stress_state.syy = ptcls.dprops.at("sigma_yy_p");
        committed_stress_state.sxy = ptcls.dprops.at("sigma_xy_p");
        Eigen::VectorXd F_int_0(EL_system_size);
        F_int_0 = EL_assembler.compute_internal_forces(ptcls, committed_stress_state, particle_Bmatrices, grid_vars, EL_dof_map);

        if (!settings.is_transient) {
            // Equilibrium defect carried into this step: r_inc = r_tot - (F_ext_0 - F_int_0)
            const idx_t n_free_el = EL_dof_map.ndofs.x + EL_dof_map.ndofs.y;
            const double defect = (F_ext_0 - F_int_0).head(n_free_el).norm();
            const double f_norm = F_ext.head(n_free_el).norm();
            const double rel = f_norm > 0.0 ? defect / f_norm : std::numeric_limits<double>::quiet_NaN();
            std::cout << "  Equilibrium defect carried into the step: " << std::scientific
                      << std::setprecision(3) << defect;
            if (f_norm > 0.0) std::cout << " (" << rel << " of |F_ext|)";
            std::cout << std::defaultfloat << "\n";
            eq_defect_out << current_step << "," << load_factor_prev << "," << std::scientific
                          << std::setprecision(10) << defect << "," << f_norm << "," << rel << "\n";
            eq_defect_out.flush();
        }

        const auto t_ext_loop_start = clock::now();
        if (!settings.is_transient) {
            // implicit quasi-static: staggered algorithm
            // Elasticity state of the step, kept across external iterations: from the second one on,
            // the internal loop starts from the previous Du (warm start) instead of Du = 0
            Eigen::VectorXd Du = Eigen::VectorXd::Zero(EL_system_size);
            ParticleStrainState strain_state(ptcls.num_particles);
            ParticleStressState stress_state(ptcls.num_particles);
            std::vector<Eigen::Matrix3d> D_matrices;
            bool el_warm = false;
            for (int ext_it = 0; ext_it < max_ext_it; ++ext_it) {
                std::cout << BOLD << "  --- EXTERNAL ITERATION " << (ext_it + 1) << "/" << max_ext_it << " ---" << RESET << "\n\n";
                ParticleHistoryState history_state(ptcls.num_particles);

                if (settings.is_phase_field) {                
                    // 3c) Solve linear system K_ph * c = f_ph
                    const auto t_pf_solve_start = clock::now();
                    c = linear_solver.solve(K_ph, K_ph, F_ph,"Phase Field Problem", current_step, settings.output_dir);
                    add_timing("phasefield_linear_solve", t_pf_solve_start);

                    std::cout << "    Phase field solution: min(c) = " << c.minCoeff() << ", max(c) = " << c.maxCoeff() << "\n";

                    PF_assembler.map_dof_vec_to_gridvar(c, grid_vars, "ph_field_g", PF_dof_map);
                    
                    // 3d) Map phase field from grid to particles
                    ptcls.dprops.at("ph_field_p").assign(ptcls.num_particles, 0.0);
                    ptcls.g2p(grid_vars, {"ph_field_g"}, {"ph_field_p"});

                } else {  
                    // Set phase field to 1.0 for all particles (no damage)
                    ptcls.dprops["ph_field_p"] = std::vector<double>(ptcls.num_particles, 1.0);
                }
            
                
                /*=========================================================
                    STEP 4: INTERNAL LOOP: fixed point for elasticity
                ==========================================================*/
                const bool warm = el_warm;
                if (settings.is_elasticity) {
                    if (!warm) {
                        // 4a) Du = 0 and residual = load increment
                        Du.setZero();
                        res_u = DF_ext;
                        // Set prescribed Dirichlet increment in res_u from the start
                        idx_t dir_start_x = EL_dof_map.ndofs.x + EL_dof_map.ndofs.y;
                        for (idx_t k = 0; k < EL_dof_map.ndir.x; ++k)
                            res_u[dir_start_x + k] = EL_dof_map.prescribed_x[k];
                        idx_t dir_start_y = dir_start_x + EL_dof_map.ndir.x;
                        for (idx_t k = 0; k < EL_dof_map.ndir.y; ++k)
                            res_u[dir_start_y + k] = EL_dof_map.prescribed_y[k];
                    } else {
                        // 4a') Warm start: residual of the previous Du with the new phase field.
                        // The Dirichlet increment was imposed by the first external iteration.
                        EL_assembler.compute_constitutive_matrices(ptcls, &strain_state, settings.is_plane_stress, D_matrices);
                        EL_assembler.compute_stress(ptcls, strain_state, D_matrices, stress_state);
                        const auto F_int_w = EL_assembler.compute_internal_forces(ptcls, stress_state, particle_Bmatrices, grid_vars, EL_dof_map);
                        res_u = (F_ext - F_ext_0) - (F_int_w - F_int_0);
                        res_u.segment(EL_dof_map.ndofs.x + EL_dof_map.ndofs.y, EL_dof_map.ndir.x + EL_dof_map.ndir.y).setZero();
                    }
                    el_warm = true;

                    // assemble penalty terms for weak Dirichlet boundary conditions and add to residual
                    auto [F_ext_penalty, F_int_penalty, K_penalty, K_penalty_fc] =
                        EL_assembler.assemble_penalty_terms(ptcls, Du, EL_dof_map, current_step);
                    res_u += (F_ext_penalty - F_int_penalty);

                    for (int int_it = 0; int_it < settings.n_int_it; ++int_it) {
                        std::cout << BOLD << "    > INTERNAL ITERATION " << (int_it + 1) << "/" << settings.n_int_it << RESET << "\n";
                        const auto t_inner_start = clock::now();

                        // 4b) compute constitutive matrices for all particles
                        const ParticleStrainState* constitutive_strain = (int_it == 0 && !warm) ? nullptr : &strain_state;
                        const auto t_constitutive_start = clock::now();
                        EL_assembler.compute_constitutive_matrices(ptcls, constitutive_strain, settings.is_plane_stress, D_matrices);
                        add_timing("elasticity_constitutive", t_constitutive_start);
                        
                        // 4c) Assemble stiffness matrix
                        const auto t_k_start = clock::now();
                        auto [K_el, K_fc] = EL_assembler.assemble_global_stiffness_matrix(ptcls, particle_Bmatrices, D_matrices, EL_dof_map, settings.elasticity_diag_reg);
                        add_timing("elasticity_stiffness_assembly", t_k_start);
                        
                        K_el += K_penalty;

                        // Known Dirichlet increments (the Dirichlet slots of res_u): move their
                        // coupling to the free equations to the right-hand side
                        {
                            const idx_t n_free = EL_dof_map.ndofs.x + EL_dof_map.ndofs.y;
                            const idx_t n_dir  = EL_dof_map.ndir.x + EL_dof_map.ndir.y;
                            if (res_u.segment(n_free, n_dir).squaredNorm() > 0.0) {
                                Eigen::VectorXd du_D = Eigen::VectorXd::Zero(EL_system_size);
                                du_D.segment(n_free, n_dir) = res_u.segment(n_free, n_dir);
                                res_u -= K_fc * du_D;
                                res_u -= K_penalty_fc * du_D;
                            }
                        }

                        // 4d) Solve linear system K * du = res_u
                        const auto t_el_solve_start = clock::now();
                        Eigen::VectorXd du;
                        if (aggregate) {
                            // Galerkin on V_agg: T^T K T du_red = T^T r, du = T du_red
                            const auto& T = aggregation.T;
                            const Eigen::SparseMatrix<double> K_red = T.transpose() * (K_el * T);
                            const Eigen::VectorXd res_red = T.transpose() * res_u;
                            if (settings.track_conditioning) {
                                linear_solver.request_conditioning_estimate(aggregation.n_free_red);
                            }
                            du = T * linear_solver.solve(K_red, K_penalty, res_red, "Elasticity Problem", current_step, settings.output_dir);
                        } else {
                            if (settings.track_conditioning) {
                                linear_solver.request_conditioning_estimate(EL_dof_map.ndofs.x + EL_dof_map.ndofs.y);
                            }
                            du = linear_solver.solve(K_el, K_penalty, res_u,"Elasticity Problem", current_step, settings.output_dir);
                        }
                        add_timing("elasticity_linear_solve", t_el_solve_start);

                        const auto t_update_start = clock::now();

                        // 4e) Update displacement increment (Du=Du+du) and store in grid_vars
                        EL_assembler.increment_displacement(du, Du, grid_vars, EL_dof_map);

                        if (settings.track_conditioning) {
                            append_conditioning_row(settings.output_dir, current_step, ext_it, int_it,
                                                    linear_solver.last_conditioning(), EL_dof_map,
                                                    nodal_volume, grid_vars, ptcls,
                                                    aggregate ? &aggregation : nullptr);
                        }

                        // 4f) Compute strain state from displacement increment
                        EL_assembler.compute_strain(grid_vars, ptcls, particle_Bmatrices, strain_state);

                        // 4f.1) Recompute constitutive matrices with updated strain state
                        EL_assembler.compute_constitutive_matrices(ptcls, &strain_state, settings.is_plane_stress, D_matrices);

                        // 4g) Compute stress state from strain state
                        EL_assembler.compute_stress(ptcls, strain_state, D_matrices, stress_state);

                        // 4h) Compute internal force from particle stresses
                        auto F_int = EL_assembler.compute_internal_forces(ptcls, stress_state, particle_Bmatrices, grid_vars, EL_dof_map);

                        // 4i) Compute residual on degrees of freedom and map to Eigen vector
                        res_u = (F_ext - F_ext_0) - (F_int - F_int_0);
                        // Dirichlet nodes: the prescribed increment was imposed by the first solve
                        res_u.segment(EL_dof_map.ndofs.x + EL_dof_map.ndofs.y, EL_dof_map.ndir.x + EL_dof_map.ndir.y).setZero();

                        // assemble penalty terms for weak Dirichlet boundary conditions and add to residual
                        auto [f_ext_penalty, f_int_penalty, K_penalty, K_penalty_fc] =
                            EL_assembler.assemble_penalty_terms(ptcls, Du, EL_dof_map, current_step);
                        res_u += (f_ext_penalty - f_int_penalty);

                        add_timing("elasticity_state_update", t_update_start);

                    
                        // 4j) Check convergence. With aggregation the equations solved are T^T r = 0;
                        // the weak-DOF components of r are redistributed, not required to vanish.
                        const double res_el_norm = aggregate ? (aggregation.T.transpose() * res_u).norm()
                                                             : res_u.norm();

                        std::cout << "    Residual norm: "
                                << std::scientific << std::setprecision(6)
                                << res_el_norm
                                << std::defaultfloat << "\n\n";

                        res_el_out << current_step << "," << ext_it << "," << int_it << ","
                                << std::scientific << std::setprecision(10) << res_el_norm << "\n";
                        res_el_out.flush();

                        const auto t_inner_end = clock::now();
                        const double t_inner_s = sec(t_inner_end - t_inner_start).count();
                        step_timing.add("elasticity_inner_iteration_total", t_inner_s);
                        std::cout << "    Inner iteration total [s]: " << std::fixed << std::setprecision(3)
                                << t_inner_s << "\n\n";

                        if (res_el_norm < settings.tol_el) {
                            std::cout << "    Elasticity solver converged after " << int_it + 1 << " iterations!" << std::endl;
                            break;
                        }

                        if (int_it == settings.n_int_it - 1) {
                            std::cerr << "\n  ERROR: Elasticity internal loop did NOT converge after "
                                    << settings.n_int_it << " iterations at global step " << current_step
                                    << " (residual norm = " << std::scientific << std::setprecision(6)
                                    << res_el_norm << ").\n"
                                    << "  Saving emergency restart checkpoint and aborting.\n";

                            const std::string emergency_file = settings.output_dir
                                + "DATA_restart_step_" + std::to_string(current_step)
                                + "_NO_CONVERGENCE.json.gz";
                            write_restart_checkpoint(emergency_file,
                                                    ptcls,
                                                    grid_vars,
                                                    bc_info,
                                                    bc_info_val,
                                                    grid_properties,
                                                    current_step,
                                                    F_load_top_accumulated_x,
                                                    F_load_top_accumulated_y);
                            std::cerr << "  Emergency restart saved to: " << emergency_file << "\n";

                            return 1;
                        }

                    }
                }
                const auto t_history_start = clock::now();
                // without phase field c = 1, so H is not updated either: it would record the
                // tensile energy of an undamaged body as if it were a damage history
                if (settings.freeze_history || !settings.is_phase_field) {
                    history_state.h = ptcls.dprops.at("H_p");
                    history_state.h_I = ptcls.dprops.at("H_I_p");
                    history_state.h_II = ptcls.dprops.at("H_II_p");
                } else {
                    EL_assembler.compute_History_Field(ptcls, strain_state, settings.is_plane_stress, history_state,
                                                       uses_tensile_stress(settings.pf_driver));
                }
                add_timing("history_field_update", t_history_start);

                Eigen::VectorXd res_ph;
                if (settings.is_phase_field) {
                    // compute the phase-field residual
                    const auto t_pf_res_start = clock::now();
                    K_ph = PF_assembler.assemble_matrix(ptcls, grid_vars, PF_dof_map, &history_state, settings.phasefield_diag_reg,
                                                   settings.pf_driver == PhaseFieldDriver::TensileStressThreshold);
                    res_ph = K_ph * c - F_ph;
                    add_timing("phasefield_residual_eval", t_pf_res_start);
                } else { 
                    res_ph = Eigen::VectorXd::Zero(PF_dof_map.total_size);
                }

                double res_ph_norm = res_ph.norm();
                std::cout << "  Phase field residual norm: "
                        << std::scientific << std::setprecision(6)
                        << res_ph_norm
                        << std::defaultfloat << std::endl;

                res_ph_out << current_step << "," << ext_it << ","
                        << std::scientific << std::setprecision(10) << res_ph_norm << "\n";
                res_ph_out.flush();
                const bool ph_converged = (res_ph_norm < settings.tol_ph);
                const bool ph_last_it   = (ext_it == max_ext_it - 1);
                if (ph_converged) {
                    std::cout << "  Phase field solver converged after " << ext_it + 1 << " iterations!" << std::endl;
                } else if (ph_last_it) {
                    std::cerr << "  WARNING: Phase field staggered loop did NOT converge after "
                            << max_ext_it << " iterations at global step " << current_step
                            << " (residual = " << std::scientific << std::setprecision(6)
                            << res_ph_norm << "). Committing state anyway.\n";
                }
                if (ph_converged || ph_last_it) {
                    // Particle displacement increment for this step. Computed here rather than
                    // after the loop because the out-of-grid check below has to run before the
                    // state is committed.
                    ptcls.dprops["Dux_p"].assign(ptcls.num_particles, 0.0);
                    ptcls.dprops["Duy_p"].assign(ptcls.num_particles, 0.0);
                    ptcls.g2p(grid_vars, {"Dux", "Duy"}, {"Dux_p", "Duy_p"});

                    // Freeze particles the stepper would push outside the grid: their position is
                    // not updated and their state is not committed below.
                    flag_particles_leaving_grid(ptcls, particle_out_of_grid, current_step);

                    // committing to dprops all the changes
                    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                                // frozen particle: keep the state committed at the previous step
                                if (particle_out_of_grid[ip]) continue;

                                if (settings.update_particle_volume) {
                                    const double d_exx = strain_state.exx[ip]  - ptcls.dprops["eps_xx_p"][ip];
                                    const double d_eyy = strain_state.eyy[ip]  - ptcls.dprops["eps_yy_p"][ip];
                                    const double d_gxy = strain_state.gxy[ip]  - ptcls.dprops["gamma_xy_p"][ip];
                                    const double update = (1+d_exx+d_eyy);
                                    ptcls.dprops["V_p"][ip] *= update;

                                    // F is not evolved here, so keep V0 consistent with the explicit
                                    // update V = det F * V0; a checkpoint then restarts with this volume
                                    const double detF = ptcls.dprops["F_xx_p"][ip] * ptcls.dprops["F_yy_p"][ip]
                                                      - ptcls.dprops["F_xy_p"][ip] * ptcls.dprops["F_yx_p"][ip];
                                    ptcls.dprops["V0_p"][ip] = ptcls.dprops["V_p"][ip] / detF;
                                }

                                ptcls.dprops["eps_xx_p"][ip] = strain_state.exx[ip];
                                ptcls.dprops["eps_yy_p"][ip] = strain_state.eyy[ip];
                                ptcls.dprops["gamma_xy_p"][ip] = strain_state.gxy[ip];

                                ptcls.dprops["sigma_xx_p"][ip] = stress_state.sxx[ip];
                                ptcls.dprops["sigma_yy_p"][ip] = stress_state.syy[ip];
                                ptcls.dprops["sigma_xy_p"][ip] = stress_state.sxy[ip];

                                ptcls.dprops["H_p"][ip] = history_state.h[ip];
                                ptcls.dprops["H_I_p"][ip] = history_state.h_I[ip];
                                ptcls.dprops["H_II_p"][ip] = history_state.h_II[ip];
                            }
                    break;
                }
            }
        } else {
            // explicit dynamic (USF): work in progress

            // compute nodal mass
            ptcls.p2g(grid_vars, {"M_p"}, {"M_g"});

            // compute nodal momentum
            EL_assembler.compute_nodal_momentum(ptcls, grid_vars);

            //compute nodal velocity from particle momentum and mass
            EL_assembler.compute_nodal_velocity(ptcls, grid_vars, bc_info);

            ParticleStrainState strain_state(ptcls.num_particles);
            ParticleStressState stress_state(ptcls.num_particles);
            std::vector<Eigen::Matrix3d> D_matrices;
            
            // displacement on the grid for USF
            const auto& vx_g = grid_vars.at("vx_g");
            const auto& vy_g = grid_vars.at("vy_g");

            std::vector<double>& Dux = grid_vars["Dux"];
            std::vector<double>& Duy = grid_vars["Duy"];

            Dux.assign(num_nodes, 0.0);
            Duy.assign(num_nodes, 0.0);

            for (idx_t i=0; i<num_nodes;++i){
                Dux[i] = settings.dt * vx_g[i];
                Duy[i] = settings.dt * vy_g[i];
            }

            EL_assembler.compute_strain(grid_vars, ptcls, particle_Bmatrices, strain_state);

            // deformation gradient from the same grid velocity v^n: F^{n+1} = (I + dt*L) F^n
            ParticleDefGradState F_state(ptcls.num_particles);
            EL_assembler.compute_deformation_gradient(ptcls, grid_vars, particle_Bmatrices, settings.dt, F_state);

            // volume V = det F * V0, updated here (before stress and internal force), so that
            // f_int uses the volume of the current configuration. The old volume is kept to
            // restore it for particles frozen later in the step.
            const std::vector<double> V_p_old = ptcls.dprops.at("V_p");
            if (settings.update_particle_volume) {
                auto& V_p = ptcls.dprops.at("V_p");
                const auto& V0_p = ptcls.dprops.at("V0_p");
                for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                    const double detF = F_state.Fxx[ip] * F_state.Fyy[ip] - F_state.Fxy[ip] * F_state.Fyx[ip];
                    V_p[ip] = detF * V0_p[ip];
                }
            }

            if (pf_jacobi) {
                // phase field by Jacobi sweeps, from the history H^{n+1} of the new strain
                const auto t_pf_solve_start = clock::now();
                ParticleHistoryState history_new(ptcls.num_particles);
                if (settings.freeze_history) {
                    history_new.h_I = ptcls.dprops.at("H_I_p");
                    history_new.h_II = ptcls.dprops.at("H_II_p");
                } else {
                    EL_assembler.compute_History_Field(ptcls, strain_state, settings.is_plane_stress, history_new,
                                                       uses_tensile_stress(settings.pf_driver));
                }
                jacobi_sweeps(ptcls, grid_vars, history_new, settings.jacobi_iterations, settings.jacobi_omega);
                ptcls.dprops.at("ph_field_p").assign(ptcls.num_particles, 0.0);
                ptcls.g2p(grid_vars, {"ph_field_g"}, {"ph_field_p"});
                add_timing("phasefield_jacobi", t_pf_solve_start);
            }
            // phase field from the committed history H^n (order A): K_ph was assembled
            // before the branch with the committed H_p, so here we only solve and map
            else if (settings.is_phase_field) {
                // Solve linear system K_ph * c = f_ph
                const auto t_pf_solve_start = clock::now();
                c = linear_solver.solve(K_ph, K_ph, F_ph,"Phase Field Problem", current_step, settings.output_dir);
                add_timing("phasefield_linear_solve", t_pf_solve_start);

                std::cout << "    Phase field solution: min(c) = " << c.minCoeff() << ", max(c) = " << c.maxCoeff() << "\n";

                PF_assembler.map_dof_vec_to_gridvar(c, grid_vars, "ph_field_g", PF_dof_map);

                // Map phase field from grid to particles (g2p accumulates, so reset first)
                ptcls.dprops.at("ph_field_p").assign(ptcls.num_particles, 0.0);
                ptcls.g2p(grid_vars, {"ph_field_g"}, {"ph_field_p"});
            } else {
                // Set phase field to 1.0 for all particles (no damage)
                ptcls.dprops["ph_field_p"] = std::vector<double>(ptcls.num_particles, 1.0);
            }

            // water pressure in the crack, from the phase field just computed: added to the
            // external nodal forces before the momentum update
            if (settings.water_pressure) {
                const auto t_water_start = clock::now();
                const WaterForceStats ws = compute_water_force(ptcls, grid_vars, particle_Bmatrices,
                                                               settings, current_step);
                auto& f_ext_x_g = grid_vars.at("f_ext_x_g");
                auto& f_ext_y_g = grid_vars.at("f_ext_y_g");
                const auto& f_w_x_g = grid_vars.at("f_w_x_g");
                const auto& f_w_y_g = grid_vars.at("f_w_y_g");
                for (idx_t i = 0; i < num_nodes; ++i) {
                    f_ext_x_g[i] += f_w_x_g[i];
                    f_ext_y_g[i] += f_w_y_g[i];
                }
                add_timing("water_force", t_water_start);

                std::ofstream w_out = open_csv_log(settings.output_dir + "water_force.csv",
                    "step,time,water_level,n_wet_nodes,n_loaded_particles,F_pos_x,F_pos_y,F_neg_x,F_neg_y");
                w_out << current_step << "," << std::scientific << std::setprecision(10)
                      << (current_step - settings.start_step) * settings.dt << ","
                      << ws.water_level << "," << ws.n_wet_nodes << "," << ws.n_loaded_particles << ","
                      << ws.F_pos_x << "," << ws.F_pos_y << "," << ws.F_neg_x << "," << ws.F_neg_y << "\n";
                std::cout << "  Water: level = " << std::fixed << std::setprecision(3) << ws.water_level
                          << ", wet nodes = " << ws.n_wet_nodes
                          << ", loaded particles = " << ws.n_loaded_particles
                          << ", F(+x side) = " << std::scientific << std::setprecision(4) << ws.F_pos_x
                          << ", F(-x side) = " << ws.F_neg_x << std::defaultfloat << "\n";
            }

            EL_assembler.compute_constitutive_matrices(ptcls, &strain_state, settings.is_plane_stress, D_matrices);
            EL_assembler.compute_stress(ptcls, strain_state, D_matrices, stress_state);

            ParticleHistoryState history_state(ptcls.num_particles);
            if (settings.freeze_history || !settings.is_phase_field) {
                history_state.h = ptcls.dprops.at("H_p");
                history_state.h_I = ptcls.dprops.at("H_I_p");
                history_state.h_II = ptcls.dprops.at("H_II_p");
            } else {
                EL_assembler.compute_History_Field(ptcls, strain_state, settings.is_plane_stress, history_state,
                                                   uses_tensile_stress(settings.pf_driver));
            }

            // compute internal forces from particle stresses
            EL_assembler.compute_internal_forces(ptcls, stress_state, particle_Bmatrices, grid_vars, EL_dof_map);
            
            //update momentum on the grid
            EL_assembler.update_nodal_momentum(grid_vars, settings.dt);

            // get nodal velocity from updated momentum and mass
            auto const vx_g_old = grid_vars.at("vx_g");
            auto const vy_g_old = grid_vars.at("vy_g");
            EL_assembler.compute_nodal_velocity(ptcls, grid_vars, bc_info);

            // nodal displacement update
            Dux.assign(num_nodes, 0.0);
            Duy.assign(num_nodes, 0.0);
            for (idx_t i=0; i<num_nodes;++i){
                Dux[i] = settings.dt * vx_g[i];
                Duy[i] = settings.dt * vy_g[i];
            }

            ptcls.dprops["Dux_p"].assign(ptcls.num_particles, 0.0);
            ptcls.dprops["Duy_p"].assign(ptcls.num_particles, 0.0);
            ptcls.g2p(grid_vars, {"Dux", "Duy"}, {"Dux_p", "Duy_p"});

            // Freeze particles the stepper would push outside the grid
            flag_particles_leaving_grid(ptcls, particle_out_of_grid, current_step);

            //FLIP + PIC update of particle velocity
            EL_assembler.update_particle_velocity(ptcls, grid_vars, vx_g_old, vy_g_old, settings.flip_weight);

            // Frozen particles do not move, so they get zero velocity: keeping v^n would push
            // them against the grid edge again (and re-inject their momentum) at every step
            {
                auto& vx_p = ptcls.dprops.at("vx_p");
                auto& vy_p = ptcls.dprops.at("vy_p");
                for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                    if (particle_out_of_grid[ip]) {
                        vx_p[ip] = 0.0;
                        vy_p[ip] = 0.0;
                    }
                }
            }

            // committing to dprops the new strain, stress, history and deformation gradient
            // (velocity and volume are already updated in place). Frozen particles keep the state
            // committed at the previous step, so their volume is restored.
            {
                auto& V_p        = ptcls.dprops.at("V_p");
                auto& Fxx_p      = ptcls.dprops.at("F_xx_p");
                auto& Fxy_p      = ptcls.dprops.at("F_xy_p");
                auto& Fyx_p      = ptcls.dprops.at("F_yx_p");
                auto& Fyy_p      = ptcls.dprops.at("F_yy_p");
                auto& eps_xx_p   = ptcls.dprops.at("eps_xx_p");
                auto& eps_yy_p   = ptcls.dprops.at("eps_yy_p");
                auto& gamma_xy_p = ptcls.dprops.at("gamma_xy_p");
                auto& sigma_xx_p = ptcls.dprops.at("sigma_xx_p");
                auto& sigma_yy_p = ptcls.dprops.at("sigma_yy_p");
                auto& sigma_xy_p = ptcls.dprops.at("sigma_xy_p");
                auto& H_p        = ptcls.dprops.at("H_p");
                auto& H_I_p      = ptcls.dprops.at("H_I_p");
                auto& H_II_p     = ptcls.dprops.at("H_II_p");

                for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                    if (particle_out_of_grid[ip]) {
                        V_p[ip] = V_p_old[ip];
                        continue;
                    }

                    Fxx_p[ip] = F_state.Fxx[ip];
                    Fxy_p[ip] = F_state.Fxy[ip];
                    Fyx_p[ip] = F_state.Fyx[ip];
                    Fyy_p[ip] = F_state.Fyy[ip];

                    eps_xx_p[ip]   = strain_state.exx[ip];
                    eps_yy_p[ip]   = strain_state.eyy[ip];
                    gamma_xy_p[ip] = strain_state.gxy[ip];

                    sigma_xx_p[ip] = stress_state.sxx[ip];
                    sigma_yy_p[ip] = stress_state.syy[ip];
                    sigma_xy_p[ip] = stress_state.sxy[ip];

                    H_p[ip] = history_state.h[ip];
                    H_I_p[ip] = history_state.h_I[ip];
                    H_II_p[ip] = history_state.h_II[ip];
                }
            }

            // kinetic energy and largest particle velocity, to monitor equilibrium / dynamics
            {
                const auto& M_p  = ptcls.dprops.at("M_p");
                const auto& vx_p = ptcls.dprops.at("vx_p");
                const auto& vy_p = ptcls.dprops.at("vy_p");
                double E_kin = 0.0;
                double v2_max = 0.0;
                idx_t ip_max = 0;
                for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                    const double v2 = vx_p[ip] * vx_p[ip] + vy_p[ip] * vy_p[ip];
                    E_kin += 0.5 * M_p[ip] * v2;
                    if (v2 > v2_max) { v2_max = v2; ip_max = ip; }
                }
                std::ofstream ke_out = open_csv_log(settings.output_dir + "kinetic_energy.csv",
                                                    "step,time,E_kin,v_max,x_vmax,y_vmax");
                ke_out << current_step << ","
                       << std::scientific << std::setprecision(10)
                       << (current_step - settings.start_step) * settings.dt << ","
                       << E_kin << "," << std::sqrt(v2_max) << ","
                       << ptcls.x[ip_max] << "," << ptcls.y[ip_max] << "\n";
                std::cout << "  E_kin = " << std::scientific << std::setprecision(6) << E_kin
                          << ", v_max = " << std::sqrt(v2_max) << std::defaultfloat << "\n";

                // energy balance; E_bal keeps the energies of the initial state, read its change
                W_ext += external_work_increment(grid_vars, vx_g_old, vy_g_old, settings.dt);
                const InternalEnergies e = compute_internal_energies(
                    ptcls, grid_vars, particle_Bmatrices, settings.is_phase_field);
                std::ofstream en_out = open_csv_log(settings.output_dir + "energies.csv",
                                                    "step,time,E_kin,E_el,E_frac,W_ext,E_bal");
                en_out << current_step << "," << std::scientific << std::setprecision(10)
                       << (current_step - settings.start_step) * settings.dt << ","
                       << E_kin << "," << e.elastic << "," << e.fracture << "," << W_ext << ","
                       << E_kin + e.elastic + e.fracture - W_ext << "\n";
            }
        }
        add_timing("external_loop_total", t_ext_loop_start);
        linear_solver.release_factorizations();

        // Grid to particles: displacement at particles
        const auto t_g2p_du_start = clock::now();
        // 2026-10-21: fit the new quadgrid (thrust) behavior, where g2p overwrites the particle
        // value instead of accumulating (+=). Keep the total displacement and add the increment.
        const auto ux_p_old = ptcls.dprops.at("ux_p");
        const auto uy_p_old = ptcls.dprops.at("uy_p");
        ptcls.g2p(grid_vars, {"Dux", "Duy"}, {"ux_p", "uy_p"});
        for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
            ptcls.dprops.at("ux_p")[ip] += ux_p_old[ip];
            ptcls.dprops.at("uy_p")[ip] += uy_p_old[ip];
        }
        // Dux_p / Duy_p were already filled before the state commit, for the out-of-grid check
        add_timing("g2p_displacement", t_g2p_du_start);

        const auto t_loadpath_total_start = clock::now();
        {
            // always computed: it also fills the nodal forces f_tot_*_g / f_inc_*_g for export
            const double F_load = compute_load_path_force(
                ptcls, grid_vars, particle_Bmatrices,
                committed_stress_state.sxx, committed_stress_state.syy, committed_stress_state.sxy,
                num_nodes, settings.load_direction,
                F_load_top_accumulated_x, F_load_top_accumulated_y);

            if (has_imposed_displacement) {
                std::cout << "  F_load top: "
                          << std::scientific << std::setprecision(6) << F_load << "\n";
                append_load_path_row(settings.output_dir, current_step, F_load);
            }

            if (log_reaction) {
                // f_tot_{x,y}_g: internal nodal force of the current stress, filled just above
                const auto& f_x = grid_vars.at("f_tot_x_g");
                const auto& f_y = grid_vars.at("f_tot_y_g");
                double R_x = 0.0, R_y = 0.0;
                for (idx_t n : loaded_nodes_x) R_x += f_x[n];
                for (idx_t n : loaded_nodes_y) R_y += f_y[n];
                // u_factor: imposed displacement so far, in units of node_info_val
                std::ofstream r_out = open_csv_log(settings.output_dir + "reaction_force.csv",
                                                   "step,R_x,R_y,u_factor");
                r_out << current_step << "," << std::scientific << std::setprecision(10)
                      << R_x << "," << R_y << ","
                      << bc_increment_accumulated(current_step, settings.bc_increment_schedule) << "\n";
            }
        }
        add_timing("load_path_total", t_loadpath_total_start);

        if (settings.isMPM) {
            // Update particle positions using stepper
            const auto t_stepper_start = clock::now();
            stepper step(ptcls.x, ptcls.y, ptcls.dprops["Dux_p"], ptcls.dprops["Duy_p"]);
            for (size_t p = 0; p < ptcls.num_particles; ++p) {
                if (particle_out_of_grid[p]) continue;  // frozen: would leave the grid
                step(p);
            }
            add_timing("particle_position_update", t_stepper_start);
        }

        // Export simulation results for visualization:
        // Inside [tstart, tstop] use export_window_every cadence; outside use export_every_steps.
        double t_io_export_s = 0.0;
        const bool export_now = output_is_due(
            current_step, settings.start_step, settings.export_every_steps,
            settings.export_every_step_tstart, settings.export_every_step_tstop,
            settings.export_window_every);

        if (export_now) {
            const auto t_io_export_start = clock::now();
            export_state(ptcls, grid_vars, settings, current_step);
            const auto t_io_export_end = clock::now();
            t_io_export_s = sec(t_io_export_end - t_io_export_start).count();
        }
        step_timing.add("io_visualization_export", t_io_export_s);

        const auto t_io_restart_step_start = clock::now();
        const bool save_restart_now = output_is_due(
            current_step, settings.start_step, settings.restart_every_steps,
            settings.restart_every_step_tstart, settings.restart_every_step_tstop,
            settings.restart_window_every);
        if (save_restart_now) {
            const std::string current_restart_step_file = settings.output_dir + "DATA_restart_step_" + std::to_string(current_step) + ".json.gz";
            write_restart_checkpoint(current_restart_step_file,
                                     ptcls,
                                     grid_vars,
                                     bc_info,
                                     bc_info_val,
                                     grid_properties,
                                     current_step,
                                     F_load_top_accumulated_x,
                                     F_load_top_accumulated_y,
                                     W_ext);
        }
        const auto t_io_restart_step_end = clock::now();
        const double t_io_restart_step_s = sec(t_io_restart_step_end - t_io_restart_step_start).count();
        step_timing.add("io_restart_checkpoint", t_io_restart_step_s);

        const double t_io_total_s = t_io_export_s + t_io_restart_step_s;
        step_timing.add("io_total", t_io_total_s);
        // std::cout << "  Output I/O timing [s]"
        //           << " | export_data=" << t_io_export_s
        //           << " | restart_step=" << t_io_restart_step_s
        //           << " | total=" << t_io_total_s
        //           << std::endl;

        const double t_step_total_s = sec(clock::now() - t_step_start).count();
        step_timing.add("time_step_total", t_step_total_s);

        // std::cout << "\n" << BOLD << "  Step timing summary [s]" << RESET << "\n";
        // step_timing.print_sorted("  (sorted by descending cost)");

        cumulative_timing.merge(step_timing);
        ++completed_steps;
        // std::cout << "\n" << BOLD << "  Cumulative average per step [s]" << RESET << "\n";
        // cumulative_timing.print_sorted("  (sorted by descending avg cost)", static_cast<double>(completed_steps));

        append_step_timing_row(settings.output_dir, current_step,
                               settings.start_step, t_step_total_s);

    } // End time loop

    return 0;
}
