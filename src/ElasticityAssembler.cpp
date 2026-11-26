#include "ElasticityAssembler.h"
#include <iostream>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm> 
#include <map>
#include <tuple>  
#include <cstdint>
#include <chrono>
#include <iomanip>


// ElasticityAssembler constructor
ElasticityAssembler::ElasticityAssembler(){
}

// Function to map a grid variable to a dof-ordered Eigen vector
Eigen::VectorXd ElasticityAssembler::map_gridvar_to_dof_vec(
    const std::map<std::string, std::vector<double>>& grid_vars,
    std::string var_name,
    idx_t component,
    const ElasticityDOFMapping& dof_map) {

    const auto& var_grid = grid_vars.at(var_name);
    idx_t num_nodes = var_grid.size();
    Eigen::VectorXd var_dof(dof_map.total_size);
    var_dof.setZero();
    idx_t start_dof, start_dir, pivot_val;
    for (idx_t inode = 0; inode < num_nodes; ++inode) {
        if (component == 0){
            start_dof=0;
            start_dir=dof_map.ndofs.x + dof_map.ndofs.y;
            pivot_val=dof_map.pivot.x[inode];
        } else if (component == 1){
            start_dof=dof_map.ndofs.x;
            start_dir=dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x;
            pivot_val=dof_map.pivot.y[inode];
        }

        if (pivot_val == 0) {
            continue; // Inactive node, skip
        } else if (pivot_val > 0) {
            var_dof[start_dof + pivot_val - 1] = var_grid[inode]; 
        } else {
            var_dof[start_dir - pivot_val - 1] = 0.0; // Dirichlet node, set to zero
        }
    }
    return var_dof;
}

void ElasticityAssembler::map_dof_vec_to_gridvar(
    const Eigen::VectorXd& var_dof,
    std::map<std::string, std::vector<double>>& grid_vars,
    std::string var_name,
    idx_t component,
    const ElasticityDOFMapping& dof_map) {

    auto& var_grid = grid_vars[var_name];
    idx_t num_nodes = var_grid.size();
    idx_t start_dof, start_dir, pivot_val;
    for (idx_t inode = 0; inode < num_nodes; ++inode) {
        if (component == 0){
            start_dof=0;
            start_dir=dof_map.ndofs.x + dof_map.ndofs.y;
            pivot_val=dof_map.pivot.x[inode];
        } else if (component == 1){
            start_dof=dof_map.ndofs.x;
            start_dir=dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x;
            pivot_val=dof_map.pivot.y[inode];
        }

        if (pivot_val == 0) {
            continue; // Inactive node, skip
        } else if (pivot_val > 0) {
            var_grid[inode] = var_dof[start_dof + pivot_val - 1]; 
        } else {
            var_grid[inode] = var_dof[start_dir - pivot_val - 1];
        }
    }
}

// Function to precompute B-matrices for all particles
particle_Bmatrices ElasticityAssembler::compute_B_matrices(particles_t& p) {
//for each particle we store 4 B-matrices corresponding to the 4 nodes of the cell it lies in
    using clock = std::chrono::steady_clock;
    using sec = std::chrono::duration<double>;
    const auto t_start = clock::now();

    particle_Bmatrices particle_Bmatrices(p.num_particles);
    for (idx_t ip=0; ip<p.num_particles;++ip){
        double x_p = p.x[ip];
        double y_p = p.y[ip];

        // get the cell in which the particle lies
        auto icell = p.grid[p.ptcl_to_grd[ip]];
        
        // Compute B-matrix for this particle
        for (int inode = 0; inode < 4; ++inode) {
            idx_t global_node = icell.gt(inode);
            auto& entry = particle_Bmatrices[ip][inode];
            entry.node = global_node;

            // Shape function gradients at particle location
            double dNI_dx = icell.shg(x_p, y_p, 0, inode);  
            double dNI_dy = icell.shg(x_p, y_p, 1, inode);  

            //x-column
            entry.matrix(0,0) = dNI_dx;  
            entry.matrix(2,0) = dNI_dy;  

             //y-column
            entry.matrix(1,1) = dNI_dy;  
            entry.matrix(2,1) = dNI_dx;  
        }
    }

    const auto t_end = clock::now();
    const double t_ms = sec(t_end - t_start).count();
    std::cout << "  B-matrices assembly [s]: " << std::fixed << std::setprecision(3) << t_ms << "\n\n";

    return particle_Bmatrices;
}

// Function to assemble global external force vector in blocked DOF ordering
Eigen::VectorXd ElasticityAssembler::assemble_global_force_vector(
    particles_t& p,
    std::map<std::string, std::vector<double>>& grid_vars,
    const ElasticityDOFMapping& dof_map,
    double body_force_factor) {

        idx_t num_active=0;
    const auto& b_x_p = p.dprops.at("b_x_p");
    const auto& b_y_p = p.dprops.at("b_y_p");
    const auto& t_x_p = p.dprops.at("t_x_p");
    const auto& t_y_p = p.dprops.at("t_y_p");
    const auto& V_p = p.dprops.at("V_p");
    const auto& M_p = p.dprops.at("M_p");
    auto& f_ext_x_p = p.dprops["f_ext_x_p"];
    auto& f_ext_y_p = p.dprops["f_ext_y_p"];

    // Step 1: Compute external forces at particle level
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        // Get particle properties. The body force carries the gravity ramp load factor;
        // dprops itself is left unscaled.
        double b_x = body_force_factor * b_x_p[ip];  // Body force x-component
        double b_y = body_force_factor * b_y_p[ip];  // Body force y-component

        double t_x = t_x_p[ip];  // Traction force x-component
        double t_y = t_y_p[ip];  // Traction force y-component

        // Get particle volume and mass
        double Vp = V_p[ip];
        double Mp = M_p[ip];

        // Compute total external forces: body forces (specific force, e.g. gravitational
        // acceleration, times the particle mass M_p, which is constant: using rho*V instead would
        // change the weight whenever the volume is updated) + traction forces (surface force
        // times volume, the particle's stand-in for the boundary patch it represents)
        double f_ext_x = b_x * Mp + t_x * Vp;
        double f_ext_y = b_y * Mp + t_y * Vp;
        
        // Store external forces in particle properties
        f_ext_x_p[ip] = f_ext_x;
        f_ext_y_p[ip] = f_ext_y;
    }
    
    // Step 2: Use p2g kernel to map particle external forces to grid nodes
    p.p2g(grid_vars, {"f_ext_x_p", "f_ext_y_p"}, {"f_ext_x_g", "f_ext_y_g"});
    
   
    idx_t num_nodes = p.grid.num_global_nodes();
    Eigen::VectorXd f_ext(dof_map.total_size);
    f_ext.setZero();
    f_ext=map_gridvar_to_dof_vec(grid_vars, "f_ext_x_g", 0, dof_map) + 
          map_gridvar_to_dof_vec(grid_vars, "f_ext_y_g", 1, dof_map);

    return f_ext;
}

// Function to compute nodal momentum from particle mass and velocity
void ElasticityAssembler::compute_nodal_momentum(
    particles_t& p,
    std::map<std::string, std::vector<double>>& grid_vars) {

    const auto& M_p  = p.dprops.at("M_p");
    const auto& vx_p = p.dprops.at("vx_p");
    const auto& vy_p = p.dprops.at("vy_p");
    auto& mom_x_p = p.dprops.at("mom_x_p");
    auto& mom_y_p = p.dprops.at("mom_y_p");

    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        mom_x_p[ip] = M_p[ip] * vx_p[ip];
        mom_y_p[ip] = M_p[ip] * vy_p[ip];
    }

    p.p2g(grid_vars, {"mom_x_p"}, {"mom_x_g"});
    p.p2g(grid_vars, {"mom_y_p"}, {"mom_y_g"});
}

//updates node momentum from forces
void ElasticityAssembler::update_nodal_momentum(
    std::map<std::string, std::vector<double>>& grid_vars,
    double dt) {
        auto& mom_x_g = grid_vars.at("mom_x_g");
        auto& mom_y_g = grid_vars.at("mom_y_g");
        const auto& f_ext_x_g = grid_vars.at("f_ext_x_g");
        const auto& f_ext_y_g = grid_vars.at("f_ext_y_g");
        const auto& f_int_x_g = grid_vars.at("f_int_x_g");
        const auto& f_int_y_g = grid_vars.at("f_int_y_g");

        idx_t num_nodes = mom_x_g.size();
        for (idx_t i = 0; i < num_nodes; ++i) {
            mom_x_g[i] += (f_ext_x_g[i] - f_int_x_g[i]) * dt;
            mom_y_g[i] += (f_ext_y_g[i] - f_int_y_g[i]) * dt;
        }
}

// Function to compute nodal velocity from nodal momentum and mass
void ElasticityAssembler::compute_nodal_velocity(
    particles_t& p,
    std::map<std::string, std::vector<double>>& grid_vars,
    const std::map<std::string, std::vector<int>>& bc_info) {
    
    const auto& M_g = grid_vars.at("M_g");
    auto& mom_x_g = grid_vars.at("mom_x_g");
    auto& mom_y_g = grid_vars.at("mom_y_g");
    auto& vx_g = grid_vars.at("vx_g");
    auto& vy_g = grid_vars.at("vy_g");

    const double mass_tol = nodal_mass_rel_tol_ * *std::max_element(M_g.begin(), M_g.end());
    const auto& bc_x = bc_info.at("bc_x");
    const auto& bc_y = bc_info.at("bc_y");


    for (idx_t i = 0; i < p.grid.num_global_nodes(); ++i) {

        // Velocity from momentum, only on nodes with non-negligible mass
        if (M_g[i] > mass_tol) {
            vx_g[i] = mom_x_g[i] / M_g[i];
            vy_g[i] = mom_y_g[i] / M_g[i];
        } else {
            vx_g[i] = 0.0;
            vy_g[i] = 0.0;
        }

        // Dirichlet nodes (for the moment only fixed BCs): zero velocity and momentum,
        // whatever their mass
        if (bc_x[i] == 1) {
            vx_g[i] = 0.0;
            mom_x_g[i] = 0.0;
        }
        if (bc_y[i] == 1) {
            vy_g[i] = 0.0;
            mom_y_g[i] = 0.0;
        }
    }

}

// Function to compute the updated deformation gradient F^{n+1} = (I + dt * L) * F^n
// (Algorithm 3, lines 10-11). The velocity gradient L_ij = dv_i/dx_j is built from the grid
// velocity in vx_g / vy_g, using the shape function gradients stored in the B-matrices
// (B(0,0) = dN/dx, B(1,1) = dN/dy).
void ElasticityAssembler::compute_deformation_gradient(
    particles_t& p,
    const std::map<std::string, std::vector<double>>& grid_vars,
    const particle_Bmatrices& particle_Bmatrices,
    double dt,
    ParticleDefGradState& F_state) {

    const auto& vx_g = grid_vars.at("vx_g");
    const auto& vy_g = grid_vars.at("vy_g");
    const auto& Fxx_p = p.dprops.at("F_xx_p");
    const auto& Fxy_p = p.dprops.at("F_xy_p");
    const auto& Fyx_p = p.dprops.at("F_yx_p");
    const auto& Fyy_p = p.dprops.at("F_yy_p");

    F_state = ParticleDefGradState(p.num_particles);

    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        // velocity gradient L at the particle
        double Lxx = 0.0, Lxy = 0.0, Lyx = 0.0, Lyy = 0.0;
        for (int inode = 0; inode < 4; ++inode) {
            const idx_t node = particle_Bmatrices[ip][inode].node;
            const double dNdx = particle_Bmatrices[ip][inode].matrix(0,0);
            const double dNdy = particle_Bmatrices[ip][inode].matrix(1,1);
            Lxx += vx_g[node] * dNdx;
            Lxy += vx_g[node] * dNdy;
            Lyx += vy_g[node] * dNdx;
            Lyy += vy_g[node] * dNdy;
        }

        // A = I + dt * L, then F^{n+1} = A * F^n
        const double a11 = 1.0 + dt * Lxx, a12 = dt * Lxy;
        const double a21 = dt * Lyx,       a22 = 1.0 + dt * Lyy;

        F_state.Fxx[ip] = a11 * Fxx_p[ip] + a12 * Fyx_p[ip];
        F_state.Fxy[ip] = a11 * Fxy_p[ip] + a12 * Fyy_p[ip];
        F_state.Fyx[ip] = a21 * Fxx_p[ip] + a22 * Fyx_p[ip];
        F_state.Fyy[ip] = a21 * Fxy_p[ip] + a22 * Fyy_p[ip];
    }
}

// Function to update particle velocities from the grid with a PIC/FLIP blend:
//   v_p^{n+1} = (1 - FLIP_weight) * v_PIC + FLIP_weight * v_FLIP
//   v_PIC  = sum_I N_I * v_I^{n+1}                      (grid velocity interpolated)
//   v_FLIP = v_p^n + sum_I N_I * (v_I^{n+1} - v_I^n)    (particle velocity + grid increment)
// FLIP_weight = 1 -> pure FLIP, 0 -> pure PIC. vx_g/vy_g in grid_vars must already hold v^{n+1};
// vx_g_old/vy_g_old are the grid velocities v^n saved before the momentum update.
void ElasticityAssembler::update_particle_velocity(
    particles_t& p,
    std::map<std::string, std::vector<double>>& grid_vars,
    const std::vector<double>& vx_g_old,
    const std::vector<double>& vy_g_old,
    double FLIP_weight) {

    const auto& vx_g = grid_vars.at("vx_g");
    const auto& vy_g = grid_vars.at("vy_g");
    auto& vx_p = p.dprops.at("vx_p");
    auto& vy_p = p.dprops.at("vy_p");

    idx_t num_nodes = vx_g.size();

    // grid velocity increment v^{n+1} - v^n
    std::vector<double> delta_vx_g(num_nodes);
    std::vector<double> delta_vy_g(num_nodes);

    for (idx_t i = 0; i < num_nodes; ++i) {
        delta_vx_g[i] = vx_g[i] - vx_g_old[i];
        delta_vy_g[i] = vy_g[i] - vy_g_old[i];
    }

    grid_vars["delta_vx_g"] = delta_vx_g;
    grid_vars["delta_vy_g"] = delta_vy_g;

    // FLIP: v_p^n + sum N*dv. Keep a copy, since vx_p is reused for PIC below.
    // 2026-10-21: fit the new quadgrid (thrust) behavior, where g2p overwrites the particle
    // value instead of accumulating (+=). Save v_p^n and add it back after the g2p.
    const auto vx_p_old = vx_p;
    const auto vy_p_old = vy_p;
    p.g2p(grid_vars, {"delta_vx_g", "delta_vy_g"}, {"vx_p", "vy_p"});
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        vx_p[ip] += vx_p_old[ip];
        vy_p[ip] += vy_p_old[ip];
    }
    const auto vx_p_flip = p.dprops.at("vx_p");
    const auto vy_p_flip = p.dprops.at("vy_p");

    // PIC: reset vx_p and interpolate the new grid velocity v^{n+1}
    vx_p.assign(p.num_particles, 0.0);
    vy_p.assign(p.num_particles, 0.0);
    p.g2p(grid_vars, {"vx_g", "vy_g"}, {"vx_p", "vy_p"});

    // convex combination; vx_p holds the PIC value, overwritten particle by particle
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        vx_p[ip] = (1.0 - FLIP_weight) * vx_p[ip] + FLIP_weight * vx_p_flip[ip];
        vy_p[ip] = (1.0 - FLIP_weight) * vy_p[ip] + FLIP_weight * vy_p_flip[ip];
    }    
}

// Function to compute constitutive matrices for all particles
void ElasticityAssembler::compute_constitutive_matrices(
    particles_t& p,
    const ParticleStrainState* strain_state,
    bool is_plane_stress,
    std::vector<Eigen::Matrix3d>& D_matrices) {
    using clock = std::chrono::steady_clock;
    using sec = std::chrono::duration<double>;
    const auto t_start = clock::now();

    const auto& Young_p = p.dprops.at("Young_p");
    const auto& Poisson_p = p.dprops.at("Poisson_p");
    const auto& k_p = p.dprops.at("k_p");
    const auto& ph_field_p = p.dprops.at("ph_field_p");
    const auto& eps_xx_p = p.dprops.at("eps_xx_p");
    const auto& eps_yy_p = p.dprops.at("eps_yy_p");
    const auto& gamma_xy_p = p.dprops.at("gamma_xy_p");

    D_matrices.resize(p.num_particles);

    // Compute constitutive matrix for each particle
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        double E = Young_p[ip];   // Young's modulus
        double nu = Poisson_p[ip]; // Poisson's ratio
        double k=k_p[ip];

         // Compute Lamé parameters
        double lambda, mu;
        
        lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        mu = E / (2.0 * (1.0 + nu));
        if (is_plane_stress) {
            // modify lambda for plane stress condition
            lambda = 2.0 * lambda * mu / (lambda + 2.0 * mu);  
        }

        //compute degradation form phase field
        auto c=ph_field_p[ip];
        auto g=(1-k)*c*c+k;
        Eigen::Matrix3d D;
        D.setZero();
        if (std::abs(g-1.0) < undegraded_tol_){
            D(0,0) = lambda + 2.0 * mu;
            D(0,1) = lambda;
            D(1,0) = lambda;
            D(1,1) = lambda + 2.0 * mu;
            D(2,2) = mu;
        }
        else
        {
            // use provided strain state (inner iterations) or committed strain in dprops (first inner iteration)
            double exx = strain_state ? strain_state->exx[ip] : eps_xx_p[ip];
            double eyy = strain_state ? strain_state->eyy[ip] : eps_yy_p[ip];
            double gxy = strain_state ? strain_state->gxy[ip] : gamma_xy_p[ip];

            // eigenvalues of strain tensor
            double trace = exx + eyy;
            // equivalent to trace^2 - 4*det, but that form cancels catastrophically
            // for exx ~ eyy and can go negative, giving NaN from the sqrt below
            double discrim = (exx - eyy) * (exx - eyy) + gxy * gxy;
            double lambda1 = 0.5 * (trace + std::sqrt(discrim));
            double lambda2 = 0.5 * (trace - std::sqrt(discrim));

            //eigenvectors of strain tensor
            Eigen::Vector2d v1, v2;
            if (std::abs(gxy) > shear_strain_zero_tol_) {
                v1 << lambda1 - eyy, gxy / 2.0;
                v2 << lambda2 - eyy, gxy / 2.0;
            } else {
                // Diagonal strain: the axes are the eigenvectors, but lambda1 is the
                // larger root and lambda2 the smaller, so they must be paired with the
                // axis that actually carries them.
                if (exx >= eyy) {
                    v1 << 1.0, 0.0;
                    v2 << 0.0, 1.0;
                } else {
                    v1 << 0.0, 1.0;
                    v2 << 1.0, 0.0;
                }
            }
            v1.normalize();
            v2.normalize();

            //define Macaulay brackets
            auto macaulay = [](double x) { return std::max(0.0, x); };

            auto heaviside = [](double x) -> double {
                return x > 0.0 ? 1.0 : 0.0;
            };
            // compute N1=v1*v1^T and N2=v2*v2^T
            Eigen::Matrix2d N1 = v1 * v1.transpose();
            Eigen::Matrix2d N2 = v2 * v2.transpose();
            // compute S=0.5*(v1*v2^T+v2*v1^T)
            Eigen::Matrix2d S = 0.5 * (v1 * v2.transpose() + v2 * v1.transpose());

            // Handle the case of repeated eigenvalues to avoid division by zero
            Eigen::Matrix3d Pplus;
            Pplus.setZero();
            if (std::abs(lambda1 - lambda2) < eigenvalue_coincidence_tol_) {
            
                // if the eigenvalues are positive, P+ equals the engineering
                // identity I_eng = diag(1,1,1/2) (the stress-tangent operator P+_D),
                // otherwise we leave it to zero
                if (lambda1>0){
                    Pplus(0,0) = 1.0;
                    Pplus(1,1) = 1.0;
                    Pplus(2,2) = 0.5;
                }
            } 
            else {

                 // compute the double contractions of N1, N2 and S with the Voigt basis matrices 
                //M1=[1 0; 0 0], M2=[0 0; 0 1], M3=[0 0.5; 0.5 0]
                double S_M1, S_M2, S_M3;
                double N1_M1, N1_M2, N1_M3;
                double N2_M1, N2_M2, N2_M3;

                S_M1 = S(0,0); N1_M1 = N1(0,0); N2_M1 = N2(0,0); 
                S_M2 = S(1,1); N1_M2 = N1(1,1); N2_M2 = N2(1,1);
                S_M3 = (0.5*S(0,1)+0.5*S(1,0)); 
                N1_M3 = (0.5*N1(0,1)+0.5*N1(1,0));
                N2_M3 = (0.5*N2(0,1)+0.5*N2(1,0)); 

                double alpha = 2*(macaulay(lambda1)-macaulay(lambda2))/(lambda1-lambda2);

                Eigen::Matrix2d Y1, Y2, Y3;
                // projection of first Voigt basis matrix M1=[1 0; 0 0]
                Y1=(heaviside(lambda1)*N1_M1)*N1 + (heaviside(lambda2)*N2_M1)*N2+alpha*S_M1*S;
                // projection of second Voigt basis matrix M2=[0 0; 0 1]
                Y2=(heaviside(lambda1)*N1_M2)*N1 + (heaviside(lambda2)*N2_M2)*N2+alpha*S_M2*S;
                // projection of third Voigt basis matrix M3=[0 0.5; 0.5 0]
                Y3=(heaviside(lambda1)*N1_M3)*N1 + (heaviside(lambda2)*N2_M3)*N2+alpha*S_M3*S;


                // assemble P+_D (the stress-tangent operator): row 3 uses the
                // TENSOR shear (no factor 2). The factor 2 would give P+_strain,
                // which doubles sigma_xy and makes D non-symmetric.
                Pplus(0,0)= Y1(0,0); Pplus(0,1)= Y1(1,1); Pplus(0,2)= Y1(0,1);
                Pplus(1,0)= Y2(0,0); Pplus(1,1)= Y2(1,1); Pplus(1,2)= Y2(0,1);
                Pplus(2,0)= Y3(0,0); Pplus(2,1)= Y3(1,1); Pplus(2,2)= Y3(0,1);
            }

            //Define constitutive matrix
            Eigen::Matrix3d K;
            K.setZero();
            K(0,0)=1.0; K(0,1)=1.0; K(1,0)=1.0; K(1,1)=1.0;

            Eigen::Matrix3d I_eng; // identity in engineering strain space
            I_eng.setZero();
            I_eng(0,0)=1.0; I_eng(1,1)=1.0; I_eng(2,2)=0.5;   

            Eigen::Matrix3d I_3; // identity in engineering strain space
            I_3.setZero();
            I_3(0,0)=1.0; I_3(1,1)=1.0; I_3(2,2)=1.0;   
        
            Eigen::Matrix3d Dpos, Dneg;
            Dpos = lambda * heaviside(trace) * K + 2.0 * mu * Pplus;
            Dneg = lambda * (1.0 - heaviside(trace)) * K + 2.0 * mu * (I_eng - Pplus);

            D = g*Dpos + Dneg; // Degraded constitutive matrix
        }
        // Store constitutive matrix for this particle
        D_matrices[ip] = D;

    }

    const auto t_end = clock::now();
    const double t_ms = sec(t_end - t_start).count();
    std::cout << "      D-matrices assembly [s]: " << std::fixed << std::setprecision(3) << t_ms << "\n";
}

// Function to compute history field H
void ElasticityAssembler::compute_History_Field(
    particles_t& p,
    ParticleStrainState& strain_state,
    bool is_plane_stress,
    ParticleHistoryState& history_state,
    bool tensile_stress_driver) {

    const auto& Young_p = p.dprops.at("Young_p");
    const auto& Poisson_p = p.dprops.at("Poisson_p");
    const auto& k_p = p.dprops.at("k_p");
    auto& H_p = p.dprops["H_p"];
    const auto& H_I_p = p.dprops.at("H_I_p");
    const auto& H_II_p = p.dprops.at("H_II_p");

    const auto& eps_xx_p = strain_state.exx;
    const auto& eps_yy_p = strain_state.eyy;
    const auto& gamma_xy_p = strain_state.gxy;

    history_state.h.resize(p.num_particles);
    history_state.h_I.resize(p.num_particles);
    history_state.h_II.resize(p.num_particles);

    // Compute constitutive matrix for each particle
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        double E = Young_p[ip];   // Young's modulus
        double nu = Poisson_p[ip]; // Poisson's ratio
        double k=k_p[ip];
        double H=H_p[ip];

         // Compute Lamé parameters
        double lambda, mu;
        
        lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        mu = E / (2.0 * (1.0 + nu));
        if (is_plane_stress) {
            // modify lambda for plane stress condition
            lambda = 2.0 * lambda * mu / (lambda + 2.0 * mu);  
        }

        //define Macaulay brackets
        auto macaulay = [](double x) { return std::max(0.0, x); };

        //get strain from particle properties
        double exx = eps_xx_p[ip];
        double eyy = eps_yy_p[ip];
        double gxy = gamma_xy_p[ip]; // engineering shear strain

        if (tensile_stress_driver) {
            // undamaged stress; lambda already carries the plane-stress reduction
            const double sxx = (lambda + 2.0 * mu) * exx + lambda * eyy;
            const double syy = lambda * exx + (lambda + 2.0 * mu) * eyy;
            const double sxy = mu * gxy;
            const double s1 = 0.5 * (sxx + syy)
                            + std::sqrt(0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy);
            // in plane strain sigma_zz = nu*(s1+s2) < s1 whenever s1 > 0: no out-of-plane term
            const double Y = macaulay(s1) * macaulay(s1) / (2.0 * E);
            if (Y > H) {
                history_state.h[ip] = Y;
                history_state.h_I[ip] = Y;
                history_state.h_II[ip] = 0.0;
            } else {
                history_state.h[ip] = H;
                history_state.h_I[ip] = H_I_p[ip];
                history_state.h_II[ip] = H_II_p[ip];
            }
            continue;
        }

        // eigenvalues of strain tensor
        double trace = exx + eyy;
        // equivalent to trace^2 - 4*det, but that form cancels catastrophically
        // for exx ~ eyy and can go negative, giving NaN from the sqrt below
        double discrim = (exx - eyy) * (exx - eyy) + gxy * gxy;
        double lambda1 = 0.5 * (trace + std::sqrt(discrim));
        double lambda2 = 0.5 * (trace - std::sqrt(discrim));

        //eigenvectors of strain tensor
        Eigen::Vector2d v1, v2;
        if (std::abs(gxy) > shear_strain_zero_tol_) {
            v1 << lambda1 - eyy, gxy / 2.0;
            v2 << lambda2 - eyy, gxy / 2.0;
        } else {
            // Diagonal strain: the axes are the eigenvectors, but lambda1 is the
            // larger root and lambda2 the smaller, so they must be paired with the
            // axis that actually carries them.
            if (exx >= eyy) {
                v1 << 1.0, 0.0;
                v2 << 0.0, 1.0;
            } else {
                v1 << 0.0, 1.0;
                v2 << 1.0, 0.0;
            }
        }
        v1.normalize();
        v2.normalize();
        Eigen::Matrix2d P, L;
        P.col(0) = v1;
        P.col(1) = v2;

        L.setZero();
        L(0,0) = macaulay(lambda1) ;   
        L(1,1) = macaulay(lambda2);


        // positive part of strain tensor
        Eigen::Matrix2d eps_plus = P * L * P.transpose();
        double trace2_plus = eps_plus(0,0)*eps_plus(0,0) + eps_plus(1,1)*eps_plus(1,1) + 2*eps_plus(0,1)*eps_plus(0,1);
        // tensile elastic energy density, split into mode I (volumetric) and mode II parts
        double psi_I = 0.5*lambda*macaulay(trace)*macaulay(trace);
        double psi_II = mu*trace2_plus;
        double psi_el_plus = psi_I + psi_II;

        // the components follow the maximum of the total (Zhang et al. 2017)
        if (psi_el_plus > H){
            history_state.h[ip] = psi_el_plus;
            history_state.h_I[ip] = psi_I;
            history_state.h_II[ip] = psi_II;
        } else {
            history_state.h[ip] = H;
            history_state.h_I[ip] = H_I_p[ip];
            history_state.h_II[ip] = H_II_p[ip];
        }
    }
}


ElasticityDOFMapping ElasticityAssembler::compute_elasticity_dof_mapping(
    particles_t& p,
    const std::map<std::string, std::vector<int>>& node_info,
    const std::map<std::string, std::vector<double>>& node_info_val,
    const std::vector<double>& nodal_volume,
    double min_nodal_volume)
{
    idx_t num_nodes = p.grid.num_global_nodes();

    ElasticityDOFMapping dof_map;
    dof_map.pivot = ElasticityPivotArrays(num_nodes);

    const auto& bc_x = node_info.at("bc_x");
    const auto& bc_y = node_info.at("bc_y");

    // Optional prescribed value arrays (default to zero if not present)
    const std::vector<double>* bc_x_val_ptr = nullptr;
    const std::vector<double>* bc_y_val_ptr = nullptr;
    auto it_xv = node_info_val.find("bc_x_val");
    auto it_yv = node_info_val.find("bc_y_val");
    if (it_xv != node_info_val.end()) bc_x_val_ptr = &it_xv->second;
    if (it_yv != node_info_val.end()) bc_y_val_ptr = &it_yv->second;

    idx_t ndof_x = 0;
    idx_t ndof_y = 0;
    idx_t ndir_x = 0;
    idx_t ndir_y = 0;

    // Identify active nodes
    const bool screen_support = (min_nodal_volume > 0.0);
    idx_t n_starved = 0;
    std::vector<char> visited(num_nodes, 0);
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        auto icell = p.grid[p.ptcl_to_grd[ip]];
        for (int inode = 0; inode < 4; ++inode) {
            idx_t gnode = icell.gt(inode);
            if (visited[gnode]) {
                continue; // already processed
            }
            visited[gnode] = 1;

            // A node holding almost no material gets no free DOF: its stiffness row scales with
            // V_I, so solving for it turns a residual at the tolerance into an unbounded
            // displacement. Prescribed DOFs are unaffected.
            const bool starved = screen_support && (nodal_volume[gnode] < min_nodal_volume);
            if (starved) ++n_starved;

            if (bc_x[gnode] == 1) {
                dof_map.pivot.x[gnode] = -(++ndir_x); // Dirichlet node: negative value
            } else if (bc_x[gnode] == 0 && !starved) {
                dof_map.pivot.x[gnode] = ++ndof_x;
            } // else: leave as 0 (inactive)

            if (bc_y[gnode] == 1) {
                dof_map.pivot.y[gnode] = -(++ndir_y); // Dirichlet node: negative value
            } else if (bc_y[gnode] == 0 && !starved) {
                dof_map.pivot.y[gnode] = ++ndof_y;
            } // else: leave as 0 (inactive)
        }
    }

    if (n_starved > 0) {
        std::cout << "  Under-supported nodes suppressed: " << n_starved
                  << " (V_I < " << std::scientific << std::setprecision(3) << min_nodal_volume
                  << std::defaultfloat << ")\n";
    }

    // Set DOF counts
    dof_map.ndofs = ElasticityDOFCounts(ndof_x, ndof_y);
    dof_map.ndir = ElasticityDOFCounts(ndir_x, ndir_y);
    dof_map.total_size = ndof_x + ndof_y + ndir_x + ndir_y;

    // Fill prescribed values for Dirichlet DOFs
    dof_map.prescribed_x.assign(ndir_x, 0.0);
    dof_map.prescribed_y.assign(ndir_y, 0.0);
    if (bc_x_val_ptr) {
        for (idx_t inode = 0; inode < num_nodes; ++inode) {
            idx_t pv = dof_map.pivot.x[inode];
            if (pv < 0) {
                idx_t k = (-pv) - 1; // 0-indexed Dirichlet DOF
                dof_map.prescribed_x[k] = (*bc_x_val_ptr)[inode];
            }
        }
    }
    if (bc_y_val_ptr) {
        for (idx_t inode = 0; inode < num_nodes; ++inode) {
            idx_t pv = dof_map.pivot.y[inode];
            if (pv < 0) {
                idx_t k = (-pv) - 1;
                dof_map.prescribed_y[k] = (*bc_y_val_ptr)[inode];
            }
        }
    }

    return dof_map;
}

// Function to map from grid node and component to global DOF index
idx_t ElasticityAssembler::grid_to_dof_mapping(
    idx_t node_id, 
    int component, 
    const ElasticityDOFMapping& dof_map) const {

    // Validate inputs
    if (node_id >= dof_map.pivot.x.size() || node_id >= dof_map.pivot.y.size()) {
        throw std::out_of_range("Node ID exceeds grid size");
    }
    
    if (component != 0 && component != 1) {
        throw std::invalid_argument("Component must be 0 (x) or 1 (y)");
    }

    idx_t dof_index = 0;
    
    if (component == 0) { // x-component
        idx_t pivot_val = dof_map.pivot.x[node_id];
        if (pivot_val > 0) {
            // Active DOF in x-direction
            dof_index = pivot_val - 1;
        } else if (pivot_val < 0) {
            // Dirichlet DOF in x-direction
            dof_index = dof_map.ndofs.x + dof_map.ndofs.y - pivot_val - 1;
        }
    } else { // component == 1, y-component
        idx_t pivot_val = dof_map.pivot.y[node_id];
        if (pivot_val > 0) {
            // Active DOF in y-direction
            dof_index = dof_map.ndofs.x + pivot_val - 1;
        } else if (pivot_val < 0) {
            // Dirichlet DOF in y-direction
            dof_index = dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x - pivot_val - 1;
        }
    }
    
    return dof_index;
}

// Function to map from global DOF index to grid node and component
std::pair<idx_t, int> ElasticityAssembler::dof_to_grid_mapping(
    idx_t dof_index,
    const ElasticityDOFMapping& dof_map) const {

    // Validate input
    if (dof_index >= dof_map.total_size) {
        throw std::out_of_range("DOF index exceeds total DOF count");
    }

    idx_t node_id = 0;
    int component = 0;

    if (dof_index < dof_map.ndofs.x) {
        // Active x-DOF
        component = 0;
        idx_t target_pivot = dof_index + 1;
        
        // Find the node with this pivot value in x-direction
        for (idx_t i = 0; i < dof_map.pivot.x.size(); ++i) {
            if (dof_map.pivot.x[i] == target_pivot) {
                node_id = i;
                break;
            }
        }
        
    } else if (dof_index < dof_map.ndofs.x + dof_map.ndofs.y) {
        // Active y-DOF
        component = 1;
        idx_t target_pivot = dof_index - dof_map.ndofs.x + 1;
        
        // Find the node with this pivot value in y-direction
        for (idx_t i = 0; i < dof_map.pivot.y.size(); ++i) {
            if (dof_map.pivot.y[i] == target_pivot) {
                node_id = i;
                break;
            }
        }
        
    } else if (dof_index < dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x) {
        // Dirichlet x-DOF
        component = 0;
        idx_t target_pivot = -(dof_index - dof_map.ndofs.x - dof_map.ndofs.y + 1);
        
        // Find the node with this pivot value in x-direction
        for (idx_t i = 0; i < dof_map.pivot.x.size(); ++i) {
            if (dof_map.pivot.x[i] == target_pivot) {
                node_id = i;
                break;
            }
        }
        
    } else {
        // Dirichlet y-DOF
        component = 1;
        idx_t target_pivot = -(dof_index - dof_map.ndofs.x - dof_map.ndofs.y - dof_map.ndir.x + 1);
        
        // Find the node with this pivot value in y-direction
        for (idx_t i = 0; i < dof_map.pivot.y.size(); ++i) {
            if (dof_map.pivot.y[i] == target_pivot) {
                node_id = i;
                break;
            }
        }
    }

    return std::make_pair(node_id, component);
}

// Function to assemble global stiffness matrix
std::pair<Eigen::SparseMatrix<double>, Eigen::SparseMatrix<double>> ElasticityAssembler::assemble_global_stiffness_matrix(
    particles_t& p,
    const particle_Bmatrices& particle_Bmatrices,
    const std::vector<Eigen::Matrix3d>& D_matrices,
    const ElasticityDOFMapping& dof_map,
    double diag_reg) {

    using clock = std::chrono::steady_clock;
    using sec = std::chrono::duration<double>;
    const auto t_total_start = clock::now();
    const auto& V_p = p.dprops.at("V_p");

    // Particles in a cell share the same 64 entries: sum them per cell, emit triplets once.
    // Local order per node: x, y
    const idx_t num_cells = p.grid.num_rows() * p.grid.num_cols();
    std::vector<std::array<double, 64>> K_cell(num_cells);
    std::vector<char> cell_used(num_cells, 0);

    std::vector<Eigen::Triplet<double>> mat_triplets;
    mat_triplets.reserve(num_cells * 64 + dof_map.total_size);
    std::vector<Eigen::Triplet<double>> fc_triplets;

    auto add_coeff = [&](idx_t row, idx_t col, double value) {
        mat_triplets.emplace_back(row, col, value);
    };
    auto add_fc_coeff = [&](idx_t row, idx_t col, double value) {
        fc_triplets.emplace_back(row, col, value);
    };

    // Step 3: Add stiffness contributions for active nodes only
    const auto t_element_start = clock::now();
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        const double volume_p = V_p[ip];
        const auto& D = D_matrices[ip];
        const double D00 = D(0,0);
        const double D01 = D(0,1);
        const double D02 = D(0,2);
        const double D10 = D(1,0);
        const double D11 = D(1,1);
        const double D12 = D(1,2);
        const double D20 = D(2,0);
        const double D21 = D(2,1);
        const double D22 = D(2,2);

        // Precompute D * B_j(:,x/y) for j-nodes once per particle
        std::array<double, 4> d_bjx0_arr;
        std::array<double, 4> d_bjx1_arr;
        std::array<double, 4> d_bjx2_arr;
        std::array<double, 4> d_bjy0_arr;
        std::array<double, 4> d_bjy1_arr;
        std::array<double, 4> d_bjy2_arr;

        for (int j = 0; j < 4; ++j) {
            const auto& B_j = particle_Bmatrices[ip][j].matrix;

            const double bjx0 = B_j(0,0);
            const double bjx1 = B_j(1,0);
            const double bjx2 = B_j(2,0);
            const double bjy0 = B_j(0,1);
            const double bjy1 = B_j(1,1);
            const double bjy2 = B_j(2,1);

            d_bjx0_arr[j] = D00*bjx0 + D01*bjx1 + D02*bjx2;
            d_bjx1_arr[j] = D10*bjx0 + D11*bjx1 + D12*bjx2;
            d_bjx2_arr[j] = D20*bjx0 + D21*bjx1 + D22*bjx2;
            d_bjy0_arr[j] = D00*bjy0 + D01*bjy1 + D02*bjy2;
            d_bjy1_arr[j] = D10*bjy0 + D11*bjy1 + D12*bjy2;
            d_bjy2_arr[j] = D20*bjy0 + D21*bjy1 + D22*bjy2;
        }

        const idx_t c = p.ptcl_to_grd[ip];
        auto& Ke = K_cell[c];
        cell_used[c] = 1;

        for (int i = 0; i < 4; ++i) {
            const auto& B_i = particle_Bmatrices[ip][i].matrix;

            const double bix0 = B_i(0,0);
            const double bix1 = B_i(1,0);
            const double bix2 = B_i(2,0);
            const double biy0 = B_i(0,1);
            const double biy1 = B_i(1,1);
            const double biy2 = B_i(2,1);

            for (int j = 0; j < 4; ++j) {
                Ke[8 * 2*i + 2*j]             += (bix0*d_bjx0_arr[j] + bix1*d_bjx1_arr[j] + bix2*d_bjx2_arr[j]) * volume_p;
                Ke[8 * 2*i + 2*j + 1]         += (bix0*d_bjy0_arr[j] + bix1*d_bjy1_arr[j] + bix2*d_bjy2_arr[j]) * volume_p;
                Ke[8 * (2*i + 1) + 2*j]       += (biy0*d_bjx0_arr[j] + biy1*d_bjx1_arr[j] + biy2*d_bjx2_arr[j]) * volume_p;
                Ke[8 * (2*i + 1) + 2*j + 1]   += (biy0*d_bjy0_arr[j] + biy1*d_bjy1_arr[j] + biy2*d_bjy2_arr[j]) * volume_p;
            }
        }
    }

    for (idx_t c = 0; c < num_cells; ++c) {
        if (!cell_used[c]) continue;
        const auto icell = p.grid[c];
        const auto& Ke = K_cell[c];

        std::array<idx_t, 4> x_jdof_arr;
        std::array<idx_t, 4> y_jdof_arr;
        for (int j = 0; j < 4; ++j) {
            x_jdof_arr[j] = dof_map.pivot.x[icell.gt(j)];
            y_jdof_arr[j] = dof_map.pivot.y[icell.gt(j)];
        }

        for (int i = 0; i < 4; ++i) {
            const idx_t x_idof = x_jdof_arr[i];
            const idx_t y_idof = y_jdof_arr[i];
            const bool x_active = (x_idof > 0);
            const bool y_active = (y_idof > 0);

            if (!x_active && !y_active) {
                continue;
            }

            const idx_t x_row = x_active ? (x_idof - 1) : 0;
            const idx_t y_row = y_active ? (dof_map.ndofs.x + y_idof - 1) : 0;

            for (int j = 0; j < 4; ++j) {
                const idx_t x_jdof = x_jdof_arr[j];
                const idx_t y_jdof = y_jdof_arr[j];

                if (x_active) {
                    const double K_ij_xx = Ke[8 * 2*i + 2*j];
                    if (x_jdof > 0) {
                        add_coeff(x_row, x_jdof - 1, K_ij_xx);
                    } else if (x_jdof < 0) {
                        // K_fc: active row, Dirichlet column
                        idx_t dir_col = dof_map.ndofs.x + dof_map.ndofs.y - x_jdof - 1;
                        add_fc_coeff(x_row, dir_col, K_ij_xx);
                    }

                    const double K_ij_xy = Ke[8 * 2*i + 2*j + 1];
                    if (y_jdof > 0) {
                        add_coeff(x_row, dof_map.ndofs.x + y_jdof - 1, K_ij_xy);
                    } else if (y_jdof < 0) {
                        idx_t dir_col = dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x - y_jdof - 1;
                        add_fc_coeff(x_row, dir_col, K_ij_xy);
                    }
                }

                if (y_active) {
                    const double K_ij_yx = Ke[8 * (2*i + 1) + 2*j];
                    if (x_jdof > 0) {
                        add_coeff(y_row, x_jdof - 1, K_ij_yx);
                    } else if (x_jdof < 0) {
                        idx_t dir_col = dof_map.ndofs.x + dof_map.ndofs.y - x_jdof - 1;
                        add_fc_coeff(y_row, dir_col, K_ij_yx);
                    }

                    const double K_ij_yy = Ke[8 * (2*i + 1) + 2*j + 1];
                    if (y_jdof > 0) {
                        add_coeff(y_row, dof_map.ndofs.x + y_jdof - 1, K_ij_yy);
                    } else if (y_jdof < 0) {
                        idx_t dir_col = dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x - y_jdof - 1;
                        add_fc_coeff(y_row, dir_col, K_ij_yy);
                    }
                }
            }
        }
    }
    const auto t_element_end = clock::now();

    // Enforce Dirichlet conditions by adding identity entries
    const auto t_dirichlet_start = clock::now();
    for (idx_t i = 0; i < dof_map.pivot.x.size(); ++i) {
        if (dof_map.pivot.x[i] < 0) {
            idx_t row = dof_map.ndofs.x + dof_map.ndofs.y - dof_map.pivot.x[i] - 1;
            add_coeff(row, row, 1.0);
        }
}
    for (idx_t i = 0; i < dof_map.pivot.y.size(); ++i) {
        if (dof_map.pivot.y[i] < 0) {
            idx_t row = dof_map.ndofs.x + dof_map.ndofs.y + dof_map.ndir.x - dof_map.pivot.y[i] - 1;
            add_coeff(row, row, 1.0);
    }
}
    const auto t_dirichlet_end = clock::now();

    // Tikhonov regularization: add diag_reg to every free diagonal entry so that
    // under-supported MPM nodes (near-zero natural stiffness) do not produce
    // ill-conditioned rows.  setFromTriplets sums duplicates, so these entries
    // accumulate on top of whatever material stiffness is already present.
    // Dirichlet rows are left as identity.
    for (idx_t i = 0; i < static_cast<idx_t>(dof_map.ndofs.x + dof_map.ndofs.y); ++i)
        add_coeff(i, i, diag_reg);

    // Create sparse matrices
    Eigen::SparseMatrix<double> K_global(dof_map.total_size, dof_map.total_size);
    Eigen::SparseMatrix<double> K_fc(dof_map.total_size, dof_map.total_size);
    const auto t_sparse_build_start = clock::now();
    K_global.setFromTriplets(mat_triplets.begin(), mat_triplets.end());
    K_fc.setFromTriplets(fc_triplets.begin(), fc_triplets.end());
    const auto t_sparse_build_end = clock::now();

    const auto t_total_end = clock::now();
    const double t_element = sec(t_element_end - t_element_start).count();
    const double t_dirichlet = sec(t_dirichlet_end - t_dirichlet_start).count();
    const double t_sparse_build = sec(t_sparse_build_end - t_sparse_build_start).count();
    const double t_total = sec(t_total_end - t_total_start).count();

    std::cout << "      K assembly internals [s] -> element loop: " << std::fixed << std::setprecision(3) << t_element
              << " | dirichlet: " << t_dirichlet
              << " | setFromTriplets: " << t_sparse_build
              << " | total: " << t_total
              << " | triplets: " << mat_triplets.size()
              << std::endl;

    return {K_global, K_fc};
}

// Function to compute stress from strain state and return particle stress state
void ElasticityAssembler::compute_stress(
    particles_t& p,
    const ParticleStrainState& strain_state,
    const std::vector<Eigen::Matrix3d>& D_matrices,
    ParticleStressState& stress_state) {

    stress_state.sxx.resize(p.num_particles);
    stress_state.syy.resize(p.num_particles);
    stress_state.sxy.resize(p.num_particles);

    // Loop over all particles
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        Eigen::Vector3d eps;
        eps << strain_state.exx[ip],
               strain_state.eyy[ip],
               strain_state.gxy[ip];
        
        // Compute stress: sigma = D * eps
        Eigen::Vector3d sigma = D_matrices[ip] * eps;

        stress_state.sxx[ip] = sigma(0);
        stress_state.syy[ip] = sigma(1);
        stress_state.sxy[ip] = sigma(2);
    }
}

// Function to increment displacement and store it in grid_vars
Eigen::VectorXd ElasticityAssembler::increment_displacement(
    const Eigen::VectorXd& du,
    Eigen::VectorXd& Du,
    std::map<std::string, std::vector<double>>& grid_vars,
    const ElasticityDOFMapping& dof_map) {
    
    // Update displacement increment
    Du += du;
    
    // Get number of nodes from grid_vars
    size_t num_nodes = grid_vars["ux"].size();
    
    // Store grid displacements in grid_vars
    map_dof_vec_to_gridvar(Du, grid_vars, "Dux", 0, dof_map);
    map_dof_vec_to_gridvar(Du, grid_vars, "Duy", 1, dof_map);
   
    return Du;
}

// Function to compute strains from displacement and return particle strain state
void ElasticityAssembler::compute_strain(
    const std::map<std::string, std::vector<double>>& grid_vars,
    particles_t& p,
    const particle_Bmatrices& particle_Bmatrices,
    ParticleStrainState& strain_state) {

    const auto& Dux = grid_vars.at("Dux");
    const auto& Duy = grid_vars.at("Duy");
    const auto& eps_xx_p = p.dprops.at("eps_xx_p");
    const auto& eps_yy_p = p.dprops.at("eps_yy_p");
    const auto& gamma_xy_p = p.dprops.at("gamma_xy_p");
    strain_state.exx.resize(p.num_particles);
    strain_state.eyy.resize(p.num_particles);
    strain_state.gxy.resize(p.num_particles);

    // Loop over all particles
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        Eigen::Vector3d Dstrain = Eigen::Vector3d::Zero();
        
        // Sum contributions from local particle-node entries (4 nodes for quadrilateral)
        for (int inode = 0; inode < 4; ++inode) {
            idx_t global_node = particle_Bmatrices[ip][inode].node;
            
            // Extract displacements for this node from grid_vars
            Eigen::Vector2d Du_node;
            Du_node << Dux[global_node], Duy[global_node];

            // Compute strain contribution: B * u_node
            Dstrain += particle_Bmatrices[ip][inode].matrix * Du_node;
        }
        
        strain_state.exx[ip] = eps_xx_p[ip] + Dstrain(0);
        strain_state.eyy[ip] = eps_yy_p[ip] + Dstrain(1);
        strain_state.gxy[ip] = gamma_xy_p[ip] + Dstrain(2);
    }
}

// Function to compute internal force from particle stresses
Eigen::VectorXd ElasticityAssembler::compute_internal_forces(
    particles_t& p,
    const ParticleStressState& stress_state,
    const particle_Bmatrices& particle_Bmatrices,
    std::map<std::string, std::vector<double>>& grid_vars,
    const ElasticityDOFMapping& dof_map) {

    // Initialize internal force vector
    Eigen::VectorXd f_int = Eigen::VectorXd::Zero(dof_map.total_size);

    // Initialize grid internal forces
    idx_t num_nodes = p.grid.num_global_nodes();
    auto& f_int_x_g = grid_vars["f_int_x_g"];
    auto& f_int_y_g = grid_vars["f_int_y_g"];
    const auto& V_p = p.dprops.at("V_p");   
    std::fill(f_int_x_g.begin(), f_int_x_g.end(), 0.0);
    std::fill(f_int_y_g.begin(), f_int_y_g.end(), 0.0);

    // Loop over all particles
    for (idx_t ip = 0; ip < p.num_particles; ++ip) {
        // Get particle volume
        double Vp = V_p[ip]; 
    
        // Read current stress from returned stress state
        Eigen::Vector3d stress_state_ip;
        stress_state_ip << stress_state.sxx[ip],
                   stress_state.syy[ip],
                   stress_state.sxy[ip];

        // Loop over local particle-node entries (4 nodes for quadrilateral)
        for (int inode = 0; inode < 4; ++inode) {
            idx_t global_node = particle_Bmatrices[ip][inode].node;
            
            // Get B-matrix for this particle-node combination
            const auto& B_ip = particle_Bmatrices[ip][inode].matrix;
            
            // Compute force contributions: f = B^T * sigma_p  * V_p
            Eigen::Vector2d f_node = B_ip.transpose() * stress_state_ip * Vp;
            
            // Update grid internal forces
            f_int_x_g[global_node] += f_node(0);
            f_int_y_g[global_node] += f_node(1);
        }
    }
    f_int = map_gridvar_to_dof_vec(grid_vars, "f_int_x_g", 0, dof_map) + 
            map_gridvar_to_dof_vec(grid_vars, "f_int_y_g", 1, dof_map);
    
    return f_int;
}



//Assemble penalty terms for Dirichlet conditions
ElasticityAssembler::PenaltyTerms ElasticityAssembler::assemble_penalty_terms(
    particles_t& p,
    Eigen::VectorXd& displacement,
    const ElasticityDOFMapping& dof_map,
    int current_step) {

    // Global penalty contributions in DOF ordering (free rows only):
    // - f_ext_penalty = Bp^T * bc
    // - f_int_penalty = Bp^T * Bp * u
    // - K_penalty     = Bp^T * Bp, free columns
    // - K_penalty_fc  = Bp^T * Bp, Dirichlet columns
    Eigen::VectorXd f_ext_penalty = Eigen::VectorXd::Zero(dof_map.total_size);
    Eigen::VectorXd f_int_penalty = Eigen::VectorXd::Zero(dof_map.total_size);
    std::vector<Eigen::Triplet<double>> penalty_triplets;
    penalty_triplets.reserve(p.num_particles * 32);
    std::vector<Eigen::Triplet<double>> penalty_fc_triplets;

    const idx_t n_free = dof_map.ndofs.x + dof_map.ndofs.y;
    auto add_penalty_coeff = [&](idx_t row, idx_t col, double val) {
        if (row >= n_free) return;
        if (col >= n_free) penalty_fc_triplets.emplace_back(row, col, val);
        else               penalty_triplets.emplace_back(row, col, val);
    };


    // Get weak BC information from particle properties
    const auto& isweak_bc_x = p.iprops.at("weak_bc_x");
    const auto& isweak_bc_y = p.iprops.at("weak_bc_y");

    const auto& bc_x_val = p.dprops.at("weak_bc_x_val");
    const auto& bc_y_val = p.dprops.at("weak_bc_y_val");

    const auto& bc_x_pp = p.dprops.at("weak_bc_x_penalty_param");
    const auto& bc_y_pp = p.dprops.at("weak_bc_y_penalty_param");

    for (idx_t pid = 0; pid < p.num_particles; ++pid) {
        if (isweak_bc_x[pid] == 0 && isweak_bc_y[pid] == 0) {
            continue; // No weak BC for this particle
        }

        // Get the cell for this particle
        auto icell = p.grid[p.ptcl_to_grd[pid]];

        // Get particle coordinates
        double x_p = p.x[pid];
        double y_p = p.y[pid];

        double bc_x_val_p = bc_x_val[pid];
        double bc_y_val_p = bc_y_val[pid];

        double penalty_x = bc_x_pp[pid];
        double penalty_y = bc_y_pp[pid];

        // Local non-zero entries for the boundary operator row B (per direction).
        // We keep only active DOFs touched by this particle (max 4 per direction),
        // avoiding a dense (2 x total_size) temporary matrix.
            std::vector<idx_t> dof_ids_x;
            std::vector<double> vals_x;
            std::vector<idx_t> dof_ids_y;
            std::vector<double> vals_y;
            dof_ids_x.reserve(4);
            vals_x.reserve(4);
            dof_ids_y.reserve(4);
            vals_y.reserve(4);

            double sum_x = 0.0;
            double sum_y = 0.0;
            for (int inode = 0; inode < 4; ++inode) {
                idx_t global_node = icell.gt(inode);
                double N_i = icell.shp(x_p, y_p, inode);
                double N_i_star = N_i;
                if (N_i_star <= shape_function_floor_) {
                    N_i_star = shape_function_floor_;
                }

                // Inactive node: pivot == 0 in both directions (x and y are always
                // activated together), so there is no DOF to contribute to.
                if (dof_map.pivot.x[global_node] == 0) continue;

                if (isweak_bc_x[pid] == 1) {
                    auto dof_id = grid_to_dof_mapping(global_node,0, dof_map);
                    dof_ids_x.push_back(dof_id);
                    vals_x.push_back(N_i_star);
                    sum_x += N_i_star;
                }
                if (isweak_bc_y[pid] == 1) {
                    auto dof_id = grid_to_dof_mapping(global_node,1, dof_map);
                    dof_ids_y.push_back(dof_id);
                    vals_y.push_back(N_i_star);
                    sum_y += N_i_star;
                }
            }

            if (isweak_bc_x[pid] == 1 && sum_x > 0.0) {
                for (double& v : vals_x) {
                    v /= sum_x;
                }
            }

            if (isweak_bc_y[pid] == 1 && sum_y > 0.0) {
                for (double& v : vals_y) {
                    v /= sum_y;
                }
            }

            if (isweak_bc_x[pid] == 1) {
            // dot_u_x = (B_x * u)
            // then:
            // f_int_x += penalty_x * B_x^T * dot_u_x
            // f_ext_x += penalty_x * B_x^T * bc_x
            // K_x += penalty_x * (B_x^T * B_x)
                double dot_u_x = 0.0;
                for (size_t j = 0; j < vals_x.size(); ++j) {
                    dot_u_x += vals_x[j] * displacement[dof_ids_x[j]];
                }

                for (size_t i = 0; i < vals_x.size(); ++i) {
                    if (dof_ids_x[i] >= n_free) continue;
                    f_ext_penalty[dof_ids_x[i]] += penalty_x * vals_x[i] * bc_x_val_p;
                    f_int_penalty[dof_ids_x[i]] += penalty_x * vals_x[i] * dot_u_x;
                    for (size_t j = 0; j < vals_x.size(); ++j) {
                        double val = penalty_x * vals_x[i] * vals_x[j];
                        if (std::abs(val) > penalty_entry_drop_tol_) {
                            add_penalty_coeff(dof_ids_x[i], dof_ids_x[j], val);
                        }
                    }
                }
            }

            if (isweak_bc_y[pid] == 1) {
            // Same assembly for y-direction, independent from x block.
                double dot_u_y = 0.0;
                for (size_t j = 0; j < vals_y.size(); ++j) {
                    dot_u_y += vals_y[j] * displacement[dof_ids_y[j]];
                }

                for (size_t i = 0; i < vals_y.size(); ++i) {
                    if (dof_ids_y[i] >= n_free) continue;
                    f_ext_penalty[dof_ids_y[i]] += penalty_y * vals_y[i] * bc_y_val_p;
                    f_int_penalty[dof_ids_y[i]] += penalty_y * vals_y[i] * dot_u_y;
                    for (size_t j = 0; j < vals_y.size(); ++j) {
                        double val = penalty_y * vals_y[i] * vals_y[j];
                        if (std::abs(val) > penalty_entry_drop_tol_) {
                            add_penalty_coeff(dof_ids_y[i], dof_ids_y[j], val);
                        }
                    }
                }
            }
        }


    Eigen::SparseMatrix<double> K_penalty(dof_map.total_size, dof_map.total_size);
    K_penalty.setFromTriplets(penalty_triplets.begin(), penalty_triplets.end());
    Eigen::SparseMatrix<double> K_penalty_fc(dof_map.total_size, dof_map.total_size);
    K_penalty_fc.setFromTriplets(penalty_fc_triplets.begin(), penalty_fc_triplets.end());

    return std::make_tuple(f_ext_penalty, f_int_penalty, K_penalty, K_penalty_fc);
}
