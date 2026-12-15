#include "PhaseFieldJacobi.h"
#include <algorithm>
#include <cmath>

namespace {
// A node is updated if its mass exceeds mass_tol * particle mass and D exceeds diag_tol * cell area
constexpr double mass_tol = 1e-15;
constexpr double diag_tol = 6.4e-11;   // 1e-12 mm^2 at h = 0.125 mm
}  // namespace

void init_jacobi_phase_field(
    std::map<std::string, std::vector<double>>& grid_vars, size_t num_nodes, bool is_restart) {

    auto& c_g = grid_vars["ph_field_g"];
    if (!is_restart) {
        c_g.assign(num_nodes, 1.0);
        return;
    }
    const auto& M_g = grid_vars.at("M_g");
    for (size_t n = 0; n < num_nodes; ++n)
        if (M_g[n] == 0.0 && c_g[n] == 0.0) c_g[n] = 1.0;
}

void jacobi_sweeps(
    const particles_t& p,
    std::map<std::string, std::vector<double>>& grid_vars,
    const ParticleHistoryState& history_state,
    int n_sweeps,
    double omega) {

    using idx_t = particles_t::idx_t;
    const auto& V_p = p.dprops.at("V_p");
    const auto& M_p = p.dprops.at("M_p");
    const auto& ell0_p = p.dprops.at("ell0_p");
    const auto& k_p = p.dprops.at("k_p");
    const auto& Gc_p = p.dprops.at("Gc_p");
    const auto& Gc_II_p = p.dprops.at("Gc_II_p");
    const auto& M_g = grid_vars.at("M_g");
    auto& c_g = grid_vars.at("ph_field_g");

    const double M_min = mass_tol * *std::min_element(M_p.begin(), M_p.end());
    const double D_min = diag_tol * p.grid.hx() * p.grid.hy();

    std::vector<double> R(c_g.size()), D(c_g.size());
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        std::fill(R.begin(), R.end(), 0.0);
        std::fill(D.begin(), D.end(), 0.0);

        for (idx_t ip = 0; ip < p.num_particles; ++ip) {
            const double l0 = ell0_p[ip];
            const double F_p = 1.0 + 4.0 * l0 * (1.0 - k_p[ip])
                * (history_state.h_I[ip] / Gc_p[ip] + history_state.h_II[ip] / Gc_II_p[ip]);
            const double grad_coef = 4.0 * l0 * l0;

            // c and its gradient at the particle, from the nodal c of the previous sweep
            const auto icell = p.grid[p.ptcl_to_grd[ip]];
            double N[4], dNdx[4], dNdy[4];
            double c = 0.0, dcdx = 0.0, dcdy = 0.0;
            for (int i = 0; i < 4; ++i) {
                N[i] = icell.shp(p.x[ip], p.y[ip], i);
                dNdx[i] = icell.shg(p.x[ip], p.y[ip], 0, i);
                dNdy[i] = icell.shg(p.x[ip], p.y[ip], 1, i);
                const double c_i = c_g[icell.gt(i)];
                c += N[i] * c_i;
                dcdx += dNdx[i] * c_i;
                dcdy += dNdy[i] * c_i;
            }

            for (int i = 0; i < 4; ++i) {
                const idx_t n = icell.gt(i);
                R[n] += (N[i] - F_p * N[i] * c
                         - grad_coef * (dcdx * dNdx[i] + dcdy * dNdy[i])) * V_p[ip];
                D[n] += (F_p * N[i] * N[i]
                         + grad_coef * (dNdx[i] * dNdx[i] + dNdy[i] * dNdy[i])) * V_p[ip];
            }
        }

        for (size_t n = 0; n < c_g.size(); ++n) {
            if (!(M_g[n] > M_min && D[n] > D_min)) continue;
            const double c_new = c_g[n] + omega * R[n] / D[n];
            if (std::isfinite(c_new)) c_g[n] = std::max(0.0, std::min(c_new, c_g[n]));
        }
    }
}
