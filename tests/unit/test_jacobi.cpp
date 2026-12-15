// Jacobi solver of the phase field (phasefield_solver = "jacobi").

#include <cmath>
#include "PhaseFieldAssembler.h"
#include "PhaseFieldJacobi.h"
#include "fixtures.h"

namespace {

// Unit square, 4 x 4 cells, 2 x 2 particles per cell, nodal mass computed, c = 1 on every node,
// history varying in space.
struct JacobiSetup {
    MpmSetup s = make_setup({4, 4, 0.25, 0.25, Layout::uniform, 2, "unit_square"});
    ParticleHistoryState H{s.ptcls->num_particles};
    JacobiSetup() {
        auto& p = *s.ptcls;
        s.grid_vars["M_g"].assign(s.num_nodes(), 0.0);
        p.p2g(s.grid_vars, {"M_p"}, {"M_g"});
        s.grid_vars["ph_field_g"].assign(s.num_nodes(), 1.0);
        for (idx_t ip = 0; ip < p.num_particles; ++ip) {
            const double psi = p.dprops.at("Gc_p")[ip] / p.dprops.at("ell0_p")[ip];
            H.h_I[ip] = 0.3 * psi * p.x[ip];
            H.h_II[ip] = 0.1 * psi * p.y[ip];
            H.h[ip] = H.h_I[ip] + H.h_II[ip];
        }
    }
    std::vector<double>& c() { return s.grid_vars.at("ph_field_g"); }
};

}  // namespace

// One sweep is c + omega (f - K c) / diag(K), limited to [0, c], with the K of the direct solver.
TEST(Jacobi, SweepMatchesAssembledMatrix) {
    JacobiSetup t;
    auto& p = *t.s.ptcls;
    for (idx_t n = 0; n < t.s.num_nodes(); ++n) t.c()[n] = 0.6 + 0.4 * std::cos(7.0 * n);
    const auto c0 = t.c();

    PhaseFieldAssembler assembler;
    const auto map = assembler.compute_phasefield_dof_mapping(p);
    const auto K = assembler.assemble_matrix(p, t.s.grid_vars, map, &t.H);
    t.s.grid_vars["f"].assign(t.s.num_nodes(), 0.0);
    p.p2g(t.s.grid_vars, {"V_p"}, {"f"});
    const Eigen::VectorXd f = assembler.map_gridvar_to_dof_vec(t.s.grid_vars, "f", map);
    const Eigen::VectorXd c_dof = assembler.map_gridvar_to_dof_vec(t.s.grid_vars, "ph_field_g", map);
    const Eigen::VectorXd r = f - K * c_dof;

    jacobi_sweeps(p, t.s.grid_vars, t.H, 1, 0.8);
    int n_limited = 0;
    for (idx_t n = 0; n < t.s.num_nodes(); ++n) {
        const idx_t i = map.pivot[n] - 1;
        const double c_free = c0[n] + 0.8 * r[i] / K.coeff(i, i);
        if (c_free > c0[n] || c_free < 0.0) ++n_limited;
        EXPECT_NEAR(t.c()[n], std::max(0.0, std::min(c_free, c0[n])), 1e-12);
    }
    EXPECT_GT(n_limited, 0);
    EXPECT_LT(n_limited, t.s.num_nodes());
}

// From c = 1 many sweeps with a fixed history reach the solution of the direct solver.
TEST(Jacobi, ConvergesToDirectSolution) {
    JacobiSetup t;
    auto& p = *t.s.ptcls;
    PhaseFieldAssembler assembler;
    const auto map = assembler.compute_phasefield_dof_mapping(p);
    const auto K = assembler.assemble_matrix(p, t.s.grid_vars, map, &t.H);
    t.s.grid_vars["f"].assign(t.s.num_nodes(), 0.0);
    p.p2g(t.s.grid_vars, {"V_p"}, {"f"});
    const Eigen::VectorXd f = assembler.map_gridvar_to_dof_vec(t.s.grid_vars, "f", map);
    const Eigen::VectorXd c = Eigen::MatrixXd(K).ldlt().solve(f);

    jacobi_sweeps(p, t.s.grid_vars, t.H, 5000, 0.8);
    for (idx_t n = 0; n < t.s.num_nodes(); ++n)
        EXPECT_NEAR(t.c()[n], c[map.pivot[n] - 1], 1e-8);
}

// Nodes without mass keep their value.
TEST(Jacobi, NodesWithoutMassAreNotUpdated) {
    JacobiSetup t;
    t.s.grid_vars.at("M_g")[0] = 0.0;
    t.c()[0] = 0.9;
    jacobi_sweeps(*t.s.ptcls, t.s.grid_vars, t.H, 3, 0.8);
    EXPECT_EQ(t.c()[0], 0.9);
    EXPECT_LT(t.c().back(), 1.0);
}

// Fresh run: c = 1 everywhere. Restart: only the massless nodes left at 0 are set to 1.
TEST(Jacobi, InitialNodalField) {
    std::map<std::string, std::vector<double>> g{{"M_g", {0.0, 0.0, 1.0, 1.0}},
                                                 {"ph_field_g", {0.0, 0.7, 0.0, 0.5}}};
    auto fresh = g;
    init_jacobi_phase_field(fresh, 4, false);
    EXPECT_EQ(fresh.at("ph_field_g"), std::vector<double>(4, 1.0));
    init_jacobi_phase_field(g, 4, true);
    EXPECT_EQ(g.at("ph_field_g"), (std::vector<double>{1.0, 0.7, 0.0, 0.5}));
}
