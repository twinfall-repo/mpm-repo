// Energies of the transient runs (energies.csv): elastic, fracture, external work.

#include <cmath>
#include "ElasticityAssembler.h"
#include "fixtures.h"
#include "utils.h"

namespace {

// Unit square, 4 x 4 cells, 2 x 2 particles per cell: total volume 1.
MpmSetup unit_square() {
    return make_setup({4, 4, 0.25, 0.25, Layout::uniform, 2, "unit_square"});
}

}  // namespace

// The elastic energy is g psi+ + psi-, with the stress computed by the code. Uniform strain with
// principal strains of opposite sign and nonzero shear, so both parts of the split are active.
TEST(Energies, ElasticMatchesSpectralSplit) {
    auto s = unit_square();
    const double exx = 2e-3, eyy = -3e-3, gxy = 1e-3, c = 0.5;
    ParticleStrainState strain(s.ptcls->num_particles);
    strain.exx.assign(s.ptcls->num_particles, exx);
    strain.eyy.assign(s.ptcls->num_particles, eyy);
    strain.gxy.assign(s.ptcls->num_particles, gxy);
    s.ptcls->dprops.at("ph_field_p").assign(s.ptcls->num_particles, c);

    ElasticityAssembler assembler;
    std::vector<Eigen::Matrix3d> D;
    ParticleStressState stress;
    assembler.compute_constitutive_matrices(*s.ptcls, &strain, false, D);
    assembler.compute_stress(*s.ptcls, strain, D, stress);
    s.ptcls->dprops.at("eps_xx_p") = strain.exx;
    s.ptcls->dprops.at("eps_yy_p") = strain.eyy;
    s.ptcls->dprops.at("gamma_xy_p") = strain.gxy;
    s.ptcls->dprops.at("sigma_xx_p") = stress.sxx;
    s.ptcls->dprops.at("sigma_yy_p") = stress.syy;
    s.ptcls->dprops.at("sigma_xy_p") = stress.sxy;

    const auto& m = unit_material;
    const double lambda = m.E * m.nu / ((1 + m.nu) * (1 - 2 * m.nu)), mu = m.E / (2 * (1 + m.nu));
    const double tr = exx + eyy, r = std::hypot(exx - eyy, gxy);
    const double e1 = 0.5 * (tr + r), e2 = 0.5 * (tr - r);   // e1 > 0 > e2, tr < 0
    const double psi_plus = mu * e1 * e1;
    const double psi_minus = 0.5 * lambda * tr * tr + mu * e2 * e2;
    const double expected = ((1 - m.k) * c * c + m.k) * psi_plus + psi_minus;

    const auto B = assembler.compute_B_matrices(*s.ptcls);
    const auto e = compute_internal_energies(*s.ptcls, s.grid_vars, B, false);
    EXPECT_NEAR(e.elastic, expected, 1e-12 * expected);
    EXPECT_EQ(e.fracture, 0.0);
}

// Linear c = 0.2 + 0.3 x + 0.4 y: the gradient is exact, (1 - c)^2 is summed at the particles.
TEST(Energies, FractureOfLinearPhaseField) {
    auto s = unit_square();
    const auto& m = unit_material;
    auto c = [](double x, double y) { return 0.2 + 0.3 * x + 0.4 * y; };
    for (idx_t n = 0; n < s.num_nodes(); ++n)
        s.grid_vars.at("ph_field_g")[n] = c(s.node_x(n), s.node_y(n));

    double expected = 0.0;
    for (idx_t ip = 0; ip < s.ptcls->num_particles; ++ip) {
        const double c_p = c(s.ptcls->x[ip], s.ptcls->y[ip]);
        s.ptcls->dprops.at("ph_field_p")[ip] = c_p;
        expected += s.ptcls->dprops.at("V_p")[ip] * m.Gc
                  * ((1 - c_p) * (1 - c_p) / (4 * m.l0) + m.l0 * (0.3 * 0.3 + 0.4 * 0.4));
    }

    ElasticityAssembler assembler;
    const auto B = assembler.compute_B_matrices(*s.ptcls);
    const auto e = compute_internal_energies(*s.ptcls, s.grid_vars, B, true);
    EXPECT_NEAR(e.fracture, expected, 1e-12 * expected);
    EXPECT_EQ(e.elastic, 0.0);
}

// With no internal force, the work of a step is the change of the nodal kinetic energy.
TEST(Energies, WorkEqualsKineticEnergyChange) {
    auto s = unit_square();
    const double dt = 0.1;
    const std::size_t n = s.num_nodes();
    std::vector<double> vx_old(n), vy_old(n);
    double dE = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double mass = 1.0 + 0.1 * i;
        vx_old[i] = 0.3 * i;
        vy_old[i] = -0.2;
        const double fx = 2.0 - i, fy = 0.5 * i;
        s.grid_vars.at("f_ext_x_g")[i] = fx;
        s.grid_vars.at("f_ext_y_g")[i] = fy;
        const double vx = vx_old[i] + dt * fx / mass, vy = vy_old[i] + dt * fy / mass;
        s.grid_vars.at("vx_g")[i] = vx;
        s.grid_vars.at("vy_g")[i] = vy;
        dE += 0.5 * mass * (vx * vx + vy * vy - vx_old[i] * vx_old[i] - vy_old[i] * vy_old[i]);
    }
    EXPECT_NEAR(external_work_increment(s.grid_vars, vx_old, vy_old, dt), dE, 1e-12 * std::abs(dE));
}
