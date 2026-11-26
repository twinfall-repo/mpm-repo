// Patch tests: properties that the discretization must satisfy exactly (up to round-off) on any
// grid, whatever the number and position of the particles. Each one runs on all the grids of
// grid_cases (fixtures.h). The fixture grids have no Dirichlet nodes, so every node carries two
// free DOFs and K is the pure stiffness, singular with the rigid modes as kernel.
//
// If one of these fails, the error is in the building blocks (shape functions, B matrices,
// assembly, p2g / g2p), not in the model.

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include "ElasticityAssembler.h"
#include "PhaseFieldAssembler.h"
#include "fixtures.h"

namespace {

// Parameterized over grid_cases. Each test gets a fresh setup, its B matrices and its
// elasticity DOF map.
class Patch : public testing::TestWithParam<GridCase> {
protected:
    // Build the setup, the B matrices of its particles and the DOF map (all nodes free).
    void SetUp() override {
        s = make_setup(GetParam());
        B = elasticity.compute_B_matrices(*s.ptcls);
        // no screening of the under-supported nodes: every node is active
        const std::vector<double> nodal_volume_unused(s.num_nodes(), 0.0);
        dofs = elasticity.compute_elasticity_dof_mapping(*s.ptcls, s.bc_info, {},
                                                         nodal_volume_unused, 0.0);
    }

    // DOF vector of the nodal displacement field u(x, y) = (ux(x, y), uy(x, y))
    template <typename UX, typename UY>
    Eigen::VectorXd dofs_of(UX ux, UY uy) {
        // fill a copy of the grid fields node by node, then map it to the DOF ordering
        auto fields = s.grid_vars;
        for (idx_t n = 0; n < s.num_nodes(); ++n) {
            fields["ux"][n] = ux(s.node_x(n), s.node_y(n));
            fields["uy"][n] = uy(s.node_x(n), s.node_y(n));
        }
        return elasticity.map_gridvar_to_dof_vec(fields, "ux", 0, dofs) +
               elasticity.map_gridvar_to_dof_vec(fields, "uy", 1, dofs);
    }

    // Stiffness of the intact material (phase field 1 on every particle, as in the fixture);
    // also fills D, used by the tests that compute stresses
    Eigen::SparseMatrix<double> intact_stiffness() {
        elasticity.compute_constitutive_matrices(*s.ptcls, nullptr, false, D);
        const double no_regularization = 0.0;
        return elasticity.assemble_global_stiffness_matrix(*s.ptcls, B, D, dofs, no_regularization)
            .first;
    }

    MpmSetup s;
    ElasticityAssembler elasticity;
    particle_Bmatrices B;
    ElasticityDOFMapping dofs;
    std::vector<Eigen::Matrix3d> D;
};

}  // namespace

// Partition of unity, sum_I N_I = 1, differentiated: sum_I grad N_I = 0 at every particle.
// Fails if a B matrix takes the gradient of the wrong node or of the wrong cell.
TEST_P(Patch, ShapeGradientsSumToZero) {
    // the gradients scale as 1 / h
    const double h = s.h_min();
    for (idx_t ip = 0; ip < s.ptcls->num_particles; ++ip) {
        double sum_dN_dx = 0.0, sum_dN_dy = 0.0;
        for (const auto& node : B[ip]) {
            sum_dN_dx += node.matrix(0, 0);
            sum_dN_dy += node.matrix(1, 1);
        }
        EXPECT_NEAR(sum_dN_dx, 0.0, 1e-12 / h) << "particle " << ip;
        EXPECT_NEAR(sum_dN_dy, 0.0, 1e-12 / h) << "particle " << ip;
    }
}

// Bilinear shape functions reproduce linear fields exactly, so a linear displacement u = A x on
// the nodes gives the same constant strain at every particle:
//   eps_xx = A00,  eps_yy = A11,  gamma_xy = A01 + A10.
TEST_P(Patch, LinearDisplacementGivesConstantStrain) {
    const double A00 = 1e-3, A01 = 4e-4, A10 = -2e-4, A11 = -5e-4;
    for (idx_t n = 0; n < s.num_nodes(); ++n) {
        const double x = s.node_x(n), y = s.node_y(n);
        s.grid_vars["Dux"][n] = A00 * x + A01 * y;
        s.grid_vars["Duy"][n] = A10 * x + A11 * y;
    }

    // the committed strain of the fixture is zero, so the strain is the increment alone
    ParticleStrainState strain(s.ptcls->num_particles);
    elasticity.compute_strain(s.grid_vars, *s.ptcls, B, strain);

    // round-off relative to the size of the strain
    const double tol = 1e-12 * 1e-3;
    for (idx_t ip = 0; ip < s.ptcls->num_particles; ++ip) {
        EXPECT_NEAR(strain.exx[ip], A00, tol) << "particle " << ip;
        EXPECT_NEAR(strain.eyy[ip], A11, tol) << "particle " << ip;
        EXPECT_NEAR(strain.gxy[ip], A01 + A10, tol) << "particle " << ip;
    }
}

// K = sum_p V_p B_p^T D_p B_p with D_p symmetric (checked in test_constitutive.cpp).
// Fails if a block of K lands in the wrong rows or columns.
TEST_P(Patch, StiffnessIsSymmetric) {
    const auto K = intact_stiffness();
    const Eigen::SparseMatrix<double> Kt = K.transpose();
    EXPECT_LE((K - Kt).norm(), 1e-12 * K.norm());
}

// Rigid motions produce no strain, hence no force: the two translations and the infinitesimal
// rotation u = (-y, x) are in the kernel of K.
TEST_P(Patch, RigidModesAreInTheKernel) {
    const auto K = intact_stiffness();
    const auto zero = [](double, double) { return 0.0; };
    const auto one = [](double, double) { return 1.0; };

    const Eigen::VectorXd translation_x = dofs_of(one, zero);
    const Eigen::VectorXd translation_y = dofs_of(zero, one);
    const Eigen::VectorXd rotation = dofs_of([](double, double y) { return -y; },
                                             [](double x, double) { return x; });

    for (const Eigen::VectorXd* u : {&translation_x, &translation_y, &rotation})
        EXPECT_LE((K * *u).norm(), 1e-12 * K.norm() * u->norm());
}

// The two routes to the internal forces of a linear elastic body must agree for any u:
//   matrix route: K u
//   particle route: strain eps_p = B_p u, stress sigma_p = D_p eps_p, f = sum_p V_p B_p^T sigma_p
// The first is what the solver uses, the second gives the residual: if they differ, Newton
// iterations cannot converge.
TEST_P(Patch, InternalForcesAreStiffnessTimesDisplacement) {
    const auto K = intact_stiffness();
    const Eigen::VectorXd u = dofs_of([](double x, double y) { return std::sin(3 * x) * y; },
                                      [](double x, double y) { return x * x - y; });

    // particle route
    elasticity.map_dof_vec_to_gridvar(u, s.grid_vars, "Dux", 0, dofs);
    elasticity.map_dof_vec_to_gridvar(u, s.grid_vars, "Duy", 1, dofs);
    ParticleStrainState strain(s.ptcls->num_particles);
    ParticleStressState stress(s.ptcls->num_particles);
    elasticity.compute_strain(s.grid_vars, *s.ptcls, B, strain);
    elasticity.compute_stress(*s.ptcls, strain, D, stress);
    const Eigen::VectorXd f_particles =
        elasticity.compute_internal_forces(*s.ptcls, stress, B, s.grid_vars, dofs);

    // matrix route
    const Eigen::VectorXd f_matrix = K * u;

    EXPECT_LE((f_particles - f_matrix).norm(), 1e-12 * f_matrix.norm());
}

// p2g distributes each particle mass with weights N_I(x_p) that sum to one, so the total mass
// on the grid is the total particle mass.
TEST_P(Patch, P2gConservesMass) {
    s.ptcls->p2g(s.grid_vars, {"M_p"}, {"M_g"});

    double particle_mass = 0.0, grid_mass = 0.0;
    for (double m : s.ptcls->dprops.at("M_p")) particle_mass += m;
    for (double m : s.grid_vars.at("M_g")) grid_mass += m;

    EXPECT_NEAR(grid_mass, particle_mass, 1e-14 * particle_mass);
}

// g2p interpolates with the bilinear shape functions, exact for linear fields: a linear field on
// the nodes is reproduced at every particle. g2p overwrites the particle value (it does not
// accumulate), so no reset is needed before calling it.
TEST_P(Patch, G2pReproducesLinearFields) {
    const auto field = [](double x, double y) { return 0.3 + 2.0 * x - 1.5 * y; };
    for (idx_t n = 0; n < s.num_nodes(); ++n)
        s.grid_vars["ph_field_g"][n] = field(s.node_x(n), s.node_y(n));

    s.ptcls->g2p(s.grid_vars, {"ph_field_g"}, {"ph_field_p"});

    const auto& c = s.ptcls->dprops.at("ph_field_p");
    for (idx_t ip = 0; ip < s.ptcls->num_particles; ++ip) {
        const double expected = field(s.ptcls->x[ip], s.ptcls->y[ip]);
        // round-off relative to the field, which grows with the size of the domain
        EXPECT_NEAR(c[ip], expected, 1e-12 * std::max(1.0, std::abs(expected)))
            << "particle " << ip << " at (" << s.ptcls->x[ip] << ", " << s.ptcls->y[ip] << ")";
    }
}

// Without history (H = 0) the phase field equation
//   (c, v) + 4 l0^2 (grad c, grad v) = (1, v)   for all v
// has the solution c = 1 (intact material): the gradient term vanishes on a constant, and the
// mass term with c = 1 is exactly the right-hand side. Discretely, K * 1 = F.
TEST_P(Patch, PhaseFieldWithoutHistoryIsIntact) {
    PhaseFieldAssembler phase_field;
    const auto pf_dofs = phase_field.compute_phasefield_dof_mapping(*s.ptcls);

    // right-hand side F_I = sum_p N_I(x_p) V_p, as assembled in main.cpp
    s.ptcls->p2g(s.grid_vars, {"V_p"}, {"f_ph_g"});
    const Eigen::VectorXd F = phase_field.map_gridvar_to_dof_vec(s.grid_vars, "f_ph_g", pf_dofs);

    const ParticleHistoryState* history_from_dprops = nullptr;   // H_I_p = H_II_p = 0
    const auto K = phase_field.assemble_matrix(*s.ptcls, s.grid_vars, pf_dofs,
                                               history_from_dprops, 0.0);

    const Eigen::SparseMatrix<double> Kt = K.transpose();
    EXPECT_LE((K - Kt).norm(), 1e-12 * K.norm()) << "phase-field matrix not symmetric";

    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(pf_dofs.total_size);
    EXPECT_LE((K * ones - F).norm(), 1e-12 * F.norm());
}

INSTANTIATE_TEST_SUITE_P(Grids, Patch, testing::ValuesIn(grid_cases), grid_case_name);
