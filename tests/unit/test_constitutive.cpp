// Constitutive law of ElasticityAssembler: degraded tangent D and history field.
//
// The reference is an independent, plain implementation of the spectral split
// (Miehe et al. 2010), written here with Eigen's symmetric eigensolver:
//
//   eps+ = V diag(<l1>, <l2>) V^T,   eps- = eps - eps+
//   sigma+ = lambda <tr eps> I + 2 mu eps+
//   sigma- = lambda (tr eps - <tr eps>) I + 2 mu eps-
//   sigma  = g(c) sigma+ + sigma-,   g(c) = (1 - k) c^2 + k
//
// and the tests check that the matrix D built by the code gives sigma = D eps, with
// eps = (exx, eyy, gamma_xy) and sigma = (sxx, syy, sxy) in Voigt notation.

#include <Eigen/Dense>
#include "ElasticityAssembler.h"
#include "fixtures.h"

namespace {

// ----------------------------------------------------------------------------------------
//  Reference implementation
// ----------------------------------------------------------------------------------------

// A 2D strain state in Voigt notation, with a name for the test output.
struct Strain {
    double exx, eyy, gxy;   // gxy is the engineering shear strain, 2 eps_xy
    const char* name;
};

// The strain as a symmetric 2x2 tensor; the off-diagonal entry is half the engineering shear.
Eigen::Matrix2d as_tensor(const Strain& s) {
    Eigen::Matrix2d eps;
    eps << s.exx, s.gxy / 2, s.gxy / 2, s.eyy;
    return eps;
}

// Tensile part eps+ = V diag(<l1>, <l2>) V^T, from the eigen-decomposition of the strain.
Eigen::Matrix2d tensile_part(const Strain& s) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(as_tensor(s));
    const Eigen::Matrix2d V = eig.eigenvectors();
    // Macaulay brackets <l> = max(l, 0) on the principal strains
    const Eigen::Vector2d positive_eigenvalues = eig.eigenvalues().cwiseMax(0.0);
    return V * positive_eigenvalues.asDiagonal() * V.transpose();
}

// The two Lame parameters.
struct Lame {
    double lambda, mu;
};

// Lame parameters from E and nu; in plane stress lambda is replaced by 2 lambda mu / (lambda + 2 mu).
Lame lame_parameters(double E, double nu, bool plane_stress) {
    double lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
    const double mu = E / (2 * (1 + nu));
    if (plane_stress) lambda = 2 * lambda * mu / (lambda + 2 * mu);
    return {lambda, mu};
}

// Degraded stress sigma = g sigma+ + sigma-, returned in Voigt notation (sxx, syy, sxy).
Eigen::Vector3d reference_stress(const Strain& s, const Lame& lame, double g) {
    const Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
    const Eigen::Matrix2d eps = as_tensor(s);
    const Eigen::Matrix2d eps_plus = tensile_part(s);
    const Eigen::Matrix2d eps_minus = eps - eps_plus;
    const double tr = eps.trace();

    // the volumetric part goes to sigma+ under expansion, to sigma- under compression
    const Eigen::Matrix2d sigma_plus = lame.lambda * std::max(tr, 0.0) * I + 2 * lame.mu * eps_plus;
    const Eigen::Matrix2d sigma_minus = lame.lambda * std::min(tr, 0.0) * I + 2 * lame.mu * eps_minus;
    const Eigen::Matrix2d sigma = g * sigma_plus + sigma_minus;
    return {sigma(0, 0), sigma(1, 1), sigma(0, 1)};
}

// ----------------------------------------------------------------------------------------
//  The cases
// ----------------------------------------------------------------------------------------

// Strain states covering the branches of the code: diagonal strains (with the larger
// eigenvalue on either axis), shear, mixed signs, and repeated eigenvalues.
const std::vector<Strain> strains = {
    {1e-3, 0.0, 0.0, "uniaxial_x"},
    {0.0, 1e-3, 0.0, "uniaxial_y"},                  // diagonal, with exx < eyy
    {-2e-3, 1e-3, 0.0, "diagonal_mixed_sign"},
    {0.0, 0.0, 2e-3, "pure_shear"},
    {1e-3, -5e-4, 7e-4, "general"},
    {2e-3, -3e-3, 1e-3, "tension_compression"},
    {1e-3, 1e-3, 0.0, "hydrostatic_tension"},        // repeated eigenvalues
    {-1e-3, -1e-3, 0.0, "hydrostatic_compression"},  // repeated eigenvalues
    {-2e-3, -1e-3, 5e-4, "compression_shear"},
};

// A value of the phase field, with a name for the test output.
struct Damage {
    double c;   // phase field: 1 intact, 0 broken
    const char* name;
};

// c = 1 takes the undegraded branch of the code (isotropic D), the others the spectral split.
const std::vector<Damage> damages = {{1.0, "intact"}, {0.5, "half_damaged"}, {0.0, "broken"}};

// One test case: a strain, a damage, and plane stress or plane strain.
struct Case {
    Strain strain;
    Damage damage;
    bool plane_stress;
};

// Every combination of strain, damage and plane stress/strain.
std::vector<Case> all_cases() {
    std::vector<Case> cases;
    for (const auto& strain : strains)
        for (const auto& damage : damages)
            for (bool plane_stress : {false, true})
                cases.push_back({strain, damage, plane_stress});
    return cases;
}

// Name of a case, e.g. uniaxial_y_half_damaged_plane_strain.
std::string name_of(const Case& c) {
    return std::string(c.strain.name) + "_" + c.damage.name +
           (c.plane_stress ? "_plane_stress" : "_plane_strain");
}

// Name of a case in the list of tests.
std::string case_name(const testing::TestParamInfo<Case>& info) {
    return name_of(info.param);
}

// How GoogleTest prints a case or a strain in a failure message, instead of raw bytes.
void PrintTo(const Case& c, std::ostream* os) {
    *os << name_of(c);
}
void PrintTo(const Strain& s, std::ostream* os) {
    *os << s.name << " (exx " << s.exx << ", eyy " << s.eyy << ", gxy " << s.gxy << ")";
}

// ----------------------------------------------------------------------------------------
//  The code under test
// ----------------------------------------------------------------------------------------

// D computed by ElasticityAssembler for one particle with the given strain and phase field.
Eigen::Matrix3d tangent_from_code(const Strain& s, double c, bool plane_stress) {
    MpmSetup setup = make_setup({1, 1, 1.0, 1.0, Layout::uniform, 1, "single_particle"});
    setup.ptcls->dprops.at("ph_field_p")[0] = c;

    // the strain is passed explicitly, as in the inner iterations of main()
    ParticleStrainState strain(1);
    strain.exx[0] = s.exx;
    strain.eyy[0] = s.eyy;
    strain.gxy[0] = s.gxy;

    ElasticityAssembler assembler;
    std::vector<Eigen::Matrix3d> D;
    assembler.compute_constitutive_matrices(*setup.ptcls, &strain, plane_stress, D);
    return D.at(0);
}

// Degradation g(c) = (1 - k) c^2 + k, with the k of the fixture material.
double degradation(double c) {
    const double k = unit_material.k;
    return (1 - k) * c * c + k;
}

// The strain as the Voigt vector (exx, eyy, gamma_xy) that D multiplies.
Eigen::Vector3d voigt(const Strain& s) {
    return {s.exx, s.eyy, s.gxy};
}

}  // namespace

// ----------------------------------------------------------------------------------------
//  Tangent D
// ----------------------------------------------------------------------------------------

// Parameterized over all_cases(): one test per strain, damage and plane stress/strain.
class Constitutive : public testing::TestWithParam<Case> {};

// sigma = D eps must be the stress of the spectral split, for every case.
TEST_P(Constitutive, StressMatchesSpectralSplit) {
    const Case& c = GetParam();
    const Eigen::Matrix3d D = tangent_from_code(c.strain, c.damage.c, c.plane_stress);
    const Lame lame = lame_parameters(unit_material.E, unit_material.nu, c.plane_stress);

    const Eigen::Vector3d sigma = D * voigt(c.strain);
    const Eigen::Vector3d expected = reference_stress(c.strain, lame, degradation(c.damage.c));

    EXPECT_LE((sigma - expected).norm(), 1e-10 * expected.norm())
        << "sigma    = " << sigma.transpose() << "\n"
        << "expected = " << expected.transpose();
}

// D is the Hessian of the energy, hence symmetric; a non-symmetric D also makes Cholesky fail.
TEST_P(Constitutive, TangentIsSymmetric) {
    const Case& c = GetParam();
    const Eigen::Matrix3d D = tangent_from_code(c.strain, c.damage.c, c.plane_stress);
    EXPECT_LE((D - D.transpose()).norm(), 1e-12 * D.norm()) << D;
}

INSTANTIATE_TEST_SUITE_P(Strains, Constitutive, testing::ValuesIn(all_cases()), case_name);

// Under a strain with no tensile part the material does not feel the damage: the stress of
// a broken particle is the stress of an intact one.
TEST(Compression, IsNotDegraded) {
    for (const Strain& s : {Strain{-1e-3, -1e-3, 0.0, "hydrostatic"},
                            Strain{-2e-3, -1e-3, 5e-4, "with_shear"}}) {
        // guard: the case must really be fully compressive
        ASSERT_EQ(tensile_part(s).norm(), 0.0) << s.name << " is not fully compressive";

        const Eigen::Vector3d intact = tangent_from_code(s, 1.0, false) * voigt(s);
        const Eigen::Vector3d broken = tangent_from_code(s, 0.0, false) * voigt(s);
        EXPECT_LE((broken - intact).norm(), 1e-12 * intact.norm()) << s.name;
    }
}

// ----------------------------------------------------------------------------------------
//  History field
// ----------------------------------------------------------------------------------------
//
//   psi+ = psi_I + psi_II,  psi_I = lambda/2 <tr eps>^2 (mode I),  psi_II = mu tr(eps+^2) (mode II)
//
// H takes psi+ when it grows; its two components are those of the step at which the total
// was largest (Zhang et al. 2017).

// Parameterized over the strains; plane strain only, the split of psi+ does not depend on it.
class History : public testing::TestWithParam<Strain> {
protected:
    // History computed by the code for the strain of the case, starting from the given
    // committed history (H_p, H_I_p, H_II_p of the particle).
    ParticleHistoryState history_from_code(double H, double H_I, double H_II) {
        MpmSetup setup = make_setup({1, 1, 1.0, 1.0, Layout::uniform, 1, "single_particle"});
        setup.ptcls->dprops.at("H_p")[0] = H;
        setup.ptcls->dprops.at("H_I_p")[0] = H_I;
        setup.ptcls->dprops.at("H_II_p")[0] = H_II;

        ParticleStrainState strain(1);
        strain.exx[0] = GetParam().exx;
        strain.eyy[0] = GetParam().eyy;
        strain.gxy[0] = GetParam().gxy;

        ElasticityAssembler assembler;
        ParticleHistoryState history(1);
        assembler.compute_History_Field(*setup.ptcls, strain, false, history);
        return history;
    }
};

// From a zero history, H is the tensile energy of the strain, split into its two modes.
TEST_P(History, StartingFromZeroIsTheTensileEnergy) {
    const Strain& s = GetParam();
    const Lame lame = lame_parameters(unit_material.E, unit_material.nu, false);

    // reference energies
    const double tr_plus = std::max(s.exx + s.eyy, 0.0);
    const Eigen::Matrix2d eps_plus = tensile_part(s);
    const double psi_I = lame.lambda / 2 * tr_plus * tr_plus;
    const double psi_II = lame.mu * (eps_plus * eps_plus).trace();

    const ParticleHistoryState h = history_from_code(0.0, 0.0, 0.0);

    // relative tolerance; the floor covers the purely compressive cases, where psi+ = 0
    const double tol = 1e-10 * std::max(psi_I + psi_II, 1e-30);
    EXPECT_NEAR(h.h_I[0], psi_I, tol);
    EXPECT_NEAR(h.h_II[0], psi_II, tol);
    EXPECT_NEAR(h.h[0], psi_I + psi_II, tol);
}

// Irreversibility: a committed history larger than psi+ is kept, components included.
TEST_P(History, NeverDecreases) {
    // a committed history far above the energy of any of the strains
    const ParticleHistoryState h = history_from_code(1.0, 0.25, 0.75);
    EXPECT_EQ(h.h[0], 1.0);
    EXPECT_EQ(h.h_I[0], 0.25);
    EXPECT_EQ(h.h_II[0], 0.75);
}

INSTANTIATE_TEST_SUITE_P(Strains, History, testing::ValuesIn(strains),
                         [](const auto& info) { return std::string(info.param.name); });
