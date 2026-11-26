#include "fixtures.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

namespace {

// Positions of the particles inside the cell (col, row), as fractions (s, t) of the cell:
// x = (col + s) hx, y = (row + t) hy. Empty for the cells left out of the domain.
std::vector<std::pair<double, double>> cell_fractions(const GridCase& c, int col, int row,
                                                      std::mt19937& random) {
    std::vector<std::pair<double, double>> f;
    switch (c.layout) {
        case Layout::uniform:
        case Layout::l_shaped:
            // the empty quadrant of the L-shaped domain
            if (c.layout == Layout::l_shaped && col >= c.nx / 2 && row >= c.ny / 2) break;
            for (int i = 0; i < c.n; ++i)
                for (int j = 0; j < c.n; ++j) f.emplace_back((i + 0.5) / c.n, (j + 0.5) / c.n);
            break;

        case Layout::near_nodes: {
            // a relative distance of 1e-9 from each corner: three shape functions ~ 1e-9
            const double d = 1e-9;
            f = {{d, d}, {1 - d, d}, {d, 1 - d}, {1 - d, 1 - d}};
            break;
        }

        case Layout::on_edges:
            // i / n with i = 0 puts particles on the left and bottom edges of every cell
            for (int i = 0; i < c.n; ++i)
                for (int j = 0; j < c.n; ++j)
                    f.emplace_back(static_cast<double>(i) / c.n, static_cast<double>(j) / c.n);
            break;

        case Layout::random: {
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            for (int k = 0; k < c.n * c.n; ++k) {
                const double s = unit(random);
                f.emplace_back(s, unit(random));
            }
            break;
        }
    }
    return f;
}

}  // namespace

// Name of a GridCase in the test output: its id.
std::string grid_case_name(const testing::TestParamInfo<GridCase>& info) {
    return info.param.id;
}

// Number of grid nodes, from quadgrid.
idx_t MpmSetup::num_nodes() const {
    return grid->num_global_nodes();
}

// x of a node: its column times the cell width.
double MpmSetup::node_x(idx_t node) const {
    const idx_t nodes_per_column = grid->num_rows() + 1;
    return static_cast<double>(node / nodes_per_column) * grid->hx();
}

// y of a node: its row times the cell height.
double MpmSetup::node_y(idx_t node) const {
    const idx_t nodes_per_column = grid->num_rows() + 1;
    return static_cast<double>(node % nodes_per_column) * grid->hy();
}

// Smallest cell side.
double MpmSetup::h_min() const {
    return std::min(grid->hx(), grid->hy());
}

// Build the grid and the particles through the same JSON constructors that main() uses on a
// DATA.json, so that the tests see the data exactly as a run does.
MpmSetup make_setup(const GridCase& c, const Material& m) {
    MpmSetup s;

    // grid: nx columns, ny rows of hx x hy cells, origin at (0, 0)
    s.grid_properties = {{"nx", c.nx}, {"ny", c.ny}, {"hx", c.hx}, {"hy", c.hy}};
    s.grid = std::make_unique<grid_t>(s.grid_properties);

    // particles, cell by cell; each one gets an equal share of its cell area as volume
    std::mt19937 random(20261110);   // fixed seed: the random layout is the same at every run
    std::vector<double> x, y, volume;
    for (int col = 0; col < c.nx; ++col)
        for (int row = 0; row < c.ny; ++row) {
            const auto fractions = cell_fractions(c, col, row, random);
            for (const auto& [fs, ft] : fractions) {
                x.push_back((col + fs) * c.hx);
                y.push_back((row + ft) * c.hy);
                volume.push_back(c.hx * c.hy / fractions.size());
            }
        }
    const auto num_particles = x.size();

    // particle properties: the same names as in a DATA.json, plus those main() adds
    auto all = [num_particles](double value) { return std::vector<double>(num_particles, value); };
    std::map<std::string, std::vector<double>> dprops;
    for (const char* name : {"Dux_p", "Duy_p", "H_p", "H_I_p", "H_II_p", "b_x_p", "b_y_p",
                             "eps_xx_p", "eps_yy_p", "gamma_xy_p", "sigma_xx_p", "sigma_yy_p",
                             "sigma_xy_p", "f_ext_x_p", "f_ext_y_p", "f_int_x_p", "f_int_y_p",
                             "f_ext_penalty_x_p", "f_ext_penalty_y_p", "f_int_penalty_x_p",
                             "f_int_penalty_y_p", "mom_x_p", "mom_y_p", "t_x_p", "t_y_p",
                             "ux_p", "uy_p", "vx_p", "vy_p", "F_xy_p", "F_yx_p",
                             "weak_bc_x_val", "weak_bc_y_val", "weak_bc_x_penalty_param",
                             "weak_bc_y_penalty_param"})
        dprops[name] = all(0.0);
    dprops["F_xx_p"] = all(1.0);       // deformation gradient F = I
    dprops["F_yy_p"] = all(1.0);
    dprops["ph_field_p"] = all(1.0);   // intact material
    dprops["V_p"] = volume;
    dprops["V0_p"] = volume;
    dprops["rho_p"] = all(m.rho);
    dprops["M_p"] = volume;
    for (double& mass : dprops["M_p"]) mass *= m.rho;
    dprops["Young_p"] = all(m.E);
    dprops["Poisson_p"] = all(m.nu);
    dprops["Gc_p"] = all(m.Gc);
    dprops["Gc_II_p"] = all(m.Gc);
    dprops["ell0_p"] = all(m.l0);
    dprops["k_p"] = all(m.k);

    // integer properties: no weak boundary condition, no label
    std::map<std::string, std::vector<int>> iprops;
    for (const char* name : {"weak_bc_x", "weak_bc_y", "labels", "is_load_probe"})
        iprops[name] = std::vector<int>(num_particles, 0);

    const nlohmann::json particles_json = {{"num_particles", num_particles}, {"x", x}, {"y", y},
                                           {"dprops", dprops}, {"iprops", iprops}};
    s.ptcls = std::make_unique<particles_t>(particles_json, *s.grid);
    s.ptcls->init_particle_mesh();   // particle -> cell connectivity, as at the start of a step

    // grid fields read by the assemblers, all zero
    const auto num_nodes = static_cast<size_t>(s.num_nodes());
    for (const char* name : {"Dux", "Duy", "M_g", "f_ext_x_g", "f_ext_y_g", "f_int_x_g",
                             "f_int_y_g", "f_ph_g", "mom_x_g", "mom_y_g", "ph_field_g",
                             "ux", "uy", "vx_g", "vy_g"})
        s.grid_vars[name].assign(num_nodes, 0.0);

    // no Dirichlet node
    s.bc_info["bc_x"].assign(num_nodes, 0);
    s.bc_info["bc_y"].assign(num_nodes, 0);
    return s;
}

// For every particle, mark the four nodes of the cell that contains it, found from its
// coordinates alone.
std::vector<char> nodes_of_occupied_cells(const MpmSetup& s) {
    const idx_t rows = s.grid->num_rows();
    std::vector<char> active(s.num_nodes(), 0);
    for (idx_t ip = 0; ip < s.ptcls->num_particles; ++ip) {
        const auto col = static_cast<idx_t>(std::floor(s.ptcls->x[ip] / s.grid->hx()));
        const auto row = static_cast<idx_t>(std::floor(s.ptcls->y[ip] / s.grid->hy()));
        // nodes of the cell: (row, col), (row + 1, col), (row, col + 1), (row + 1, col + 1)
        for (idx_t dc : {0, 1})
            for (idx_t dr : {0, 1}) active[(row + dr) + (col + dc) * (rows + 1)] = 1;
    }
    return active;
}
