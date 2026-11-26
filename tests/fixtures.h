#pragma once
// Test fixtures, the C++ counterpart of a pytest conftest.py: small grids, particles and
// materials built in memory, with the same fields as a DATA.json, and the parameter lists that
// the parameterized tests run over (INSTANTIATE_TEST_SUITE_P), each with a readable name.
//
// A setup is cheap (a few cells, a few particles), so every test builds its own and may modify
// it: tests never share state.

#include <gtest/gtest.h>
#include <json.hpp>
#include <particles.h>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <vector>
#include "DofMapping.h"

using grid_t = quadgrid_t<std::vector<double>>;
using idx_t = dof::idx_t;

// Where the particles sit inside the cells. The last four are corner cases.
enum class Layout {
    uniform,      // n x n particles at the centres of an n x n subdivision of each cell
    near_nodes,   // one particle a tiny distance from each corner of each cell: N_I ~ 1 or ~ 0
    on_edges,     // n x n particles starting at the lower-left corner: some lie exactly on
                  // cell edges and grid nodes (but none on the right or top boundary)
    random,       // n x n particles per cell at random positions (fixed seed)
    l_shaped,     // uniform, but the upper-right quadrant of the grid is empty: nodes without
                  // particles, as around the real geometries
};

// A Cartesian grid of nx x ny cells of size hx x hy, with the particles placed according to
// layout (n x n per cell, where it applies); id names the case in the test output.
struct GridCase {
    int nx;
    int ny;
    double hx;
    double hy;
    Layout layout;
    int n;
    const char* id;
};

// Homogeneous material assigned to every particle of a setup.
struct Material {
    double E;     // Young modulus
    double nu;    // Poisson ratio
    double rho;   // density
    double Gc;    // fracture energy, used for both modes
    double l0;    // phase-field length scale
    double k;     // residual stiffness of the degradation g(c) = (1 - k) c^2 + k
};

// Unit material: the tests check relations that hold for any value, so simple numbers are best.
inline constexpr Material unit_material{1.0, 0.3, 1.0, 1.0, 0.1, 1e-6};

// The grids that the parameterized tests run over, as unit_sd in PyGeoN's conftest: regular
// grids of different shape, scale and density, then the corner cases of the particle layout.
inline const std::vector<GridCase> grid_cases = {
    {1, 1, 1.0, 1.0, Layout::uniform, 1, "single_cell_single_particle"},
    {4, 3, 0.25, 0.25, Layout::uniform, 3, "square_cells"},
    {4, 2, 0.5, 0.125, Layout::uniform, 2, "stretched_cells_4_to_1"},
    {1, 5, 0.2, 0.2, Layout::uniform, 2, "single_column"},
    {5, 1, 0.2, 0.2, Layout::uniform, 2, "single_row"},
    {3, 3, 4e-3, 4e-3, Layout::uniform, 2, "millimetre_cells"},   // kakouris_1 scale
    {3, 3, 10.0, 10.0, Layout::uniform, 2, "ten_metre_cells"},    // Torrioni scale
    {3, 3, 0.5, 0.5, Layout::near_nodes, 0, "particles_near_nodes"},
    {3, 3, 0.5, 0.5, Layout::on_edges, 2, "particles_on_edges_and_nodes"},
    {4, 4, 0.25, 0.25, Layout::random, 3, "random_particles"},
    {4, 4, 0.25, 0.25, Layout::l_shaped, 2, "l_shaped_domain"},
};

// Name of a GridCase in the test output, e.g. Patch.StiffnessIsSymmetric/stretched_cells_4_to_1.
std::string grid_case_name(const testing::TestParamInfo<GridCase>& info);

// How GoogleTest prints a GridCase in a failure message: its id, instead of raw bytes.
inline void PrintTo(const GridCase& c, std::ostream* os) {
    *os << c.id;
}

// Everything main() reads from a DATA.json: grid, particles, grid fields, boundary conditions.
struct MpmSetup {
    std::unique_ptr<grid_t> grid;          // particles_t keeps a reference to it
    std::unique_ptr<particles_t> ptcls;
    std::map<std::string, std::vector<double>> grid_vars;   // zero, one entry per node
    std::map<std::string, std::vector<int>> bc_info;        // bc_x, bc_y: 0 everywhere
    nlohmann::json grid_properties;

    // Number of grid nodes, (nx + 1) (ny + 1).
    idx_t num_nodes() const;

    // Coordinates of a node; as in quadgrid, node = row + col * (ny + 1).
    double node_x(idx_t node) const;
    double node_y(idx_t node) const;

    // Smallest cell side, the length scale for the tolerances.
    double h_min() const;
};

// Build the setup of a grid case: intact material (phase field 1), no strain, stress, history,
// load or boundary condition, and the particle-to-cell connectivity already computed.
MpmSetup make_setup(const GridCase& c, const Material& m = unit_material);

// Nodes that touch at least one cell holding a particle, computed from the geometry alone
// (cell of a particle = floor(x / hx), floor(y / hy)), independently of quadgrid.
std::vector<char> nodes_of_occupied_cells(const MpmSetup& s);
