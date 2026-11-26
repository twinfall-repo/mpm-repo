// DOF maps of elasticity and phase field.
//
// Elasticity numbers the DOFs per component through a pivot per node:
//   pivot > 0   free DOF number pivot (1-based)
//   pivot < 0   Dirichlet DOF number -pivot (1-based)
//   pivot = 0   inactive node (no particle in its cells, or screened out)
// and orders the global vector as [free x | free y | Dirichlet x | Dirichlet y].
// The phase field has no Dirichlet DOFs: pivot > 0 or 0.
//
// The tests run on every grid of grid_cases, with the bottom row clamped (x and y) and the left
// column on rollers (x only), so that the four blocks of the vector are all non-empty and a node
// can be Dirichlet in x and free in y. The L-shaped case also has inactive nodes.

#include <algorithm>
#include "ElasticityAssembler.h"
#include "PhaseFieldAssembler.h"
#include "fixtures.h"

namespace {

// Dirichlet x and y on the bottom row of nodes, x only on the left column
// (the corner node is clamped)
void clamp_bottom_roll_left(MpmSetup& s) {
    for (idx_t n = 0; n < s.num_nodes(); ++n) {
        if (s.node_y(n) == 0.0) s.bc_info["bc_x"][n] = s.bc_info["bc_y"][n] = 1;
        if (s.node_x(n) == 0.0) s.bc_info["bc_x"][n] = 1;
    }
}

// Parameterized over grid_cases. Each test gets a fresh setup with the boundary conditions
// above and its elasticity DOF map.
class DofMapping : public testing::TestWithParam<GridCase> {
protected:
    // Build the setup and its DOF map, with no screening of under-supported nodes.
    void SetUp() override {
        setup = make_setup(GetParam());
        clamp_bottom_roll_left(setup);
        const std::vector<double> no_volume(setup.num_nodes(), 0.0);
        map = assembler.compute_elasticity_dof_mapping(*setup.ptcls, setup.bc_info, {},
                                                       no_volume, 0.0);
    }

    MpmSetup setup;
    ElasticityAssembler assembler;
    ElasticityDOFMapping map;
};

}  // namespace

// The counters stored in the map agree with the pivots, and the global size is their sum.
TEST_P(DofMapping, CountsAddUp) {
    // count the pivots by sign, component by component
    idx_t free_x = 0, free_y = 0, dir_x = 0, dir_y = 0;
    for (idx_t n = 0; n < setup.num_nodes(); ++n) {
        free_x += map.pivot.x[n] > 0;
        free_y += map.pivot.y[n] > 0;
        dir_x += map.pivot.x[n] < 0;
        dir_y += map.pivot.y[n] < 0;
    }
    EXPECT_EQ(map.ndofs.x, free_x);
    EXPECT_EQ(map.ndofs.y, free_y);
    EXPECT_EQ(map.ndir.x, dir_x);
    EXPECT_EQ(map.ndir.y, dir_y);
    EXPECT_EQ(map.total_size, free_x + free_y + dir_x + dir_y);
    EXPECT_EQ(static_cast<idx_t>(map.prescribed_x.size()), dir_x);
    EXPECT_EQ(static_cast<idx_t>(map.prescribed_y.size()), dir_y);
}

// A node is active (pivot != 0) exactly when one of its cells holds a particle; the expected
// set is computed from the particle coordinates, not from quadgrid.
TEST_P(DofMapping, ActiveNodesAreThoseOfOccupiedCells) {
    const std::vector<char> expected = nodes_of_occupied_cells(setup);
    for (idx_t n = 0; n < setup.num_nodes(); ++n) {
        EXPECT_EQ(map.pivot.x[n] != 0, expected[n] != 0)
            << "node " << n << " at (" << setup.node_x(n) << ", " << setup.node_y(n) << ")";
        EXPECT_EQ(map.pivot.y[n] != 0, expected[n] != 0)
            << "node " << n << " at (" << setup.node_x(n) << ", " << setup.node_y(n) << ")";
    }
}

// grid_to_dof_mapping is a bijection from (node, component) to the global DOFs, and
// dof_to_grid_mapping is its inverse. Fails if two blocks of the vector overlap.
TEST_P(DofMapping, GridToDofAndBackIsIdentity) {
    std::vector<char> seen(map.total_size, 0);   // which global DOFs have been reached
    for (idx_t n = 0; n < setup.num_nodes(); ++n)
        for (int comp : {0, 1}) {
            // inactive components have no DOF (see the disabled test below)
            const idx_t pivot = comp == 0 ? map.pivot.x[n] : map.pivot.y[n];
            if (pivot == 0) continue;

            const idx_t dof = assembler.grid_to_dof_mapping(n, comp, map);
            ASSERT_LT(dof, map.total_size);
            EXPECT_FALSE(seen[dof]) << "DOF " << dof << " used twice";
            seen[dof] = 1;
            // and back to the same node and component
            const auto [node, c] = assembler.dof_to_grid_mapping(dof, map);
            EXPECT_EQ(node, n);
            EXPECT_EQ(c, comp);
        }
}

// grid field -> DOF vector -> grid field gives back the free values. The Dirichlet entries of
// the DOF vector are set to zero by map_gridvar_to_dof_vec on purpose (they hold prescribed
// increments, not the field), so they come back as zero.
TEST_P(DofMapping, GridVarRoundTripKeepsFreeValues) {
    // a nodal field with a different value on every node and component
    auto& gx = setup.grid_vars["ux"];
    auto& gy = setup.grid_vars["uy"];
    for (idx_t n = 0; n < setup.num_nodes(); ++n) {
        gx[n] = 1.0 + n;
        gy[n] = -2.0 - n;
    }
    const Eigen::VectorXd v = assembler.map_gridvar_to_dof_vec(setup.grid_vars, "ux", 0, map) +
                              assembler.map_gridvar_to_dof_vec(setup.grid_vars, "uy", 1, map);
    // back to a zeroed copy of the grid fields
    auto back = setup.grid_vars;
    back["ux"].assign(setup.num_nodes(), 0.0);
    back["uy"].assign(setup.num_nodes(), 0.0);
    assembler.map_dof_vec_to_gridvar(v, back, "ux", 0, map);
    assembler.map_dof_vec_to_gridvar(v, back, "uy", 1, map);
    for (idx_t n = 0; n < setup.num_nodes(); ++n) {
        EXPECT_EQ(back["ux"][n], map.pivot.x[n] > 0 ? gx[n] : 0.0) << "node " << n;
        EXPECT_EQ(back["uy"][n], map.pivot.y[n] > 0 ? gy[n] : 0.0) << "node " << n;
    }
}

// The phase field numbers every active node exactly once, from 1 to total_size, and leaves
// the others at 0.
TEST_P(DofMapping, PhaseFieldMapsEveryActiveNodeOnce) {
    PhaseFieldAssembler pf;
    const auto pmap = pf.compute_phasefield_dof_mapping(*setup.ptcls);
    const std::vector<char> active = nodes_of_occupied_cells(setup);

    const auto num_active = std::count(active.begin(), active.end(), 1);
    EXPECT_EQ(pmap.total_size, num_active);

    std::vector<char> seen(pmap.total_size, 0);   // which DOF numbers have been used
    for (idx_t n = 0; n < setup.num_nodes(); ++n) {
        if (!active[n]) {
            EXPECT_EQ(pmap.pivot[n], 0) << "inactive node " << n;
            continue;
        }
        ASSERT_GT(pmap.pivot[n], 0) << "active node " << n;
        EXPECT_FALSE(seen[pmap.pivot[n] - 1]);
        seen[pmap.pivot[n] - 1] = 1;
    }
}

INSTANTIATE_TEST_SUITE_P(Grids, DofMapping, testing::ValuesIn(grid_cases), grid_case_name);

// Known issue, code review of 2026-11-05, finding 4: for a component without DOF (pivot 0)
// grid_to_dof_mapping returns 0, which is a valid DOF (the first free x one), so a caller that
// does not check the pivot first writes into the wrong DOF. Proposed behaviour: throw.
// Enable once the fix is agreed.
TEST(DofMappingKnownIssue, DISABLED_InactiveComponentHasNoDof) {
    MpmSetup setup = make_setup({4, 4, 0.25, 0.25, Layout::l_shaped, 2, "l_shaped_domain"});
    ElasticityAssembler assembler;
    const std::vector<double> no_volume(setup.num_nodes(), 0.0);
    const auto map = assembler.compute_elasticity_dof_mapping(*setup.ptcls, setup.bc_info, {},
                                                              no_volume, 0.0);
    // the upper-right corner node lies in the empty quadrant
    const idx_t corner = setup.num_nodes() - 1;
    ASSERT_EQ(map.pivot.x[corner], 0);
    EXPECT_THROW(assembler.grid_to_dof_mapping(corner, 0, map), std::exception);
}
