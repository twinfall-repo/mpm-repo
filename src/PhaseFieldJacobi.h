#ifndef PHASE_FIELD_JACOBI_H
#define PHASE_FIELD_JACOBI_H

#include <map>
#include <string>
#include <vector>
#include "particles.h"
#include "ElasticityAssembler.h"

// Phase field of the explicit transient step by a few damped Jacobi sweeps, matrix-free
// (phasefield_solver = "jacobi"). Separate from the direct solver of PhaseFieldAssembler:
//   - the nodal c (ph_field_g) is kept from step to step and is the initial guess of the sweeps;
//   - the history is the current H^{n+1};
//   - c can only decrease and stays >= 0; nodes without mass keep their value.

// Nodal c before the first step: 1 everywhere on a fresh run. On restart the saved c is kept,
// except the nodes without mass left at 0 by the direct solver, which are set to 1.
void init_jacobi_phase_field(
    std::map<std::string, std::vector<double>>& grid_vars, size_t num_nodes, bool is_restart);

// n_sweeps sweeps c <- c + omega R/D, with R = f - K c and D = diag(K) (AT2 reaction
// 1 + 4 l0 (1-k) (H_I/Gc + H_II/Gc_II)). Needs M_g at the current particle positions.
void jacobi_sweeps(
    const particles_t& p,
    std::map<std::string, std::vector<double>>& grid_vars,
    const ParticleHistoryState& history_state,
    int n_sweeps,
    double omega);

#endif // PHASE_FIELD_JACOBI_H
