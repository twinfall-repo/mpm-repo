#ifndef UTILS_H
#define UTILS_H

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <json.hpp>
#include <particles.h>
#include "DofMapping.h"
#include "ElasticityAssembler.h"
#include "RunConfig.h"
#include "LinearSolver.h"
#include "Aggregation.h"
#include <Eigen/Dense>
#include <Eigen/Sparse>

using idx_t = quadgrid_t<std::vector<double>>::idx_t;

// Per-label wall-clock accounting for one time step, and (by merging step totals) for a whole
// run. Labels are free-form strings created on first add(), so timing a new section only needs
// an add() call at the measurement site.
struct TimingBreakdown {
    std::map<std::string, double> seconds_by_label;

    void add(const std::string& label, double value_seconds);
    void merge(const TimingBreakdown& other);

    // Print all labels, most expensive first. `normalize` divides every value, so passing the
    // number of completed steps turns a cumulative breakdown into a per-step average.
    void print_sorted(const std::string& title, double normalize = 1.0) const;
};

// Whole content of a plain or gzip-compressed text file
std::string read_input_file(const std::string& path);

// Function to export simulation results for visualization
void export_data(const particles_t& ptcls,
                const std::map<std::string, std::vector<double>>& grid_vars,
                const std::string& dataDir, 
                int time, 
                const std::string& label = "",
                const std::vector<std::string>& particle_fields = {},
                const std::string& particle_export_format = "csv",
                const std::vector<std::string>& grid_fields = {},
                bool export_grid = true);

// Write one complete visualization frame for `step`: the particle and grid fields listed in the
// config. Used both for the initial state at start_step and for every exported step of the
// time loop, so the two always emit the same set of files. Material constants (Young_p,
// Poisson_p, rho_p, Gc_p, ell0_p) are written only in the initial frame.
void export_state(const particles_t& ptcls,
                  const std::map<std::string, std::vector<double>>& grid_vars,
                  const RunConfig& settings,
                  int step);

// Write a restart checkpoint: the full particle/grid/BC state needed to resume the run at
// `step`, in the same JSON layout as an input DATA file (so a checkpoint can be fed straight
// back in as data_file). Always gzip-compressed, so `filename` should end in .json.gz;
// formatting and compression run on 4 threads. Written to <filename>.tmp and renamed when
// complete. Throws std::runtime_error if the file
// cannot be opened or written.
void write_restart_checkpoint(const std::string& filename,
                              const particles_t& ptcls,
                              const std::map<std::string, std::vector<double>>& grid_vars,
                              const std::map<std::string, std::vector<int>>& bc_info,
                              const std::map<std::string, std::vector<double>>& bc_info_val,
                              const nlohmann::json& grid_properties,
                              int step,
                              double F_load_top_accumulated_x,
                              double F_load_top_accumulated_y,
                              double W_ext = 0.0);

// Stepper class for updating particle positions
class stepper {
private:
    std::vector<double> &x;
    std::vector<double> &y;
    std::vector<double> &ux;
    std::vector<double> &uy;
  
public:
    stepper(std::vector<double> &x_, std::vector<double> &y_,
            std::vector<double> &ux_, std::vector<double> &uy_);
    
    /// Allow the class to be used as a function object
    void operator()(int n);
};

// Functions to export Eigen matrices and vectors to CSV format
template<typename Derived>
void exportEigenToCSV(const Eigen::MatrixBase<Derived>& matrix, 
                      const std::string& filename);

// Overload for sparse matrices (exports in COO format: row, col, value)
template<typename Scalar>
void exportEigenToCSV(const Eigen::SparseMatrix<Scalar>& matrix, 
                      const std::string& filename);

// ---------------------------------------------------------------------------
//  Output cadence
// ---------------------------------------------------------------------------

// Is `current_step` due for output? Inside the dense window [tstart, tstop] the cadence is
// `window_every` counted from tstart; outside it is `every` counted from start_step. A window
// is only active if tstart >= 0 and tstop >= tstart, so tstart = -1 disables it.
bool output_is_due(int current_step,
                   int start_step,
                   int every,
                   int window_tstart,
                   int window_tstop,
                   int window_every);

// ---------------------------------------------------------------------------
//  CSV logs (all opened in append mode so a restart continues the same file)
// ---------------------------------------------------------------------------

// Open a CSV log for appending, writing `header` only if the file is new.
std::ofstream open_csv_log(const std::string& filename, const std::string& header);

// Append one row to load_path_diagram.csv in output_dir, creating it with a header if needed.
void append_load_path_row(const std::string& output_dir, int step, double F_load);

// Elastic and fracture energy of the state committed in dprops:
//   elastic  = sum_p V_p sigma:eps / 2, equal to g psi+ + psi- for the spectral split
//   fracture = sum_p V_p Gc ((1 - c)^2 / (4 l0) + l0 |grad c|^2), AT2 with the mode I Gc;
//              grad c from ph_field_g. Not the dissipated energy with the tensile_stress drivers.
struct InternalEnergies {
    double elastic = 0.0;
    double fracture = 0.0;
};
InternalEnergies compute_internal_energies(const particles_t& ptcls,
                                           const std::map<std::string, std::vector<double>>& grid_vars,
                                           const particle_Bmatrices& Bmatrices,
                                           bool is_phase_field);

// Work of the external nodal forces over one step, dt f_ext . (v^n + v^{n+1}) / 2
double external_work_increment(const std::map<std::string, std::vector<double>>& grid_vars,
                               const std::vector<double>& vx_g_old,
                               const std::vector<double>& vy_g_old,
                               double dt);

// Append one row to step_timings.csv in output_dir. The header is (re)written when the file is
// new or when `step` is the first step of this run, so each run's rows start with a header.
void append_step_timing_row(const std::string& output_dir,
                            int step,
                            int start_step,
                            double t_step_total_s);

// ---------------------------------------------------------------------------
//  Particle setup
// ---------------------------------------------------------------------------

// Overwrite the per-particle phase-field residual stiffness k_p (used as g = (1-k)*c^2 + k)
// with the configured value, so k can be swept from an existing restart checkpoint without
// rewriting it. A value of 0 means "keep whatever the input file holds" and does nothing.
// Both assemblers re-read k_p from dprops on every call, so overwriting it once is enough.
void apply_k_p_override(particles_t& ptcls, double k_p_override);

// Load factor for the body force at a given global step: lambda = min(1, step/ramp_steps),
// or 1 when ramp_steps <= 0 (no ramp). Keyed on the global step rather than on the loop index
// so that a run restarted mid-ramp resumes at the load level it left off at.
double gravity_load_factor(int current_step, int gravity_ramp_steps);

// Multiplier of the prescribed displacement increment at a global step (RunConfig
// bc_increment_schedule), and its sum over steps 1..step: the imposed displacement after
// that step, in units of node_info_val. Empty schedule: 1 and step.
double bc_increment_factor(int step, const std::vector<std::pair<int, double>>& schedule);
double bc_increment_accumulated(int step, const std::vector<std::pair<int, double>>& schedule);

// ---------------------------------------------------------------------------
//  Grid bookkeeping and diagnostics
// ---------------------------------------------------------------------------

// Nodal support volume V_I = sum_p N_I(x_p) * V_p, returned rather than written into grid_vars.
// The DOF maps need it before grid_vars is cleaned, so it is computed once per step right after
// the connectivity is rebuilt and the export copy is taken from the same vector.
std::vector<double> compute_nodal_volume(const particles_t& ptcls, idx_t num_nodes);

// Recompute the nodal volume V_I = sum_p N_I(x_p) * V_p into grid_vars["V_I_g"] (export only:
// nothing in the solve reads it back).
void compute_nodal_volume(const particles_t& ptcls,
                          std::map<std::string, std::vector<double>>& grid_vars,
                          idx_t num_nodes);

// Flag particles whose position after the step would fall outside the grid, so the caller can
// freeze them (ptcl_to_grd is built as floor(x/hx), floor(y/hy) with no bounds check, so such a
// particle would index a cell that does not exist). Sets out_of_grid[ip] = 1 for each, reports
// them on stderr, and returns how many were flagged.
idx_t flag_particles_leaving_grid(const particles_t& ptcls,
                                  std::vector<char>& out_of_grid,
                                  int current_step);

// Append one row to conditioning.csv in output_dir: the eigenvalue estimate of the last
// elasticity solve, the node where its lambda_min eigenvector peaks, and the support of the
// nodes with free DOFs (V_I as a fraction of a cell). "Weak" nodes have V_I below 5% of a
// cell; max_Du_weak / max_Du_rest compare their displacement increment (grid_vars Dux, Duy,
// current load step) with that of all other free nodes. n_cells_1ptcl counts the cells
// holding exactly one particle. With aggregation (agg != nullptr) the estimate refers to the
// reduced system: the eigenvector is expanded with T, n_free is the reduced size, and the
// support statistics skip the weak (aggregated or pinned) nodes, which are counted apart.
void append_conditioning_row(const std::string& output_dir,
                             int step, int ext_it, int int_it,
                             const LinearSolver::ConditioningEstimate& ce,
                             const ElasticityDOFMapping& dof_map,
                             const std::vector<double>& nodal_volume,
                             const std::map<std::string, std::vector<double>>& grid_vars,
                             const particles_t& ptcls,
                             const WeakNodeAggregation* agg = nullptr);

// ---------------------------------------------------------------------------
//  Load path
// ---------------------------------------------------------------------------

// Compute the load carried by the constrained ("top") nodes for one converged step, and return
// it in the configured load direction. Post-processing only: nothing here feeds back into the
// solve.
//
// The load is the incremental nodal force at the constrained nodes accumulated across steps, so
// the running sums are carried in/out via F_accumulated_x / F_accumulated_y. That is also why
// they are the only load-path state written to a restart checkpoint: unlike everything else,
// they cannot be recomputed from the current state alone.
//
// Also fills grid_vars["f_tot_{x,y}_g"] and ["f_inc_{x,y}_g"] for export.
double compute_load_path_force(const particles_t& ptcls,
                               std::map<std::string, std::vector<double>>& grid_vars,
                               const particle_Bmatrices& Bmatrices,
                               const std::vector<double>& sigma_xx_old,
                               const std::vector<double>& sigma_yy_old,
                               const std::vector<double>& sigma_xy_old,
                               idx_t num_nodes,
                               LoadDirection load_direction,
                               double& F_accumulated_x,
                               double& F_accumulated_y);

// ---------------------------------------------------------------------------
//  Water pressure in the crack
// ---------------------------------------------------------------------------

// Mark the particles of the initial crack (H_p > 0) in iprops "crack0_p", if not present yet.
// Must be called on a state whose H_p holds only the initial cracks (e.g. a frozen-history
// static checkpoint); the flag is saved in every checkpoint afterwards. Returns the count.
idx_t ensure_initial_crack_flag(particles_t& ptcls);

struct WaterForceStats {
    double water_level = 0.0;
    idx_t  n_wet_nodes = 0;
    idx_t  n_loaded_particles = 0;
    double F_pos_x = 0.0, F_pos_y = 0.0;   // sum of the forces with f_x >= 0
    double F_neg_x = 0.0, F_neg_y = 0.0;   // sum of the forces with f_x < 0
};

// Hydrostatic water pressure in the initial crack and in the damage connected to it.
// Wet nodes: active grid nodes (M_g > 0) with c < water_c_wet and below the current water
// level, connected (4-neighbour) to the nodes of the initial-crack particles; the wet zone is
// that set grown by ceil(2*l0/h) nodes, so that it covers the flanks of the band. Loaded
// particles: c in [water_c_shell_min, water_c_shell_max], below the water level, in a cell
// touching the wet zone. Force f_p = p * grad(c)/|grad(c)| * |grad(c)|/(c_max - c_min) * V_p,
// so that each face receives the pressure p. Writes dprops f_w_x_p / f_w_y_p and the grid
// fields f_w_x_g / f_w_y_g (needs ph_field_g, ph_field_p and M_g of the current step).
WaterForceStats compute_water_force(particles_t& ptcls,
                                    std::map<std::string, std::vector<double>>& grid_vars,
                                    const particle_Bmatrices& Bmatrices,
                                    const RunConfig& settings,
                                    int current_step);

#endif // UTILS_H
