#pragma once

#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <json.hpp>

// =============================================================================
//  Everything about a run's configuration lives in this one header:
//    1. the RunConfig struct  — the schema (what a run is parameterized by)
//    2. required_config_keys() / load_config()  — reading config.json
//    3. resolve_run_settings()   — config + restart lookup + output folder
//  main.cpp only ever calls resolve_run_settings().
// =============================================================================

// Which component the load-path diagnostic reports. Written in the config as "x" or "y".
enum class LoadDirection { X, Y };

inline LoadDirection parse_load_direction(const std::string& value) {
    std::string v;
    for (unsigned char c : value) v.push_back(static_cast<char>(std::tolower(c)));
    if (v == "x") return LoadDirection::X;
    if (v == "y") return LoadDirection::Y;
    throw std::runtime_error("load_direction must be \"x\" or \"y\", got \"" + value + "\"");
}

// Driving force of the phase field. Written in the config as "spectral_strain", "tensile_stress"
// or "tensile_stress_threshold".
//   SpectralStrain: psi+ of the spectral split of the strain (Miehe et al. 2010).
//   TensileStress:  <sigma1>^2 / (2E) of the undamaged stress (no damage in compression).
//   TensileStressThreshold: same history, phase field (1 + zeta <H/psi_c - 1>) c - 4 l0^2 lap c = 1,
//                   psi_c = sigma_c^2/(2E) (Miehe, Schaenzel, Ulmer 2015, eqs. 19, 62).
enum class PhaseFieldDriver { SpectralStrain, TensileStress, TensileStressThreshold };

inline PhaseFieldDriver parse_pf_driver(const std::string& value) {
    if (value == "spectral_strain") return PhaseFieldDriver::SpectralStrain;
    if (value == "tensile_stress") return PhaseFieldDriver::TensileStress;
    if (value == "tensile_stress_threshold") return PhaseFieldDriver::TensileStressThreshold;
    throw std::runtime_error("pf_driver must be \"spectral_strain\", \"tensile_stress\" or "
                             "\"tensile_stress_threshold\", got \"" + value + "\"");
}

// History field from <sigma1>^2/(2E) of the undamaged stress
inline bool uses_tensile_stress(PhaseFieldDriver d) {
    return d == PhaseFieldDriver::TensileStress || d == PhaseFieldDriver::TensileStressThreshold;
}

// How the explicit transient step solves the phase field.
//   direct (default): K c = f solved exactly, with the history H^n of the previous step.
//   jacobi:           a few damped Jacobi sweeps from the nodal c of the previous step, with the
//                     current H^{n+1} and c only allowed to decrease (see PhaseFieldJacobi.h).
enum class PhaseFieldSolver { Direct, Jacobi };

inline PhaseFieldSolver parse_phasefield_solver(const std::string& value) {
    if (value == "direct") return PhaseFieldSolver::Direct;
    if (value == "jacobi") return PhaseFieldSolver::Jacobi;
    throw std::runtime_error("phasefield_solver must be \"direct\" or \"jacobi\", got \"" + value + "\"");
}

// =============================================================================
//  1. RunConfig — SCHEMA ONLY.
//
//  This struct declares the run parameters but holds NO meaningful values: the
//  fields are neutrally zero-initialized purely to avoid uninitialized reads.
//  The single source of truth for every value is config.json (see repo root),
//  which is required and must define every key below (load_config() errors if
//  any key is missing). Nothing is overridden from the command line.
//
//  data_dir / output_dir are the exception: they are not config keys, they are
//  derived at startup (data_dir = the config's folder, output_dir = the RUN_<ts> folder).
//
//  ---------------------------------------------------------------------------
//  TO ADD A NEW SETTING, update all four places (keep them in sync):
//    1. declare the field in the struct below (zero-initialized, e.g. `int foo{};`)
//    2. add its key to required_config_keys()
//    3. add a `j.at("foo").get_to(s.foo);` line in load_config()
//    4. add the key (with its value) to config.json
//  A key present in any of 1-3 but missing from config.json makes every run fail
//  with "missing required key(s): foo" until config.json is updated.
//  ---------------------------------------------------------------------------
// =============================================================================
struct RunConfig {
    bool is_phase_field{};
    bool is_elasticity{};
    bool is_plane_stress{};
    // false = stationary (quasi-static), true = transient (dynamic)
    bool is_transient{};
    double dt{};   // time step size, only used if is_transient = true
    // Weight of FLIP in the PIC/FLIP blend of the particle velocity update, in [0, 1]:
    // 1 = pure FLIP, 0 = pure PIC (typical 0.95-0.99). Only used if is_transient = true.
    double flip_weight{};

    // "x" or "y" in the config. Selects which component the load-path diagnostic reports; it
    // does not affect the solve. Differs between the two Kakouris cases.
    LoadDirection load_direction{LoadDirection::X};

    std::string particle_export_format{};            // "csv" or "vtp"
    std::vector<std::string> particle_fields_to_export{};
    std::vector<std::string> grid_fields_to_export{};

    std::string data_file{};                         // input; required in config
    std::string data_dir{};                          // the config's folder (the case folder)
    std::string output_dir{};                         // the per-run RUN_<timestamp>/ folder

    bool isMPM{};   // false = FEM, true = MPM
    int n_time_it{};
    int n_ext_it{};
    int n_int_it{};

    int export_every_steps{};
    int export_window_every{};       // cadence inside [tstart, tstop]; 1 = every step
    int export_every_step_tstart{};
    int export_every_step_tstop{};

    int restart_every_steps{};
    int restart_window_every{};      // cadence inside [tstart, tstop]; 1 = every step
    int restart_every_step_tstart{};
    int restart_every_step_tstop{};

    double elasticity_diag_reg{};    // regularization added to every K_el diagonal entry
    double phasefield_diag_reg{};    // regularization added to every K_ph diagonal entry

    double tol_ph{};
    double tol_el{};

    int start_step{};

    bool update_particle_volume{};
    // Phase-field residual stiffness k, used as g = (1-k)*c^2 + k. Replaces the per-particle
    // k_p read from the input file, so k can be swept from an existing restart checkpoint
    // without rewriting it. 0 = keep whatever the file holds.
    double k_p_override{};

    // Number of steps over which the body force (gravity) is ramped in linearly, as
    // lambda(n) = min(1, n/N) with n the global step index. Only the body force b_x_p/b_y_p is
    // scaled; tractions are not. 0 = no ramp, full body force from the first step.
    //
    // lambda is a load-continuation parameter, not physical time: the ramp asserts that a stable
    // equilibrium exists at every load level up to full gravity. When it does not (self-weight
    // collapse), the run stops converging at the critical lambda, which is the result, not a
    // solver failure to be tuned away. N then sets the resolution on that critical value.
    int gravity_ramp_steps{};

    // Multiplier of the prescribed displacement increments (node_info_val), piecewise constant:
    // entries [first_step, factor], strictly increasing first_step >= 1, factor > 0; the factor
    // of the last entry with first_step <= step applies, 1 before the first entry. Keyed on the
    // global step, so restarts resume on the same path. Optional key, default empty (factor 1).
    std::vector<std::pair<int, double>> bc_increment_schedule{};

    // Smallest nodal support volume, as a fraction of a grid cell (hx*hy), for which a node is
    // given free elasticity DOFs. MPM activates a node whenever a particle's cell touches it, so
    // a node can hold ~1e-10 of a cell volume and still carry two unknowns; its stiffness row
    // scales with that volume, K goes near-singular there, and the force-residual convergence
    // test cannot see the resulting displacement error. Nodes below the threshold are left out of
    // the free block (equivalent to pinning them), which does not change the physics because they
    // carry no material. Prescribed DOFs are never suppressed. 0 = no screening (legacy
    // behaviour); 0.03 removes the support-driven ill-conditioning without touching real nodes.
    double min_nodal_volume_frac{};

    // Quasi-static only: instead of pinning the nodes below min_nodal_volume_frac, extend them
    // (and the nodes touching only one-particle cells) from a nearby root cell and solve
    // T^T K T u = T^T r (see Aggregation.h). min_nodal_volume_frac is then the weak-node
    // threshold. Optional key, default false.
    bool aggregate_weak_nodes{};

    // Keep the history field H_p as read from the input file (e.g. the initial H_0 of the
    // pre-existing fractures): the phase field is solved from it, but H is never updated.
    // Gives the equilibrium of a body with prescribed, non-propagating cracks. Only matters
    // with is_phase_field = true: without phase field H is never updated anyway.
    bool freeze_history{};

    // Driving force of the history field (see PhaseFieldDriver). Optional key, default
    // "spectral_strain".
    PhaseFieldDriver pf_driver{PhaseFieldDriver::SpectralStrain};

    // Phase-field solver of the transient step (see PhaseFieldSolver). Optional keys, default
    // "direct"; the number of sweeps and the damping are used only with "jacobi".
    PhaseFieldSolver phasefield_solver{PhaseFieldSolver::Direct};
    int jacobi_iterations{3};
    double jacobi_omega{0.8};

    // Diagnostic (quasi-static only): at every elasticity solve, estimate the extreme
    // eigenvalues of the free block of K and log them with the nodal support statistics to
    // conditioning.csv. Costs ~100 matrix-vector products and up to 30 extra triangular
    // solves per solve. Optional key, default false.
    bool track_conditioning{};

    // Hydrostatic water pressure in the initial crack and in the damage connected to it
    // (explicit transient with phase field only). The water level rises linearly from
    // water_level_start to water_level_end over water_ramp_steps steps. The force
    // p * grad(c)/|grad(c)| is applied on the particles with c in water_c_shell, weighted so
    // that each crack face receives the pressure p; the wet region is made of the grid nodes
    // with c < water_c_wet connected to the initial crack (particles with crack0_p = 1).
    // The water_* keys are only read (and required) when water_pressure = true.
    bool water_pressure{};
    double water_level_start{};
    double water_level_end{};
    int water_ramp_steps{};
    double water_c_shell_min{};
    double water_c_shell_max{};
    double water_c_wet{};
};

// =============================================================================
//  2. Reading config.json
// =============================================================================

// Every key a config file must define. Kept next to the loader so the two stay in sync.
// (data_dir / output_dir are intentionally absent: they are derived, not configured.)
inline const std::vector<std::string>& required_config_keys() {
    static const std::vector<std::string> keys = {
        "is_phase_field", "is_elasticity", "is_plane_stress",
        "is_transient", "dt", "flip_weight",
        "load_direction", "particle_export_format", "particle_fields_to_export",
        "grid_fields_to_export", "data_file", "isMPM", "n_time_it", "n_ext_it", "n_int_it",
        "export_every_steps", "export_window_every", "export_every_step_tstart",
        "export_every_step_tstop", "restart_every_steps", "restart_window_every",
        "restart_every_step_tstart", "restart_every_step_tstop",
        "elasticity_diag_reg", "phasefield_diag_reg", "tol_ph", "tol_el", "start_step",
        "update_particle_volume", "k_p_override", "gravity_ramp_steps",
        "min_nodal_volume_frac", "freeze_history", "water_pressure"
    };
    return keys;
}

// Populate settings from a JSON config. config.json is the single source of truth, so every
// key is required: all missing keys are collected and reported at once. Throws
// std::runtime_error on a missing key and nlohmann's json exception on a type mismatch.
inline void load_config(RunConfig& s, const nlohmann::json& j) {
    std::vector<std::string> missing;
    for (const auto& k : required_config_keys()) {
        if (!j.contains(k)) missing.push_back(k);
    }
    if (!missing.empty()) {
        std::string msg = "missing required key(s):";
        for (const auto& k : missing) msg += " " + k;
        throw std::runtime_error(msg);
    }

    j.at("is_phase_field").get_to(s.is_phase_field);
    j.at("is_elasticity").get_to(s.is_elasticity);
    j.at("is_plane_stress").get_to(s.is_plane_stress);
    j.at("is_transient").get_to(s.is_transient);
    j.at("dt").get_to(s.dt);
    j.at("flip_weight").get_to(s.flip_weight);
    {
        // Older configs wrote this as a bool, so name the mapping in the error rather than
        // letting nlohmann report a bare type mismatch.
        const auto& jdir = j.at("load_direction");
        if (!jdir.is_string()) {
            throw std::runtime_error(
                "load_direction must be the string \"x\" or \"y\" "
                "(configs written before this used true/false: true is \"y\", false is \"x\")");
        }
        s.load_direction = parse_load_direction(jdir.get<std::string>());
    }
    j.at("particle_export_format").get_to(s.particle_export_format);
    j.at("particle_fields_to_export").get_to(s.particle_fields_to_export);
    j.at("grid_fields_to_export").get_to(s.grid_fields_to_export);
    j.at("data_file").get_to(s.data_file);
    j.at("isMPM").get_to(s.isMPM);
    j.at("n_time_it").get_to(s.n_time_it);
    j.at("n_ext_it").get_to(s.n_ext_it);
    j.at("n_int_it").get_to(s.n_int_it);
    j.at("export_every_steps").get_to(s.export_every_steps);
    j.at("export_window_every").get_to(s.export_window_every);
    j.at("export_every_step_tstart").get_to(s.export_every_step_tstart);
    j.at("export_every_step_tstop").get_to(s.export_every_step_tstop);
    j.at("restart_every_steps").get_to(s.restart_every_steps);
    j.at("restart_window_every").get_to(s.restart_window_every);
    j.at("restart_every_step_tstart").get_to(s.restart_every_step_tstart);
    j.at("restart_every_step_tstop").get_to(s.restart_every_step_tstop);
    j.at("elasticity_diag_reg").get_to(s.elasticity_diag_reg);
    j.at("phasefield_diag_reg").get_to(s.phasefield_diag_reg);
    j.at("tol_ph").get_to(s.tol_ph);
    j.at("tol_el").get_to(s.tol_el);
    j.at("start_step").get_to(s.start_step);
    j.at("update_particle_volume").get_to(s.update_particle_volume);
    j.at("k_p_override").get_to(s.k_p_override);
    j.at("gravity_ramp_steps").get_to(s.gravity_ramp_steps);
    j.at("min_nodal_volume_frac").get_to(s.min_nodal_volume_frac);
    j.at("freeze_history").get_to(s.freeze_history);
    j.at("water_pressure").get_to(s.water_pressure);
    if (j.contains("track_conditioning")) j.at("track_conditioning").get_to(s.track_conditioning);
    if (j.contains("aggregate_weak_nodes")) j.at("aggregate_weak_nodes").get_to(s.aggregate_weak_nodes);
    if (j.contains("bc_increment_schedule")) {
        s.bc_increment_schedule.clear();
        for (const auto& e : j.at("bc_increment_schedule")) {
            if (!e.is_array() || e.size() != 2)
                throw std::runtime_error("bc_increment_schedule entries must be [first_step, factor]");
            const int first = e.at(0).get<int>();
            const double factor = e.at(1).get<double>();
            if (first < 1) throw std::runtime_error("bc_increment_schedule: first_step must be >= 1");
            if (!(factor > 0.0)) throw std::runtime_error("bc_increment_schedule: factor must be > 0");
            if (!s.bc_increment_schedule.empty() && first <= s.bc_increment_schedule.back().first)
                throw std::runtime_error("bc_increment_schedule: first_step must be strictly increasing");
            s.bc_increment_schedule.emplace_back(first, factor);
        }
    }
    if (j.contains("pf_driver")) s.pf_driver = parse_pf_driver(j.at("pf_driver").get<std::string>());
    if (j.contains("phasefield_solver"))
        s.phasefield_solver = parse_phasefield_solver(j.at("phasefield_solver").get<std::string>());
    if (j.contains("jacobi_iterations")) j.at("jacobi_iterations").get_to(s.jacobi_iterations);
    if (j.contains("jacobi_omega")) j.at("jacobi_omega").get_to(s.jacobi_omega);
    if (s.phasefield_solver == PhaseFieldSolver::Jacobi) {
        if (!s.is_transient || !s.is_phase_field)
            throw std::runtime_error("phasefield_solver = \"jacobi\" needs is_transient = true and is_phase_field = true");
        if (s.phasefield_diag_reg != 0.0)
            throw std::runtime_error("phasefield_solver = \"jacobi\" needs phasefield_diag_reg = 0");
        if (s.pf_driver == PhaseFieldDriver::TensileStressThreshold)
            throw std::runtime_error("phasefield_solver = \"jacobi\" does not support pf_driver = \"tensile_stress_threshold\"");
        if (s.jacobi_iterations < 1) throw std::runtime_error("jacobi_iterations must be >= 1");
        if (!(s.jacobi_omega > 0.0 && s.jacobi_omega <= 1.0))
            throw std::runtime_error("jacobi_omega must be in (0, 1]");
    }
    // zeta is read per particle (zeta_p in the data file), where the crack seeding is built with it
    if (j.contains("pf_zeta"))
        throw std::runtime_error("pf_zeta is no longer a config key: zeta is read from zeta_p in the data file");

    if (s.water_pressure) {
        std::vector<std::string> missing_water;
        for (const char* k : {"water_level_start", "water_level_end", "water_ramp_steps",
                              "water_c_shell", "water_c_wet"}) {
            if (!j.contains(k)) missing_water.push_back(k);
        }
        if (!missing_water.empty()) {
            std::string msg = "water_pressure = true needs the key(s):";
            for (const auto& k : missing_water) msg += " " + k;
            throw std::runtime_error(msg);
        }
        j.at("water_level_start").get_to(s.water_level_start);
        j.at("water_level_end").get_to(s.water_level_end);
        j.at("water_ramp_steps").get_to(s.water_ramp_steps);
        const auto shell = j.at("water_c_shell").get<std::vector<double>>();
        if (shell.size() != 2 || !(shell[0] < shell[1])) {
            throw std::runtime_error("water_c_shell must be [c_min, c_max] with c_min < c_max");
        }
        s.water_c_shell_min = shell[0];
        s.water_c_shell_max = shell[1];
        j.at("water_c_wet").get_to(s.water_c_wet);
        if (!s.is_transient || !s.is_phase_field) {
            throw std::runtime_error("water_pressure needs is_transient = true and is_phase_field = true");
        }
    }

    if (s.is_transient && s.dt <= 0.0) {
        throw std::runtime_error("dt must be positive when is_transient = true");
    }
    if (s.is_transient && (s.flip_weight < 0.0 || s.flip_weight > 1.0)) {
        throw std::runtime_error("flip_weight must be in [0, 1] when is_transient = true");
    }
}

// =============================================================================
//  3. Resolving a full run configuration (config file + restart lookup)
// =============================================================================

// Local time formatted as YYYYMMDD_HHMMSS, used to name the per-run output folder.
inline std::string run_timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
    return std::string(buf);
}

// Step n of a checkpoint file name DATA_restart_step_<n>.json[.gz], or -1 for any other name.
inline int checkpoint_step(const std::string& filename) {
    const std::string prefix = "DATA_restart_step_";
    if (filename.rfind(prefix, 0) != 0) return -1;
    std::string rest = filename.substr(prefix.size());
    for (const std::string suffix : {".json.gz", ".json"}) {
        if (rest.size() > suffix.size()
            && rest.compare(rest.size() - suffix.size(), suffix.size(), suffix) == 0) {
            rest.resize(rest.size() - suffix.size());
            const bool digits = !rest.empty() && std::all_of(rest.begin(), rest.end(),
                [](unsigned char c) { return std::isdigit(c) != 0; });
            return digits ? std::stoi(rest) : -1;
        }
    }
    return -1;
}

// Resolve a run's configuration from the mandatory JSON config file (--config=, default
// config.json): the command line takes nothing else. Also resolves the restart checkpoint for a
// warm start and creates the per-run RUN_<timestamp>/ output folder next to the config, copying
// the config and input DATA into it for provenance. Prints a run summary.
//
// Throws std::runtime_error on any fatal error (after printing a specific message to stderr), so
// the caller can just translate the exception into a non-zero exit code.
inline RunConfig resolve_run_settings(int argc, char** argv) {
    RunConfig settings;

    std::string config_path = "config.json";   // default; override with --config=<path>
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--config=", 0) == 0) {
            config_path = a.substr(9);
        } else {
            std::cerr << "ERROR: unknown argument '" << a << "'. The only argument is\n"
                      << "  --config=<file>; set everything else in the config.\n";
            throw std::runtime_error("unknown argument");
        }
    }

    // The JSON config is mandatory and holds every run parameter.
    //
    // Each test case owns its config: data/<case>/config.json sits next to that case's
    // DATA.json. Point at one with --config=data/<case>/config.json, or cd into the case
    // directory and run, which picks up ./config.json.
    if (!std::filesystem::exists(config_path)) {
        std::cerr << "ERROR: config file not found: '" << config_path << "'.\n"
                  << "       Every test case has its own config next to its DATA.json. Either\n"
                  << "         --config=data/<case>/config.json\n"
                  << "       or cd into the case directory (which has ./config.json) and run there.\n";
        throw std::runtime_error("config file not found");
    }
    try {
        std::ifstream cfg_in(config_path);
        // ignore_comments = true: config files may carry // and /* */ notes next to the keys
        const nlohmann::json cfg_json = nlohmann::json::parse(cfg_in, nullptr, true, true);
        load_config(settings, cfg_json);
        std::cout << "Loaded configuration from: " << config_path << "\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: invalid config file '" << config_path << "': "
                  << e.what() << "\n";
        throw std::runtime_error("invalid config file");
    }

    // A relative data_file in the config is relative to the config's own directory, not to the
    // working directory: data/<case>/config.json says "DATA.json" and means the one next to it.
    // That makes a case directory self-contained and the working directory irrelevant, so the
    // same command works from the repo root, from build/, or from inside the case directory.
    const std::filesystem::path case_dir = std::filesystem::path(config_path).parent_path();
    settings.data_dir = case_dir.empty() ? std::string() : case_dir.string() + "/";
    {
        const std::filesystem::path data_path(settings.data_file);
        if (data_path.is_relative()) {
            settings.data_file = (case_dir / data_path).lexically_normal().string();
        }
    }

    // Checked here rather than where it is applied, so a bad value fails before the
    // input file is parsed.
    if (settings.k_p_override < 0.0 || settings.k_p_override >= 1.0) {
        std::cerr << "ERROR: k_p must lie in [0,1) (0 = keep the value from the input file), got "
                  << settings.k_p_override << "\n";
        throw std::runtime_error("k_p out of range");
    }

    // Restart. A data_file that names a checkpoint must be the one of start_step (the step is
    // only in the file name). Otherwise, with start_step > 0, the checkpoint of start_step is
    // looked for in the case folder and in its RUN_*/ folders: it must be exactly one.
    const int data_file_step =
        checkpoint_step(std::filesystem::path(settings.data_file).filename().string());
    if (data_file_step >= 0 && data_file_step != settings.start_step) {
        std::cerr << "ERROR: data_file is the checkpoint of step " << data_file_step
                  << " but start_step = " << settings.start_step << ".\n"
                  << "  Set start_step to " << data_file_step << ".\n";
        throw std::runtime_error("start_step does not match the checkpoint");
    }
    if (data_file_step < 0 && settings.start_step > 0) {
        const std::filesystem::path search_root = case_dir.empty() ? "." : case_dir;
        std::vector<std::filesystem::path> folders{search_root};
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(search_root, ec)) {
            if (entry.is_directory(ec) && entry.path().filename().string().rfind("RUN_", 0) == 0)
                folders.push_back(entry.path());
        }
        std::sort(folders.begin() + 1, folders.end());

        std::vector<std::string> matches;
        std::vector<std::pair<std::string, std::vector<int>>> available;   // folder -> steps
        for (const auto& folder : folders) {
            std::vector<int> steps;
            for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const int step = checkpoint_step(entry.path().filename().string());
                if (step < 0) continue;
                steps.push_back(step);
                if (step == settings.start_step) matches.push_back(entry.path().string());
            }
            if (!steps.empty()) {
                std::sort(steps.begin(), steps.end());
                available.emplace_back(folder.string(), steps);
            }
        }

        if (matches.size() == 1) {
            settings.data_file = matches.front();
            std::cout << "Restart from: " << settings.data_file << "\n";
        } else if (matches.size() > 1) {
            std::cerr << "ERROR: " << matches.size() << " checkpoints of step "
                      << settings.start_step << ":\n";
            for (const auto& m : matches) std::cerr << "    " << m << "\n";
            std::cerr << "  Set data_file in the config to the one to restart from.\n";
            throw std::runtime_error("ambiguous restart checkpoint");
        } else {
            std::cerr << "ERROR: start_step = " << settings.start_step << " but no checkpoint "
                      << "DATA_restart_step_" << settings.start_step << ".json[.gz] in "
                      << search_root.string() << " or its RUN_*/ folders.\n";
            if (available.empty()) {
                std::cerr << "  There are no checkpoints there: set start_step to 0 for a fresh run.\n";
                throw std::runtime_error("no restart checkpoint");
            } else {
                std::cerr << "  Checkpoints there (folder: steps):\n";
                for (const auto& [folder, steps] : available) {
                    std::cerr << "    " << folder << ":";
                    for (int s : steps) std::cerr << " " << s;
                    std::cerr << "\n";
                }
            }
            std::cerr << "  Set start_step to one of these, or to 0 for a fresh run.\n";
            throw std::runtime_error("no restart checkpoint");
        }
    }

    // Checked before the run folder is created; an empty file is an interrupted save
    {
        std::error_code size_ec;
        if (!std::filesystem::exists(settings.data_file)) {
            std::cerr << "ERROR: input file not found: " << settings.data_file << "\n";
            throw std::runtime_error("input file not found");
        }
        if (std::filesystem::file_size(settings.data_file, size_ec) == 0) {
            std::cerr << "ERROR: input file is empty: " << settings.data_file << "\n"
                      << "  Probably a restart checkpoint whose save was interrupted: delete it.\n";
            throw std::runtime_error("empty input file");
        }
    }

    settings.restart_every_steps  = std::max(1, settings.restart_every_steps);
    settings.export_every_steps   = std::max(1, settings.export_every_steps);
    settings.export_window_every  = std::max(1, settings.export_window_every);
    settings.restart_window_every = std::max(1, settings.restart_window_every);

    // Fresh per-run output folder RUN_<timestamp>/ in the case folder (the config's folder, also
    // when data_file is a checkpoint inside another RUN_ folder). Every output (visualization,
    // residuals, load path, restart checkpoints) is written here. This keeps each run
    // self-contained: no two runs can ever clobber or interleave into each other's output files.
    // create_directory is false if the folder exists: a run started in the same second (cluster
    // jobs) takes the next suffix, _2, _3, ...
    {
        const std::string base = settings.data_dir + "RUN_" + run_timestamp();
        std::error_code ec;
        std::string dir = base;
        for (int n = 2; !std::filesystem::create_directory(dir, ec) && !ec; ++n)
            dir = base + "_" + std::to_string(n);
        settings.output_dir = dir + "/";
        if (ec) {
            std::cerr << "ERROR: could not create output directory '" << settings.output_dir
                      << "': " << ec.message() << "\n";
            throw std::runtime_error("could not create output directory");
        }
        // read by apptainer/submit.sh to archive this folder at the end of the job
        std::cout << "Output folder: " << std::filesystem::absolute(settings.output_dir).string()
                  << std::endl;
        // Copy the config file and the input DATA file into the run folder for provenance,
        // so the folder is a complete record of how the run was produced.
        std::error_code cp_ec;
        if (std::filesystem::exists(config_path)) {
            std::filesystem::copy_file(config_path, settings.output_dir + "config.json",
                                       std::filesystem::copy_options::overwrite_existing, cp_ec);
        }
        cp_ec.clear();
        if (std::filesystem::exists(settings.data_file)) {
            // A checkpoint input is copied as input_DATA_restart_step_<n>: under its own name the
            // copy would be found by the restart lookup as a second checkpoint of step n.
            std::string data_base = std::filesystem::path(settings.data_file).filename().string();
            if (checkpoint_step(data_base) >= 0) data_base = "input_" + data_base;
            std::filesystem::copy_file(settings.data_file, settings.output_dir + data_base,
                                       std::filesystem::copy_options::overwrite_existing, cp_ec);
        }
    }

    std::cout << "Input file: " << settings.data_file << "\n"
              << "Output directory: " << settings.output_dir << "\n"
              << "Steps this run: " << settings.n_time_it << "\n"
              << "Start step index: " << settings.start_step << "\n"
              << "Export visualization every: " << settings.export_every_steps << " step(s)\n"
              << "Export dense window: [" << settings.export_every_step_tstart
              << ", " << settings.export_every_step_tstop
              << "] every " << settings.export_window_every << " step(s)\n"
              << "Save restart every: " << settings.restart_every_steps << " step(s)\n"
              << "Save restart dense window: [" << settings.restart_every_step_tstart
              << ", " << settings.restart_every_step_tstop
              << "] every " << settings.restart_window_every << " step(s)\n"
              << "Elasticity diagonal regularization   : " << settings.elasticity_diag_reg << "\n"
              << "Phase-field diagonal regularization  : " << settings.phasefield_diag_reg << "\n"
              << "Phase-field residual stiffness k_p   : "
              << (settings.k_p_override != 0.0 ? std::to_string(settings.k_p_override)
                                               : std::string("from input file")) << "\n"
              << "Gravity ramp                         : "
              << (settings.gravity_ramp_steps > 0
                      ? "linear over " + std::to_string(settings.gravity_ramp_steps) + " step(s)"
                      : std::string("none (full body force from step 1)")) << "\n"
              << "Prescribed increment schedule        : ";
    if (settings.bc_increment_schedule.empty()) {
        std::cout << "none (factor 1 at every step)";
    } else {
        for (const auto& [first, factor] : settings.bc_increment_schedule)
            std::cout << "x" << factor << " from step " << first << "; ";
    }
    std::cout << "\n"
              << "Min nodal support for a free DOF     : "
              << (settings.min_nodal_volume_frac > 0.0
                      ? std::to_string(settings.min_nodal_volume_frac) + " of a cell"
                      : std::string("none (every touched node gets DOFs)"))
              << (settings.aggregate_weak_nodes ? " -> weak nodes aggregated" : "") << "\n"
              << "Conditioning tracking                 : "
              << (settings.track_conditioning ? "on (conditioning.csv)" : "off") << "\n"
              << "History field H                       : "
              << (!settings.is_phase_field ? "not updated (no phase field)"
                  : settings.freeze_history ? "frozen (as read from the input)" : "evolving") << "\n"
              << "Phase-field driving force             : "
              << (settings.pf_driver == PhaseFieldDriver::TensileStress
                      ? "tensile stress <sigma1>^2/(2E)"
                  : settings.pf_driver == PhaseFieldDriver::TensileStressThreshold
                      ? std::string("tensile stress with threshold sigma_c (sigmac_p, zeta_p)")
                      : std::string("spectral split of the strain")) << "\n"
              << "Water pressure in the crack           : "
              << (settings.water_pressure
                      ? "level " + std::to_string(settings.water_level_start) + " -> "
                            + std::to_string(settings.water_level_end) + " over "
                            + std::to_string(settings.water_ramp_steps) + " step(s)"
                      : std::string("none")) << "\n"
              << "Regime                                : "
              << (settings.is_transient ? "transient" : "stationary") << "\n";
    std::cout << "Time step size                        : ";
    if (settings.is_transient)
        std::cout << std::scientific << settings.dt << std::defaultfloat << "\n";
    else
        std::cout << "N/A\n";
    std::cout << "FLIP weight (1 = FLIP, 0 = PIC)       : ";
    if (settings.is_transient)
        std::cout << settings.flip_weight << "\n";
    else
        std::cout << "N/A\n";

    return settings;
}
