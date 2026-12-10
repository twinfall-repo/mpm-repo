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
//    3. resolve_run_settings()   — config + CLI + restart lookup + output folder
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

// =============================================================================
//  1. RunConfig — SCHEMA ONLY.
//
//  This struct declares the run parameters but holds NO meaningful values: the
//  fields are neutrally zero-initialized purely to avoid uninitialized reads.
//  The single source of truth for every value is config.json (see repo root),
//  which is required and must define every key below (load_config() errors if
//  any key is missing). The CLI then overrides a few of them.
//
//  data_dir / output_dir are the exception: they are not config keys, they are
//  derived at startup (data_dir from data_file, output_dir = the RUN_<ts> folder).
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
    std::string data_dir{};                          // derived from data_file at startup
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
//  3. Resolving a full run configuration (config file + CLI + restart lookup)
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

// Resolve a run's configuration from, in increasing precedence: the zero-initialized RunConfig
// fields, the mandatory JSON config file (--config=, default config.json), and the CLI
// (positional data_file / n_time_it / start_step / export_every, plus --k=). Also resolves the
// restart checkpoint for a warm start and creates the per-run RUN_<timestamp>/ output folder,
// copying the config and input DATA into it for provenance. Prints a run summary.
//
// Throws std::runtime_error on any fatal error (after printing a specific message to stderr), so
// the caller can just translate the exception into a non-zero exit code.
inline RunConfig resolve_run_settings(int argc, char** argv) {
    RunConfig settings;

    auto is_nonnegative_integer = [](const std::string& value) {
        return !value.empty() && std::all_of(value.begin(), value.end(),
                                              [](unsigned char c) { return std::isdigit(c) != 0; });
    };

    // Named flags are pulled out first so that they can appear anywhere on the command
    // line without shifting the positional arguments below.
    std::vector<std::string> pos_args;   // positional arguments only, pos_args[0] is argv[0]
    std::string config_path = "config.json";   // default; override with --config=<path>
    bool config_from_cli = false;
    bool k_override_from_cli = false;
    double k_cli_value = 0.0;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--config=", 0) == 0) {
            config_path = a.substr(9);
            config_from_cli = true;
        } else if (a.rfind("--k=", 0) == 0) {
            k_override_from_cli = true;
            k_cli_value = std::stod(a.substr(4));
        } else {
            pos_args.push_back(a);
        }
    }
    const int n_pos = static_cast<int>(pos_args.size());

    // The JSON config is mandatory. It overrides the built-in fallback defaults, and the
    // CLI (positional args and --k=) then overrides the config.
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
    // (A data_file given on the command line is left alone: it was typed in a shell, so it is
    // relative to the shell's working directory, which is what the user expects.)
    {
        const std::filesystem::path data_path(settings.data_file);
        if (data_path.is_relative()) {
            const std::filesystem::path config_dir =
                std::filesystem::path(config_path).parent_path();
            settings.data_file = (config_dir / data_path).lexically_normal().string();
        }
    }

    // CLI --k= wins over the config value.
    if (k_override_from_cli) {
        settings.k_p_override = k_cli_value;
    }

    // Checked here rather than where it is applied, so a bad value fails before the
    // input file is parsed.
    if (settings.k_p_override < 0.0 || settings.k_p_override >= 1.0) {
        std::cerr << "ERROR: k_p must lie in [0,1) (0 = keep the value from the input file), got "
                  << settings.k_p_override << "\n";
        throw std::runtime_error("k_p out of range");
    }

    int arg_index = 1;
    bool data_file_provided_via_cli = false;
    if (n_pos > 1) {
        const std::string& first_arg = pos_args[1];
        if (!is_nonnegative_integer(first_arg)) {
            settings.data_file = first_arg;
            data_file_provided_via_cli = true;
            arg_index = 2;
        }
    }

    if (n_pos > arg_index) {
        settings.n_time_it = std::stoi(pos_args[arg_index]);
    }
    if (n_pos > arg_index + 1) {
        settings.start_step = std::stoi(pos_args[arg_index + 1]);
    }
    if (n_pos > arg_index + 2) {
        settings.export_every_steps = std::max(1, std::stoi(pos_args[arg_index + 2]));
    }

    auto last_slash = settings.data_file.find_last_of("/");
    if (last_slash != std::string::npos) {
        settings.data_dir = settings.data_file.substr(0, last_slash + 1);
    }

    if (!data_file_provided_via_cli && settings.start_step > 0) {
        // Checkpoints are .json.gz; plain .json is still accepted for older ones
        const std::string exact_restart_stem =
            settings.data_dir + "DATA_restart_step_" + std::to_string(settings.start_step);

        if (std::filesystem::exists(exact_restart_stem + ".json.gz")) {
            settings.data_file = exact_restart_stem + ".json.gz";
        } else if (std::filesystem::exists(exact_restart_stem + ".json")) {
            settings.data_file = exact_restart_stem + ".json";
        } else {
            const std::string restart_prefix = "DATA_restart_step_";
            int best_step = -1;
            std::string best_file;

            std::error_code iter_ec;
            for (const auto& entry : std::filesystem::directory_iterator(settings.data_dir, iter_ec)) {
                if (iter_ec) {
                    break;
                }

                std::error_code type_ec;
                if (!entry.is_regular_file(type_ec) || type_ec) {
                    continue;
                }

                const std::string filename = entry.path().filename().string();
                if (filename.rfind(restart_prefix, 0) != 0) {
                    continue;
                }
                const auto ends_with = [&](const std::string& s) {
                    return filename.size() > restart_prefix.size() + s.size()
                        && filename.compare(filename.size() - s.size(), s.size(), s) == 0;
                };
                const std::string restart_suffix = ends_with(".json.gz") ? ".json.gz"
                                                 : ends_with(".json")    ? ".json" : "";
                if (restart_suffix.empty()) {
                    continue;
                }

                const std::string step_str = filename.substr(
                    restart_prefix.size(),
                    filename.size() - restart_prefix.size() - restart_suffix.size());

                if (!is_nonnegative_integer(step_str)) {
                    continue;
                }

                const int step = std::stoi(step_str);
                if (step <= settings.start_step && step > best_step) {
                    best_step = step;
                    best_file = entry.path().string();
                }
            }

            if (best_step >= 0) {
                settings.data_file = best_file;
                if (best_step != settings.start_step) {
                    std::cout << "Warning: requested restart step " << settings.start_step
                              << " not found. Falling back to latest available checkpoint at step "
                              << best_step << ".\n";
                    settings.start_step = best_step;
                }
            } else {
                std::cerr << "ERROR: start_step = " << settings.start_step
                          << " but no checkpoint DATA_restart_step_<n>.json[.gz] with n <= "
                          << settings.start_step << " in " << settings.data_dir << "\n"
                          << "  Copy the checkpoint there, or set start_step to 0 for a fresh run.\n";
                throw std::runtime_error("no restart checkpoint");
            }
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

    // Fresh per-run output folder RUN_<timestamp>/ inside the input data_dir. Every output
    // (visualization, residuals, load path, restart checkpoints) is written here, while inputs
    // are still read from data_dir. This keeps each run self-contained: no two runs can ever
    // clobber or interleave into each other's output files.
    settings.output_dir = settings.data_dir + "RUN_" + run_timestamp() + "/";
    {
        std::error_code ec;
        std::filesystem::create_directories(settings.output_dir, ec);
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
            const std::string data_base =
                std::filesystem::path(settings.data_file).filename().string();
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
