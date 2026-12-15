# TWINFALL

A 2D Material Point Method (MPM) code with a phase-field model of fracture, for rock-fall and
cliff-collapse problems. It can run quasi-static or transient (explicit dynamic), with particles
that move (MPM) or stay fixed (FEM on the background grid).

This page explains how to build the code and run a test case on a Linux machine. To run on the
cluster, see [apptainer/README.md](apptainer/README.md).

## 1. What you need

- Linux, with `git`, `cmake` (3.16 or newer), a C++20 compiler (GCC 10 or newer) and zlib. On
  Ubuntu:
  ```bash
  sudo apt install build-essential cmake git zlib1g-dev
  ```
- ParaView, to look at the results.
- MATLAB, only to generate the input of a new case or change an existing one.

The other libraries (Eigen, nlohmann/json, quadgrid, OpenBLAS, SuiteSparse, GoogleTest) come as
git submodules. You don't install them yourself.

## 2. Setup (once)

```bash
git clone --recurse-submodules git@github.com:twinfall-repo/mpm-repo.git
cd mpm-repo
./setup.sh 8        # 8 = number of parallel compile jobs
```

`setup.sh` downloads the submodules and compiles OpenBLAS and SuiteSparse into `external/install`.
This takes several minutes, and you only do it once per machine. After a `git pull` that moves a
submodule, run `git submodule update --init --recursive` again.

## 3. Run a case

Each test case is a folder under `data/`. Run it with:

```bash
./run.sh Hanging_block --static
./run.sh Hanging_block --transient
```

`run.sh` compiles TWINFALL in `build/` (the first time it compiles everything, then only what
changed) and runs the case. `./run.sh -h` prints every option and the list of available cases.

A case folder holds:

| File | What it is |
|---|---|
| `DATA.json` or `DATA.json.gz` | the input: particles, grid, materials, boundary conditions |
| `config.json` | the run parameters (solver, time step, number of steps, outputs) |
| `config_static.json`, `config_transient.json` | used instead of `config.json` with `--static` or `--transient` |
| `point_generator.m` | the MATLAB script that writes the `DATA` file |

Cases with only one config run without a flag. Cases with `config_static.json` and
`config_transient.json` need `--static` or `--transient`. You can also give the path of a
config file: `./run.sh data/Hanging_block/my_config.json`.

Everything about a run (input file, number of steps, start step, output cadence) is set in the
config, never on the command line. The copy of the config in the run folder is then a complete
record of the run.

## 4. Results

Each run writes to a new folder, `data/<case>/RUN_<timestamp>/`, so runs never overwrite each other.
It contains:

- `particles_time_<n>.vtp`: particle fields, such as displacement, stress, phase field and
  history field (`.csv` if `particle_export_format` is `"csv"`)
- `grid_time_<n>.vts`: grid fields
- `kinetic_energy.csv` (transient runs): kinetic energy and maximum velocity at every step
- `energies.csv` (transient runs): kinetic, elastic and fracture energy, work of the external
  forces, and their balance `E_bal = E_kin + E_el + E_frac - W_ext`, at every step. `E_bal` starts
  from the energy of the initial state (for example a seeded crack): what matters is its change
- `residuals_elasticity.csv`, `residuals_phasefield.csv`, `equilibrium_defect.csv` (quasi-static
  runs): convergence of the solver at every step
- `load_path_diagram.csv` (only when a displacement is imposed): reaction force at every step
- `step_timings.csv`: computing time of every step, for performance checks
- `DATA_restart_step_<n>.json.gz`: restart checkpoints
- a copy of the config and of the input `DATA` file, so you can always tell what produced the
  results

Open the `particles_time_*.vtp` series in ParaView. The fields written are listed in
`particle_fields_to_export` and `grid_fields_to_export` in the config. With `is_phase_field`
false, the phase-field fields (phase field, history field, Gc, ell0, k) are not written.

## 5. Restart a run

Checkpoints are written every `restart_every_steps` steps, in the run folder. To continue a run
from step `n`, set `start_step` to `n` in the config, together with the number of steps to run:

```
"n_time_it": 14000,      // 14000 more steps
"start_step": 5000,      // from the checkpoint of step 5000
```

and run the case as usual (`./run.sh Hanging_block --transient`). The code looks for
`DATA_restart_step_5000.json.gz` in the case folder and in all its `RUN_*/` folders:

- **one found**: the run restarts from it and prints which file it is;
- **more than one** (two runs both reached step 5000): the run stops and lists them. Choose one by
  setting `data_file` to it, for example `"data_file": "RUN_<timestamp>/DATA_restart_step_5000.json.gz"`;
- **none**: the run stops and lists the checkpoints that exist, folder by folder.

If `data_file` names a checkpoint, `start_step` must be its step, or the run stops. Remember to
set `start_step` back to 0 (and `data_file` back to the input) for a fresh run. The restarted run
writes to its own new `RUN_<timestamp>/` folder in the case folder.

A run made on the cluster is packed into `RUN_<timestamp>.tar.zst`: unpack it in the case folder
first (`tar -I zstd -xf RUN_<timestamp>.tar.zst`).

## 6. The config file

The config is JSON with `//` comments, and each key is explained by its comment. Every key is
required: if one is missing, the run stops and lists it. The struct `RunConfig` in
[src/RunConfig.h](src/RunConfig.h) documents every key.

The keys you will change most often:

| Key | Meaning |
|---|---|
| `is_transient`, `dt` | quasi-static or explicit dynamic, and the time step |
| `isMPM` | `true`: particles move (MPM); `false`: particles stay fixed |
| `is_phase_field`, `is_elasticity` | which problems are solved (`is_elasticity` is read only by quasi-static runs) |
| `n_time_it`, `start_step` | number of steps, and the step to start from (0 = fresh run) |
| `export_every_steps`, `restart_every_steps` | how often results and checkpoints are written |
| `data_file` | the input file, relative to the config |

## 7. A new case

1. Make a folder `data/<new_case>/`.
2. Write `point_generator.m` in that folder (start from the one of a similar case) and run it in
   MATLAB to produce `DATA.json`.
3. Copy a `config.json` from a similar case and set `data_file` and the parameters.
4. Run `./run.sh <new_case>`.

## 8. Tests

```bash
./run.sh --test            # builds the test suite in build-tests/ and runs it
./run.sh --test -L unit    # only the unit tests
```

The tests also run on GitHub for every pull request.

## Notes

- Large cases need several GB of RAM. Check `free -m` before you start one on a laptop.
- `TWINFALL_BUILD=<folder> ./run.sh ...` builds in another folder, for example to keep a
  different version of the binary.
