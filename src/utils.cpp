#include "utils.h"
#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <cstdint>
#include <cstring>
#include <zlib.h>
#include <stdexcept>
#include <cmath>
#include <deque>
#include <functional>
#include <future>

namespace {
// Water force: |grad c| below this over l0 leaves the normal of the shell undefined, no force
constexpr double water_min_grad_c_l0 = 1e-3;
}


namespace {

std::string base64_encode(const unsigned char* data, size_t len) {
    static const char kEncodeTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    std::string out;
    out.reserve(((len + 2) / 3) * 4);

    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                                (static_cast<uint32_t>(data[i + 1]) << 8) |
                                static_cast<uint32_t>(data[i + 2]);
        out.push_back(kEncodeTable[(triple >> 18) & 0x3F]);
        out.push_back(kEncodeTable[(triple >> 12) & 0x3F]);
        out.push_back(kEncodeTable[(triple >> 6) & 0x3F]);
        out.push_back(kEncodeTable[triple & 0x3F]);
        i += 3;
    }

    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t triple = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kEncodeTable[(triple >> 18) & 0x3F]);
        out.push_back(kEncodeTable[(triple >> 12) & 0x3F]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                                (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kEncodeTable[(triple >> 18) & 0x3F]);
        out.push_back(kEncodeTable[(triple >> 12) & 0x3F]);
        out.push_back(kEncodeTable[(triple >> 6) & 0x3F]);
        out.push_back('=');
    }

    return out;
}

// Compress data with zlib and encode following the VTK spec:
// VTK expects the header and the compressed data base64-encoded SEPARATELY
// and then concatenated as two base64 strings.
//
// Header (4 x uint32_t, base64-encoded on its own):
//   [num_blocks=1][uncompressed_block_size][last_partial_block_size][compressed_block_size]
// Data (compressed bytes, base64-encoded on its own):
//   zlib-deflated raw bytes
template <typename T>
std::string vtk_binary_payload(const std::vector<T>& values) {
    const uLongf uncompressed_size = static_cast<uLongf>(values.size() * sizeof(T));

    uLongf compressed_size = compressBound(uncompressed_size);
    std::vector<uint8_t> compressed(compressed_size);

    // Z_BEST_SPEED: same file size as Z_BEST_COMPRESSION on these arrays (doubles barely
    // compress), about 10x faster
    if (compress2(compressed.data(), &compressed_size,
                  reinterpret_cast<const Bytef*>(values.data()),
                  uncompressed_size,
                  Z_BEST_SPEED) != Z_OK) {
        throw std::runtime_error("zlib compression failed in vtk_binary_payload");
    }
    compressed.resize(compressed_size);

    // VTK compressed header: 4 x uint32_t — base64-encoded independently
    const uint32_t header[4] = {
        1,                                          // number of blocks
        static_cast<uint32_t>(uncompressed_size),   // uncompressed block size
        static_cast<uint32_t>(uncompressed_size),   // last partial block size (same: 1 block)
        static_cast<uint32_t>(compressed_size)      // compressed block size
    };

    // Encode header and data SEPARATELY, then concatenate — this is what VTK expects
    std::string result = base64_encode(reinterpret_cast<const uint8_t*>(header), sizeof(header));
    result            += base64_encode(compressed.data(), compressed_size);
    return result;
}

}

std::string read_input_file(const std::string& path) {
    gzFile in = gzopen(path.c_str(), "rb");
    if (!in) throw std::runtime_error("Cannot open input file " + path);
    std::string text;
    char buf[1 << 16];
    int n;
    while ((n = gzread(in, buf, sizeof(buf))) > 0) text.append(buf, n);
    if (gzclose(in) != Z_OK || n < 0) throw std::runtime_error("Cannot read input file " + path);
    return text;
}

// Function to export simulation results for visualization
void export_data(const particles_t& ptcls,
                const std::map<std::string, std::vector<double>>& grid_vars,
                const std::string& dataDir, 
                int time, 
                const std::string& label,
                const std::vector<std::string>& particle_fields,
                const std::string& particle_export_format,
                const std::vector<std::string>& grid_fields,
                bool export_grid) {
    
    // step padded to 6 digits, so that the files sort in step order
    std::ostringstream step_str;
    step_str << std::setw(6) << std::setfill('0') << time;
    std::string time_label = label.empty() ? step_str.str() : label + "_" + step_str.str();
    
    // Build selected particle field list
    std::vector<std::string> valid_fields;
    if (particle_fields.empty()) {
        valid_fields = {"x", "y", "z"};
        for (const auto& [name, values] : ptcls.dprops) {
            valid_fields.push_back(name);
        }
        for (const auto& [name, values] : ptcls.iprops) {
            valid_fields.push_back(name);
        }
    } else {
        valid_fields.reserve(particle_fields.size());

        for (const auto& field : particle_fields) {
            if (field == "x" || field == "y" ||
                ptcls.dprops.find(field) != ptcls.dprops.end() ||
                ptcls.iprops.find(field) != ptcls.iprops.end()) {
                valid_fields.push_back(field);
            } else {
                std::cerr << "Warning: particle field '" << field << "' not found, skipping export." << std::endl;
            }
        }
    }

    if (std::find(valid_fields.begin(), valid_fields.end(), "z") == valid_fields.end()) {
        valid_fields.push_back("z");
    }

    std::vector<std::string> vtp_point_data_fields;
    vtp_point_data_fields.reserve(valid_fields.size());
    for (const auto& field : valid_fields) {
        if (field != "x" && field != "y" && field != "z") {
            vtp_point_data_fields.push_back(field);
        }
    }

    auto particle_value = [&](const std::string& field, idx_t ip) -> double {
        if (field == "x") {
            return ptcls.x[ip];
        }
        if (field == "y") {
            return ptcls.y[ip];
        }
        if (field == "z") {
            return 0.0;
        }
        if (auto it = ptcls.dprops.find(field); it != ptcls.dprops.end()) {
            return it->second[ip];
        }
        if (auto it = ptcls.iprops.find(field); it != ptcls.iprops.end()) {
            return static_cast<double>(it->second[ip]);
        }
        return 0.0;
    };

    // Export particle data
    std::string filename;
    if (particle_export_format == "vtp") {
        filename = dataDir + "particles_" + time_label + ".vtp";
        std::ofstream outfile(filename);

        outfile << "<?xml version=\"1.0\"?>\n";
        // compressor attribute added for zlib compression
        outfile << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\" compressor=\"vtkZLibDataCompressor\">\n";
        outfile << "  <PolyData>\n";
        outfile << "    <Piece NumberOfPoints=\"" << ptcls.num_particles
                << "\" NumberOfVerts=\"" << ptcls.num_particles
                << "\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n";

        outfile << "      <PointData>\n";
        for (const auto& field : vtp_point_data_fields) {
            std::vector<double> values(ptcls.num_particles, 0.0);
            for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                values[ip] = particle_value(field, ip);
            }
            outfile << "        <DataArray type=\"Float64\" Name=\"" << field << "\" format=\"binary\">"
                    << vtk_binary_payload(values)
                    << "</DataArray>\n";
        }
        outfile << "      </PointData>\n";

        outfile << "      <Points>\n";
        std::vector<double> points;
        points.reserve(ptcls.num_particles * 3);
        for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
            points.push_back(ptcls.x[ip]);
            points.push_back(ptcls.y[ip]);
            points.push_back(0.0);
        }
        outfile << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"binary\">"
                << vtk_binary_payload(points)
                << "</DataArray>\n";
        outfile << "      </Points>\n";

        outfile << "      <Verts>\n";
        std::vector<int64_t> connectivity(ptcls.num_particles, 0);
        for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
            connectivity[ip] = static_cast<int64_t>(ip);
        }
        outfile << "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"binary\">"
                << vtk_binary_payload(connectivity)
                << "</DataArray>\n";

        std::vector<int64_t> offsets(ptcls.num_particles, 0);
        for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
            offsets[ip] = static_cast<int64_t>(ip + 1);
        }
        outfile << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"binary\">"
                << vtk_binary_payload(offsets)
                << "</DataArray>\n";
        outfile << "      </Verts>\n";

        outfile << "    </Piece>\n";
        outfile << "  </PolyData>\n";
        outfile << "</VTKFile>\n";
        outfile.close();
    } else {
        filename = dataDir + "particles_" + time_label + ".csv";
        std::ofstream outfile(filename);
        if (valid_fields.empty()) {
            ptcls.print<particles_t::output_format::csv>(outfile);
        } else {
            for (size_t i = 0; i < valid_fields.size(); ++i) {
                outfile << valid_fields[i];
                if (i + 1 < valid_fields.size()) {
                    outfile << ",";
                }
            }
            outfile << "\n";

            for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
                for (size_t i = 0; i < valid_fields.size(); ++i) {
                    const auto& field = valid_fields[i];
                    outfile << particle_value(field, ip);

                    if (i + 1 < valid_fields.size()) {
                        outfile << ",";
                    }
                }
                outfile << "\n";
            }
        }
        outfile.close();
    }
    std::cout << "Exported particle data (" << particle_export_format << ") to " << filename << std::endl;
    
    // Export grid data to VTS (only when export_grid is true)
    // empty grid_fields = geometry only; otherwise export the listed fields
    if (export_grid) {
        std::string grid_filename = dataDir + "grid_" + time_label + ".vts";
        {
            std::map<std::string, std::vector<double>> grid_vars_filtered;
            for (const auto& name : grid_fields) {
                auto it = grid_vars.find(name);
                if (it != grid_vars.end()) {
                    grid_vars_filtered[name] = it->second;
                } else {
                    std::cerr << "Warning: grid field '" << name << "' not found, skipping export." << std::endl;
                }
            }
            ptcls.grid.vtk_export(grid_filename.c_str(), grid_vars_filtered);
        }
        std::cout << "Exported grid data to " << grid_filename << std::endl;
    }
}

// TimingBreakdown implementation
void TimingBreakdown::add(const std::string& label, double value_seconds) {
    seconds_by_label[label] += value_seconds;
}

void TimingBreakdown::merge(const TimingBreakdown& other) {
    for (const auto& [label, value] : other.seconds_by_label) {
        seconds_by_label[label] += value;
    }
}

void TimingBreakdown::print_sorted(const std::string& title, double normalize) const {
    std::vector<std::pair<std::string, double>> rows;
    rows.reserve(seconds_by_label.size());
    for (const auto& [label, value] : seconds_by_label) {
        rows.emplace_back(label, value / normalize);
    }

    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    std::cout << title << "\n";
    for (const auto& [label, value] : rows) {
        std::cout << "    - " << std::left << std::setw(30) << label
                  << " : " << std::right << std::fixed << std::setprecision(6)
                  << value << " s\n";
    }
}

// Stepper class implementation
stepper::stepper(std::vector<double> &x_, std::vector<double> &y_,
                 std::vector<double> &ux_, std::vector<double> &uy_)
    : x(x_), y(y_), ux(ux_), uy(uy_) {}

void stepper::operator()(int n) {
    // Update particle positions
        x[n] += ux[n];
        y[n] += uy[n];
    
}

// Template implementation for exporting Eigen dense matrices/vectors to CSV format
template<typename Derived>
void exportEigenToCSV(const Eigen::MatrixBase<Derived>& matrix, 
                      const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl;
        return;
    }
    
    file << std::setprecision(16);
    
    // Export as CSV: each row on a line, values separated by commas
    for (int i = 0; i < matrix.rows(); ++i) {
        for (int j = 0; j < matrix.cols(); ++j) {
            file << matrix(i, j);
            if (j < matrix.cols() - 1) file << ",";
        }
        file << "\n";
    }
    
    file.close();
    std::cout << "Exported matrix (" << matrix.rows() << "x" << matrix.cols() 
              << ") to " << filename << std::endl;
}

// Explicit template instantiations for common types
template void exportEigenToCSV(const Eigen::MatrixBase<Eigen::MatrixXd>&, const std::string&);
template void exportEigenToCSV(const Eigen::MatrixBase<Eigen::VectorXd>&, const std::string&);

// Template implementation for exporting Eigen sparse matrices to CSV format (COO format)
template<typename Scalar>
void exportEigenToCSV(const Eigen::SparseMatrix<Scalar>& matrix, 
                      const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl;
        return;
    }
    
    file << std::setprecision(16);
    
    // Export sparse matrix in COO (coordinate) format: row, col, value
    // First line: rows, cols, nnz
    file << matrix.rows() << "," << matrix.cols() << "," << matrix.nonZeros() << "\n";
    
    // Subsequent lines: row (1-based), col (1-based), value
    for (int k = 0; k < matrix.outerSize(); ++k) {
        for (typename Eigen::SparseMatrix<Scalar>::InnerIterator it(matrix, k); it; ++it) {
            file << (it.row() + 1) << "," << (it.col() + 1) << "," << it.value() << "\n";
        }
    }
    
    file.close();
    std::cout << "Exported sparse matrix (" << matrix.rows() << "x" << matrix.cols() 
              << ", " << matrix.nonZeros() << " nnz) to " << filename << std::endl;
}

// Explicit instantiations for sparse matrices
template void exportEigenToCSV(const Eigen::SparseMatrix<double>&, const std::string&);

namespace {
// Checkpoint arrays are cut into slices of this many values, each formatted and compressed
// on its own thread; memory in flight stays at a few slices, whatever the size of the run
constexpr std::size_t checkpoint_values_per_slice = 1 << 18;
constexpr std::size_t checkpoint_threads = 4;

// `text` as one complete gzip member; members written one after another form a valid .gz file.
// Level 1: on checkpoints, about 43% of the size at 1/5 of the time of the default level 6.
std::string gzip_member(const std::string& text) {
    z_stream zs{};
    if (deflateInit2(&zs, 1, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("gzip: could not initialise the compressor");
    }
    std::string out(deflateBound(&zs, static_cast<uLong>(text.size())), '\0');
    zs.next_in   = reinterpret_cast<Bytef*>(const_cast<char*>(text.data()));
    zs.avail_in  = static_cast<uInt>(text.size());
    zs.next_out  = reinterpret_cast<Bytef*>(out.data());
    zs.avail_out = static_cast<uInt>(out.size());
    const int rc = deflate(&zs, Z_FINISH);
    out.resize(zs.total_out);
    deflateEnd(&zs);
    if (rc != Z_STREAM_END) throw std::runtime_error("gzip: compression failed");
    return out;
}
}

void write_restart_checkpoint(const std::string& filename,
                              const particles_t& ptcls,
                              const std::map<std::string, std::vector<double>>& grid_vars,
                              const std::map<std::string, std::vector<int>>& bc_info,
                              const std::map<std::string, std::vector<double>>& bc_info_val,
                              const nlohmann::json& grid_properties,
                              int step,
                              double F_load_top_accumulated_x,
                              double F_load_top_accumulated_y,
                              double W_ext)
{
    // 1) Split the JSON text into chunks: each produces its piece of text when called.
    //    Literal text (keys, brackets) is held in `pending` and attached to the next chunk.
    std::vector<std::function<std::string()>> chunks;
    std::string pending;
    auto flush_pending = [&]() {
        chunks.push_back([text = std::move(pending)] { return text; });
        pending.clear();
    };
    auto add_array = [&](const auto& values) {
        using value_t = typename std::decay_t<decltype(values)>::value_type;
        pending += '[';
        for (std::size_t b = 0; b < values.size(); b += checkpoint_values_per_slice) {
            const std::size_t e = std::min(values.size(), b + checkpoint_values_per_slice);
            std::string prefix = std::move(pending) + (b > 0 ? "," : "");
            pending.clear();
            chunks.push_back([prefix = std::move(prefix), &values, b, e] {
                std::string s = nlohmann::json(std::vector<value_t>(values.begin() + b,
                                                                    values.begin() + e)).dump();
                return prefix + s.substr(1, s.size() - 2);   // slice without its own brackets
            });
        }
        pending += ']';
    };
    bool first = true;
    auto add_key = [&](const std::string& key) {
        pending += (first ? "{" : ",") + nlohmann::json(key).dump() + ":";
        first = false;
    };
    auto add_value = [&](const std::string& key, const nlohmann::json& value) {
        add_key(key);
        pending += value.dump();
    };
    auto add_map = [&](const std::string& key, const auto& map) {
        add_key(key);
        pending += '{';
        bool first_entry = true;
        for (const auto& [name, values] : map) {
            pending += (first_entry ? "" : ",") + nlohmann::json(name).dump() + ":";
            add_array(values);
            first_entry = false;
        }
        pending += '}';
    };

    add_value("num_particles", ptcls.num_particles);
    add_key("x");  add_array(ptcls.x);
    add_key("y");  add_array(ptcls.y);
    add_map("dprops", ptcls.dprops);
    add_map("iprops", ptcls.iprops);
    add_map("grid_vars", grid_vars);
    add_map("node_info", bc_info);
    if (!bc_info_val.empty()) add_map("node_info_val", bc_info_val);
    add_value("grid_properties", grid_properties);
    add_value("saved_step", step);
    add_value("F_load_top_accumulated_x", F_load_top_accumulated_x);
    add_value("F_load_top_accumulated_y", F_load_top_accumulated_y);
    add_value("W_ext", W_ext);
    pending += '}';
    flush_pending();

    // 2) Format and compress up to checkpoint_threads chunks at once, writing them in order.
    //    Written to .tmp and renamed only once complete, so an interrupted save never leaves a
    //    valid-looking checkpoint.
    const std::string tmp_filename = filename + ".tmp";
    std::ofstream out(tmp_filename, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Could not open restart checkpoint file for writing: " + tmp_filename);
    }
    std::deque<std::future<std::string>> in_flight;
    auto write_oldest = [&]() {
        const std::string member = in_flight.front().get();
        in_flight.pop_front();
        out.write(member.data(), static_cast<std::streamsize>(member.size()));
    };
    try {
        for (const auto& chunk : chunks) {
            if (in_flight.size() == checkpoint_threads) write_oldest();
            in_flight.push_back(std::async(std::launch::async,
                                           [&chunk] { return gzip_member(chunk()); }));
        }
        while (!in_flight.empty()) write_oldest();
        out.close();
        if (!out) throw std::runtime_error("Could not write restart checkpoint file: " + tmp_filename);
    } catch (...) {
        in_flight.clear();   // waits for the running threads before their data goes away
        out.close();
        std::filesystem::remove(tmp_filename);
        throw;
    }
    std::filesystem::rename(tmp_filename, filename);
}

// ---------------------------------------------------------------------------
//  Output cadence
// ---------------------------------------------------------------------------

bool output_is_due(int current_step,
                   int start_step,
                   int every,
                   int window_tstart,
                   int window_tstop,
                   int window_every) {
    const bool has_window = (window_tstart >= 0) && (window_tstop >= window_tstart);
    const bool in_window  = has_window &&
                            (current_step >= window_tstart) &&
                            (current_step <= window_tstop);
    return in_window
        ? ((current_step - window_tstart) % window_every == 0)
        : ((current_step - start_step) % every == 0);
}

// ---------------------------------------------------------------------------
//  CSV logs
// ---------------------------------------------------------------------------

std::ofstream open_csv_log(const std::string& filename, const std::string& header) {
    const bool is_new = !std::filesystem::exists(filename);
    std::ofstream out(filename, std::ios::app);
    if (is_new) out << header << "\n";
    return out;
}

void append_load_path_row(const std::string& output_dir, int step, double F_load) {
    std::ofstream out = open_csv_log(output_dir + "load_path_diagram.csv", "step,F_load");
    out << step << ","
        << std::scientific << std::setprecision(10) << F_load << "\n";
}

InternalEnergies compute_internal_energies(const particles_t& ptcls,
                                           const std::map<std::string, std::vector<double>>& grid_vars,
                                           const particle_Bmatrices& Bmatrices,
                                           bool is_phase_field) {
    InternalEnergies e;
    const auto& V_p = ptcls.dprops.at("V_p");
    const auto& eps_xx = ptcls.dprops.at("eps_xx_p");
    const auto& eps_yy = ptcls.dprops.at("eps_yy_p");
    const auto& gamma_xy = ptcls.dprops.at("gamma_xy_p");
    const auto& sigma_xx = ptcls.dprops.at("sigma_xx_p");
    const auto& sigma_yy = ptcls.dprops.at("sigma_yy_p");
    const auto& sigma_xy = ptcls.dprops.at("sigma_xy_p");
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        e.elastic += 0.5 * V_p[ip] * (sigma_xx[ip] * eps_xx[ip] + sigma_yy[ip] * eps_yy[ip]
                                      + sigma_xy[ip] * gamma_xy[ip]);
    }
    if (!is_phase_field) return e;

    const auto& c_g = grid_vars.at("ph_field_g");
    const auto& c_p = ptcls.dprops.at("ph_field_p");
    const auto& Gc_p = ptcls.dprops.at("Gc_p");
    const auto& ell0_p = ptcls.dprops.at("ell0_p");
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        double dc_dx = 0.0, dc_dy = 0.0;
        for (const auto& entry : Bmatrices[ip]) {
            dc_dx += entry.matrix(0, 0) * c_g[entry.node];
            dc_dy += entry.matrix(1, 1) * c_g[entry.node];
        }
        const double d = 1.0 - c_p[ip];
        const double l0 = ell0_p[ip];
        e.fracture += V_p[ip] * Gc_p[ip]
                    * (d * d / (4.0 * l0) + l0 * (dc_dx * dc_dx + dc_dy * dc_dy));
    }
    return e;
}

double external_work_increment(const std::map<std::string, std::vector<double>>& grid_vars,
                               const std::vector<double>& vx_g_old,
                               const std::vector<double>& vy_g_old,
                               double dt) {
    const auto& f_x = grid_vars.at("f_ext_x_g");
    const auto& f_y = grid_vars.at("f_ext_y_g");
    const auto& vx = grid_vars.at("vx_g");
    const auto& vy = grid_vars.at("vy_g");
    double power = 0.0;
    for (std::size_t i = 0; i < vx.size(); ++i) {
        power += 0.5 * (f_x[i] * (vx_g_old[i] + vx[i]) + f_y[i] * (vy_g_old[i] + vy[i]));
    }
    return dt * power;
}

void append_step_timing_row(const std::string& output_dir,
                            int step,
                            int start_step,
                            double t_step_total_s) {
    const std::string filename = output_dir + "step_timings.csv";
    const bool write_header = !std::filesystem::exists(filename) || (step == start_step + 1);
    std::ofstream out(filename, std::ios::app);
    if (write_header) out << "step,t_total_s\n";
    out << step << ","
        << std::scientific << std::setprecision(10) << t_step_total_s << "\n";
}

// ---------------------------------------------------------------------------
//  Particle setup
// ---------------------------------------------------------------------------

void apply_k_p_override(particles_t& ptcls, double k_p_override) {
    if (k_p_override == 0.0) return;   // 0 = keep the value from the input file

    auto& k_p = ptcls.dprops.at("k_p");
    const auto old_range = std::minmax_element(k_p.begin(), k_p.end());
    std::cout << "Overriding k_p: input file had ["
              << *old_range.first << ", " << *old_range.second << "], using "
              << k_p_override << " for all " << ptcls.num_particles
              << " particles\n";
    std::fill(k_p.begin(), k_p.end(), k_p_override);
}

double gravity_load_factor(int current_step, int gravity_ramp_steps) {
    if (gravity_ramp_steps <= 0) return 1.0;   // no ramp: full body force from the first step
    return std::min(1.0, static_cast<double>(current_step) /
                         static_cast<double>(gravity_ramp_steps));
}

double bc_increment_factor(int step, const std::vector<std::pair<int, double>>& schedule) {
    double factor = 1.0;
    for (const auto& [first, f] : schedule) {
        if (first > step) break;
        factor = f;
    }
    return factor;
}

double bc_increment_accumulated(int step, const std::vector<std::pair<int, double>>& schedule) {
    double sum = 0.0;
    for (int s = 1; s <= step; ++s) sum += bc_increment_factor(s, schedule);
    return sum;
}

// ---------------------------------------------------------------------------
//  Grid bookkeeping and diagnostics
// ---------------------------------------------------------------------------

std::vector<double> compute_nodal_volume(const particles_t& ptcls, idx_t num_nodes) {
    const auto& V_p_arr = ptcls.dprops.at("V_p");
    std::vector<double> V_I(num_nodes, 0.0);
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        auto icell = ptcls.grid[ptcls.ptcl_to_grd[ip]];
        for (int inode = 0; inode < 4; ++inode)
            V_I[icell.gt(inode)] += icell.shp(ptcls.x[ip], ptcls.y[ip], inode) * V_p_arr[ip];
    }
    return V_I;
}

void compute_nodal_volume(const particles_t& ptcls,
                          std::map<std::string, std::vector<double>>& grid_vars,
                          idx_t num_nodes) {
    grid_vars["V_I_g"] = compute_nodal_volume(ptcls, num_nodes);
}

void append_conditioning_row(const std::string& output_dir,
                             int step, int ext_it, int int_it,
                             const LinearSolver::ConditioningEstimate& ce,
                             const ElasticityDOFMapping& dof_map,
                             const std::vector<double>& nodal_volume,
                             const std::map<std::string, std::vector<double>>& grid_vars,
                             const particles_t& ptcls,
                             const WeakNodeAggregation* agg) {
    // the screening threshold used so far, kept as the reference for "weak"
    constexpr double weak_frac = 0.05;
    const double hx = ptcls.grid.hx();
    const double hy = ptcls.grid.hy();
    const double cell = hx * hy;
    const idx_t nodes_per_col = ptcls.grid.num_rows() + 1;   // node = row + col * nodes_per_col
    const auto& Dux = grid_vars.at("Dux");
    const auto& Duy = grid_vars.at("Duy");
    const idx_t n_free = agg ? agg->n_free_red : dof_map.ndofs.x + dof_map.ndofs.y;

    // lambda_min eigenvector in the full layout
    Eigen::VectorXd v_min;
    if (ce.valid) v_min = agg ? Eigen::VectorXd(agg->T * ce.v_min) : ce.v_min;

    idx_t node_peak = -1, node_min = -1;
    double v_peak = 0.0;
    double min_frac = std::numeric_limits<double>::infinity();
    idx_t n_lt_5 = 0, n_lt_1 = 0, n_lt_01 = 0;
    double max_du_weak = 0.0, max_du_rest = 0.0;
    for (idx_t n = 0; n < static_cast<idx_t>(nodal_volume.size()); ++n) {
        const idx_t px = dof_map.pivot.x[n];
        const idx_t py = dof_map.pivot.y[n];
        if (px <= 0 && py <= 0) continue;   // no free DOF
        const double frac = nodal_volume[n] / cell;

        const double du = std::hypot(Dux[n], Duy[n]);
        double& max_du = (frac < weak_frac) ? max_du_weak : max_du_rest;
        max_du = std::max(max_du, du);

        if (agg && agg->weak_node[n]) continue;   // no unknowns of its own
        if (ce.valid) {
            const double vx = (px > 0) ? std::abs(v_min[px - 1]) : 0.0;
            const double vy = (py > 0) ? std::abs(v_min[dof_map.ndofs.x + py - 1]) : 0.0;
            if (std::max(vx, vy) > v_peak) { v_peak = std::max(vx, vy); node_peak = n; }
        }
        if (frac < min_frac) { min_frac = frac; node_min = n; }
        if (frac < 0.05)  ++n_lt_5;
        if (frac < 0.01)  ++n_lt_1;
        if (frac < 0.001) ++n_lt_01;
    }

    // cells holding a single particle: zero-energy modes, singular K without stabilization
    std::vector<int> ptcls_in_cell(ptcls.grid.num_rows() * ptcls.grid.num_cols(), 0);
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) ++ptcls_in_cell[ptcls.ptcl_to_grd[ip]];
    const idx_t n_cells_1ptcl = std::count(ptcls_in_cell.begin(), ptcls_in_cell.end(), 1);

    auto node_x = [&](idx_t n) { return static_cast<double>(n / nodes_per_col) * hx; };
    auto node_y = [&](idx_t n) { return static_cast<double>(n % nodes_per_col) * hy; };
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::ofstream out = open_csv_log(output_dir + "conditioning.csv",
        "step,ext_it,int_it,n_free,solver,backward_err,lambda_min,lambda_max,kappa,it_min,it_max,"
        "x_vmin,y_vmin,VI_frac_at_vmin,min_VI_frac,x_min_VI,y_min_VI,"
        "n_VI_lt_5pc,n_VI_lt_1pc,n_VI_lt_0p1pc,max_Du_weak,max_Du_rest,n_cells_1ptcl,"
        "n_weak,n_aggregated,n_pinned,max_weight");
    out << step << "," << ext_it << "," << int_it << "," << n_free << ","
        << (ce.solver.empty() ? "none" : ce.solver) << ","
        << std::scientific << std::setprecision(6) << ce.backward_err << ",";
    if (ce.valid) {
        out << ce.lambda_min << "," << ce.lambda_max << "," << ce.lambda_max / ce.lambda_min << ","
            << ce.it_min << "," << ce.it_max << ",";
    } else {
        out << nan << "," << nan << "," << nan << "," << ce.it_min << "," << ce.it_max << ",";
    }
    if (node_peak >= 0) {
        out << node_x(node_peak) << "," << node_y(node_peak) << ","
            << nodal_volume[node_peak] / cell << ",";
    } else {
        out << nan << "," << nan << "," << nan << ",";
    }
    if (node_min >= 0) {
        out << min_frac << "," << node_x(node_min) << "," << node_y(node_min) << ",";
    } else {
        out << nan << "," << nan << "," << nan << ",";
    }
    out << n_lt_5 << "," << n_lt_1 << "," << n_lt_01 << ","
        << max_du_weak << "," << max_du_rest << "," << n_cells_1ptcl << ","
        << (agg ? agg->n_weak : 0) << "," << (agg ? agg->n_aggregated : 0) << ","
        << (agg ? agg->n_pinned : 0) << "," << (agg ? agg->max_weight : 0.0) << "\n";

    std::cout << "    Conditioning: lambda_min = " << std::scientific << std::setprecision(3)
              << (ce.valid ? ce.lambda_min : nan) << ", lambda_max = " << (ce.valid ? ce.lambda_max : nan)
              << ", kappa = " << (ce.valid ? ce.lambda_max / ce.lambda_min : nan)
              << " | min V_I = " << min_frac << " cell, nodes < 5%: " << n_lt_5
              << ", 1-particle cells: " << n_cells_1ptcl
              << std::defaultfloat << "\n";
}

idx_t flag_particles_leaving_grid(const particles_t& ptcls,
                                  std::vector<char>& out_of_grid,
                                  int current_step) {
    const double x_max = ptcls.grid.num_cols() * ptcls.grid.hx();
    const double y_max = ptcls.grid.num_rows() * ptcls.grid.hy();
    const auto& Dux_p = ptcls.dprops.at("Dux_p");
    const auto& Duy_p = ptcls.dprops.at("Duy_p");

    std::vector<idx_t> escaped;
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        const double x_new = ptcls.x[ip] + Dux_p[ip];
        const double y_new = ptcls.y[ip] + Duy_p[ip];
        if (x_new < 0.0 || x_new >= x_max || y_new < 0.0 || y_new >= y_max) {
            out_of_grid[ip] = 1;
            escaped.push_back(ip);
        }
    }

    if (!escaped.empty()) {
        std::cerr << "\n  WARNING: " << escaped.size() << " particle(s) would leave the grid "
                  << "[0," << x_max << "] x [0," << y_max << "] at step " << current_step
                  << ". Freezing them: position not updated, state not committed.\n";
        const size_t n_show = std::min<size_t>(escaped.size(), 5);
        for (size_t k = 0; k < n_show; ++k) {
            const idx_t ip = escaped[k];
            std::cerr << "    particle " << ip
                      << ": (" << ptcls.x[ip] << ", " << ptcls.y[ip] << ")"
                      << " -> (" << ptcls.x[ip] + Dux_p[ip]
                      << ", " << ptcls.y[ip] + Duy_p[ip] << ")\n";
        }
        if (escaped.size() > n_show) {
            std::cerr << "    ... and " << (escaped.size() - n_show) << " more\n";
        }
        std::cerr << std::endl;
    }

    return static_cast<idx_t>(escaped.size());
}

// ---------------------------------------------------------------------------
//  Load path
// ---------------------------------------------------------------------------

double compute_load_path_force(const particles_t& ptcls,
                               std::map<std::string, std::vector<double>>& grid_vars,
                               const particle_Bmatrices& Bmatrices,
                               const std::vector<double>& sigma_xx_old,
                               const std::vector<double>& sigma_yy_old,
                               const std::vector<double>& sigma_xy_old,
                               idx_t num_nodes,
                               LoadDirection load_direction,
                               double& F_accumulated_x,
                               double& F_accumulated_y) {
    const auto& weak_bc_y_p  = ptcls.iprops.at("weak_bc_y");
    const auto& weak_bc_x_p  = ptcls.iprops.at("weak_bc_x");

    const auto& sigma_xx_new = ptcls.dprops.at("sigma_xx_p");
    const auto& sigma_yy_new = ptcls.dprops.at("sigma_yy_p");
    const auto& sigma_xy_new = ptcls.dprops.at("sigma_xy_p");

    const auto& V_p_arr      = ptcls.dprops.at("V_p");

    // Assemble the internal force at each node from total and incremental stress.
    auto& f_tot_y_g = grid_vars["f_tot_y_g"];
    auto& f_inc_y_g = grid_vars["f_inc_y_g"];
    f_tot_y_g.assign(num_nodes, 0.0);
    f_inc_y_g.assign(num_nodes, 0.0);

    auto& f_tot_x_g = grid_vars["f_tot_x_g"];
    auto& f_inc_x_g = grid_vars["f_inc_x_g"];
    f_tot_x_g.assign(num_nodes, 0.0);
    f_inc_x_g.assign(num_nodes, 0.0);

    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        const double sxx   = sigma_xx_new[ip];
        const double syy   = sigma_yy_new[ip];
        const double sxy   = sigma_xy_new[ip];

        const double d_sxx = sxx - sigma_xx_old[ip];
        const double d_syy = syy - sigma_yy_old[ip];
        const double d_sxy = sxy - sigma_xy_old[ip];

        for (int inode = 0; inode < 4; ++inode) {
            idx_t gnode = Bmatrices[ip][inode].node;
            const auto& B   = Bmatrices[ip][inode].matrix;
            const double b00 = B(0, 0), b20 = B(2, 0), b11 = B(1, 1), b21 = B(2, 1);
            f_tot_y_g[gnode] += (b11 * syy   + b21 * sxy)   * V_p_arr[ip];
            f_inc_y_g[gnode] += (b11 * d_syy + b21 * d_sxy) * V_p_arr[ip];

            f_tot_x_g[gnode] += (b00 * sxx   + b20 * sxy)   * V_p_arr[ip];
            f_inc_x_g[gnode] += (b00 * d_sxx + b20 * d_sxy) * V_p_arr[ip];
        }
    }

    // Nodes connected to top constrained particles.
    std::unordered_set<idx_t> top_nodes;
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        if (weak_bc_y_p[ip] != 1 && weak_bc_x_p[ip] != 1) continue;
        for (int inode = 0; inode < 4; ++inode)
            top_nodes.insert(Bmatrices[ip][inode].node);
    }

    // Incremental stress accumulated at top constrained nodes.
    double dF_top_x = 0.0;
    double dF_top_y = 0.0;
    for (idx_t gnode : top_nodes) {
        dF_top_y += f_inc_y_g[gnode];
        dF_top_x += f_inc_x_g[gnode];
    }
    F_accumulated_y += dF_top_y;
    F_accumulated_x += dF_top_x;

    return load_direction == LoadDirection::Y ? F_accumulated_y : F_accumulated_x;
}

void export_state(const particles_t& ptcls,
                  const std::map<std::string, std::vector<double>>& grid_vars,
                  const RunConfig& settings,
                  int step) {
    // Material constants do not change during a run: write them only in the initial frame
    static const std::set<std::string> constant_fields = {
        "Young_p", "Poisson_p", "rho_p", "Gc_p", "Gc_II_p", "ell0_p", "sigmac_p", "zeta_p"};
    std::vector<std::string> particle_fields = settings.particle_fields_to_export;
    if (step != settings.start_step) {
        particle_fields.erase(
            std::remove_if(particle_fields.begin(), particle_fields.end(),
                           [](const std::string& f) { return constant_fields.count(f) > 0; }),
            particle_fields.end());
    }

    // Without phase field c = 1 and H is not updated: its fields would show a crack (seeded in
    // H) that the solve ignores, so they are not written
    std::vector<std::string> grid_fields = settings.grid_fields_to_export;
    if (!settings.is_phase_field) {
        static const std::set<std::string> phase_field_fields = {
            "ph_field_p", "H_p", "H_I_p", "H_II_p", "Gc_p", "Gc_II_p", "ell0_p", "k_p",
            "ph_field_g", "f_ph_g"};
        const auto drop = [](std::vector<std::string>& fields) {
            fields.erase(std::remove_if(fields.begin(), fields.end(),
                                        [](const std::string& f) { return phase_field_fields.count(f) > 0; }),
                         fields.end());
        };
        drop(particle_fields);
        drop(grid_fields);
        // an empty particle list would mean "export everything" to export_data
        if (particle_fields.empty() && !settings.particle_fields_to_export.empty())
            particle_fields = {"x", "y"};
        if (step == settings.start_step)
            std::cout << "Phase field off: its fields (ph_field, H, Gc, ell0, k) are not exported\n";
    }

    export_data(ptcls, grid_vars, settings.output_dir, step, "time",
                particle_fields, settings.particle_export_format,
                grid_fields, true);
}

// ---------------------------------------------------------------------------
//  Water pressure in the crack
// ---------------------------------------------------------------------------

idx_t ensure_initial_crack_flag(particles_t& ptcls) {
    if (ptcls.iprops.find("crack0_p") == ptcls.iprops.end()) {
        const auto& H_p = ptcls.dprops.at("H_p");
        auto& flag = ptcls.iprops["crack0_p"];
        flag.assign(ptcls.num_particles, 0);
        for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
            if (H_p[ip] > 0.0) flag[ip] = 1;
        }
    }
    const auto& flag = ptcls.iprops.at("crack0_p");
    return static_cast<idx_t>(std::count(flag.begin(), flag.end(), 1));
}

WaterForceStats compute_water_force(particles_t& ptcls,
                                    std::map<std::string, std::vector<double>>& grid_vars,
                                    const particle_Bmatrices& Bmatrices,
                                    const RunConfig& settings,
                                    int current_step) {
    constexpr double gamma_w = 9.81;   // kN/m^3

    WaterForceStats stats;
    const idx_t num_nodes = ptcls.grid.num_global_nodes();
    const idx_t nodes_per_col = ptcls.grid.num_rows() + 1;   // node = row + col * nodes_per_col
    const idx_t num_node_cols = ptcls.grid.num_cols() + 1;
    const double hy = ptcls.grid.hy();

    // current water level
    const int n_ramp = settings.water_ramp_steps;
    const double lambda_w = (n_ramp > 0)
        ? std::min(1.0, static_cast<double>(current_step - settings.start_step) / n_ramp)
        : 1.0;
    const double y_w = settings.water_level_start
                     + lambda_w * (settings.water_level_end - settings.water_level_start);
    stats.water_level = y_w;

    const auto& c_g = grid_vars.at("ph_field_g");
    const auto& M_g = grid_vars.at("M_g");
    const auto& c_p = ptcls.dprops.at("ph_field_p");
    const auto& V_p = ptcls.dprops.at("V_p");
    const auto& l0_p = ptcls.dprops.at("ell0_p");
    const auto& crack0 = ptcls.iprops.at("crack0_p");

    auto node_y = [&](idx_t n) { return static_cast<double>(n % nodes_per_col) * hy; };
    // inactive nodes carry c = 0 in ph_field_g: only nodes with mass can hold water
    auto is_open = [&](idx_t n) {
        return M_g[n] > 0.0 && c_g[n] < settings.water_c_wet && node_y(n) < y_w;
    };
    auto for_each_neighbour = [&](idx_t n, auto&& f) {
        const idx_t r = n % nodes_per_col, col = n / nodes_per_col;
        if (r > 0)                    f(n - 1);
        if (r + 1 < nodes_per_col)    f(n + 1);
        if (col > 0)                  f(n - nodes_per_col);
        if (col + 1 < num_node_cols)  f(n + nodes_per_col);
    };

    // 1) wet nodes: open nodes connected to the nodes of the initial-crack particles
    std::vector<char> wet(num_nodes, 0);
    std::deque<idx_t> queue;
    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        if (crack0[ip] != 1) continue;
        for (int i = 0; i < 4; ++i) {
            const idx_t n = Bmatrices[ip][i].node;
            if (!wet[n] && is_open(n)) { wet[n] = 1; queue.push_back(n); }
        }
    }
    while (!queue.empty()) {
        const idx_t n = queue.front(); queue.pop_front();
        for_each_neighbour(n, [&](idx_t m) {
            if (!wet[m] && is_open(m)) { wet[m] = 1; queue.push_back(m); }
        });
    }
    stats.n_wet_nodes = static_cast<idx_t>(std::count(wet.begin(), wet.end(), 1));

    // 2) wet zone: wet nodes grown by k nodes over active nodes, to cover the band flanks
    const double l0 = *std::max_element(l0_p.begin(), l0_p.end());
    const int k = static_cast<int>(std::ceil(2.0 * l0 / hy));
    std::vector<int> dist(num_nodes, -1);
    for (idx_t n = 0; n < num_nodes; ++n) {
        if (wet[n]) { dist[n] = 0; queue.push_back(n); }
    }
    while (!queue.empty()) {
        const idx_t n = queue.front(); queue.pop_front();
        if (dist[n] >= k) continue;
        for_each_neighbour(n, [&](idx_t m) {
            if (dist[m] < 0 && M_g[m] > 0.0) { dist[m] = dist[n] + 1; queue.push_back(m); }
        });
    }

    // 3) force on the shell particles
    auto& f_w_x_p = ptcls.dprops["f_w_x_p"];
    auto& f_w_y_p = ptcls.dprops["f_w_y_p"];
    auto& p_w_p = ptcls.dprops["p_w_p"];   // water pressure on the loaded particles, 0 elsewhere
    f_w_x_p.assign(ptcls.num_particles, 0.0);
    f_w_y_p.assign(ptcls.num_particles, 0.0);
    p_w_p.assign(ptcls.num_particles, 0.0);
    const double dc = settings.water_c_shell_max - settings.water_c_shell_min;

    for (idx_t ip = 0; ip < ptcls.num_particles; ++ip) {
        const double y = ptcls.y[ip];
        if (y >= y_w) continue;
        if (c_p[ip] < settings.water_c_shell_min || c_p[ip] > settings.water_c_shell_max) continue;

        bool in_zone = false;
        double gx = 0.0, gy = 0.0;
        for (int i = 0; i < 4; ++i) {
            const idx_t n = Bmatrices[ip][i].node;
            if (dist[n] >= 0) in_zone = true;
            gx += Bmatrices[ip][i].matrix(0, 0) * c_g[n];   // dN/dx
            gy += Bmatrices[ip][i].matrix(1, 1) * c_g[n];   // dN/dy
        }
        if (!in_zone) continue;

        const double norm = std::hypot(gx, gy);
        if (norm < water_min_grad_c_l0 / l0_p[ip]) continue;  // direction undefined

        const double p = gamma_w * (y_w - y);
        // p * n * (|grad c| / dc) * V  =  p * grad c / dc * V
        const double scale = p / dc * V_p[ip];
        f_w_x_p[ip] = scale * gx;
        f_w_y_p[ip] = scale * gy;
        p_w_p[ip] = p;

        ++stats.n_loaded_particles;
        if (f_w_x_p[ip] >= 0.0) { stats.F_pos_x += f_w_x_p[ip]; stats.F_pos_y += f_w_y_p[ip]; }
        else                    { stats.F_neg_x += f_w_x_p[ip]; stats.F_neg_y += f_w_y_p[ip]; }
    }

    // 4) to the grid (p2g accumulates, so start from zero)
    grid_vars["f_w_x_g"].assign(num_nodes, 0.0);
    grid_vars["f_w_y_g"].assign(num_nodes, 0.0);
    ptcls.p2g(grid_vars, {"f_w_x_p", "f_w_y_p"}, {"f_w_x_g", "f_w_y_g"});

    return stats;
}
