// Helpers of utils.cpp that decide what a run writes and reads: output cadence, gravity ramp,
// CSV logs, input files (plain or gzip) and restart checkpoints.

#include <zlib.h>
#include <filesystem>
#include <fstream>
#include "utils.h"
#include "fixtures.h"

namespace fs = std::filesystem;

namespace {

// Tests that write files get an empty folder of their own, removed at the end, so that they
// never see each other's files
class TempDir : public testing::Test {
protected:
    // Create the folder <system temp>/twinfall_<suite>_<test>, emptied if it exists.
    void SetUp() override {
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir = fs::path(testing::TempDir()) /
              (std::string("twinfall_") + info->test_suite_name() + "_" + info->name());
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    // Remove the folder and everything the test wrote in it.
    void TearDown() override { fs::remove_all(dir); }

    // Whole content of a text file.
    std::string slurp(const fs::path& p) {
        std::ifstream in(p);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    fs::path dir;
};

}  // namespace

// Outside the dense window, output every `every` steps counted from start_step.
TEST(OutputIsDue, EveryNStepsFromStart) {
    // every 3 steps from start_step 10: 13, 16, ...
    EXPECT_FALSE(output_is_due(11, 10, 3, -1, -1, 1));
    EXPECT_TRUE(output_is_due(13, 10, 3, -1, -1, 1));
    EXPECT_TRUE(output_is_due(16, 10, 3, -1, -1, 1));
}

// Inside the window [tstart, tstop] the cadence is window_every, counted from tstart.
TEST(OutputIsDue, WindowUsesItsOwnCadence) {
    // window [20, 30] every 2 steps; every 100 steps outside
    EXPECT_TRUE(output_is_due(20, 0, 100, 20, 30, 2));
    EXPECT_FALSE(output_is_due(21, 0, 100, 20, 30, 2));
    EXPECT_TRUE(output_is_due(30, 0, 100, 20, 30, 2));
    EXPECT_FALSE(output_is_due(32, 0, 100, 20, 30, 2));
    EXPECT_TRUE(output_is_due(100, 0, 100, 20, 30, 2));
}

// tstart = -1 is how the configs switch the window off.
TEST(OutputIsDue, NegativeStartDisablesWindow) {
    EXPECT_FALSE(output_is_due(21, 0, 100, -1, 30, 1));
}

// lambda = min(1, step / ramp_steps), keyed on the global step so that a restart mid-ramp
// resumes at the right load.
TEST(GravityLoadFactor, RampsLinearlyThenStays) {
    EXPECT_DOUBLE_EQ(gravity_load_factor(1, 10), 0.1);
    EXPECT_DOUBLE_EQ(gravity_load_factor(5, 10), 0.5);
    EXPECT_DOUBLE_EQ(gravity_load_factor(10, 10), 1.0);
    EXPECT_DOUBLE_EQ(gravity_load_factor(25, 10), 1.0);
}

// ramp_steps <= 0: full body force from the first step.
TEST(GravityLoadFactor, NoRampIsFullLoad) {
    EXPECT_DOUBLE_EQ(gravity_load_factor(1, 0), 1.0);
    EXPECT_DOUBLE_EQ(gravity_load_factor(1, -3), 1.0);
}

// Piecewise-constant multiplier: 1 before the first entry, then the last entry reached.
TEST(BcIncrementFactor, PiecewiseConstant) {
    const std::vector<std::pair<int, double>> sched{{3, 10.0}, {6, 1.0}};
    EXPECT_DOUBLE_EQ(bc_increment_factor(1, sched), 1.0);
    EXPECT_DOUBLE_EQ(bc_increment_factor(3, sched), 10.0);
    EXPECT_DOUBLE_EQ(bc_increment_factor(5, sched), 10.0);
    EXPECT_DOUBLE_EQ(bc_increment_factor(6, sched), 1.0);
    EXPECT_DOUBLE_EQ(bc_increment_factor(100, sched), 1.0);
}

// Accumulated displacement: 1 + 1 + 10 + 10 + 10 + 1 + 1 after step 7; empty schedule gives step.
TEST(BcIncrementFactor, Accumulated) {
    const std::vector<std::pair<int, double>> sched{{3, 10.0}, {6, 1.0}};
    EXPECT_DOUBLE_EQ(bc_increment_accumulated(0, sched), 0.0);
    EXPECT_DOUBLE_EQ(bc_increment_accumulated(7, sched), 34.0);
    EXPECT_DOUBLE_EQ(bc_increment_accumulated(7, {}), 7.0);
}

// CSV logs, in a folder of their own.
class CsvLog : public TempDir {};

// The logs are opened in append mode at every step (and again after a restart): the header
// must be written only when the file is created.
TEST_F(CsvLog, HeaderOnlyOnce) {
    const auto file = (dir / "log.csv").string();
    // two openings, as at two consecutive steps
    open_csv_log(file, "a,b") << "1,2\n";
    open_csv_log(file, "a,b") << "3,4\n";
    EXPECT_EQ(slurp(file), "a,b\n1,2\n3,4\n");
}

// Input files, in a folder of their own.
class InputFile : public TempDir {};

// DATA.json and DATA.json.gz are read by the same function (zlib reads plain files as they are).
TEST_F(InputFile, PlainAndGzipGiveSameText) {
    const std::string text = R"({"num_particles": 2, "x": [0.5, 1.5]})";
    const auto plain = dir / "DATA.json";
    const auto gz = dir / "DATA.json.gz";
    std::ofstream(plain) << text;
    // the same text, compressed with zlib as gzip does
    gzFile out = gzopen(gz.c_str(), "wb");
    ASSERT_NE(out, nullptr);
    gzwrite(out, text.data(), static_cast<unsigned>(text.size()));
    gzclose(out);

    EXPECT_EQ(read_input_file(plain.string()), text);
    EXPECT_EQ(read_input_file(gz.string()), text);
}

// A missing input must stop the run with an error, not give an empty text.
TEST_F(InputFile, MissingFileThrows) {
    EXPECT_THROW(read_input_file((dir / "missing.json").string()), std::runtime_error);
}

// Restart checkpoints, in a folder of their own.
class Checkpoint : public TempDir {};

// A checkpoint written at some step and read back the way main() reads its input gives the same
// particles, properties and grid fields, bit for bit (JSON keeps the doubles exactly).
TEST_F(Checkpoint, RoundTripKeepsState) {
    auto s = make_setup({2, 2, 0.5, 0.5, Layout::uniform, 2, "two_by_two"});
    // a few non-default values, so that a field silently dropped would show up
    s.ptcls->dprops.at("H_p")[3] = 0.125;
    s.ptcls->dprops.at("ux_p")[1] = -1e-3;
    s.ptcls->iprops.at("weak_bc_y")[2] = 1;
    s.grid_vars.at("f_ext_y_g")[4] = 7.5;
    const auto file = (dir / "DATA_restart_step_12.json").string();
    write_restart_checkpoint(file, *s.ptcls, s.grid_vars, s.bc_info, {}, s.grid_properties, 12,
                             0.5, -2.0, 3.25);

    // the bookkeeping values stored next to the state
    const auto j = nlohmann::json::parse(read_input_file(file));
    EXPECT_EQ(j.at("saved_step").get<int>(), 12);
    EXPECT_DOUBLE_EQ(j.at("F_load_top_accumulated_x").get<double>(), 0.5);
    EXPECT_DOUBLE_EQ(j.at("F_load_top_accumulated_y").get<double>(), -2.0);
    EXPECT_DOUBLE_EQ(j.at("W_ext").get<double>(), 3.25);
    EXPECT_FALSE(j.contains("node_info_val"));

    // read back exactly as main() does
    grid_t grid(j.at("grid_properties"));
    particles_t p(j, grid);
    EXPECT_EQ(p.num_particles, s.ptcls->num_particles);
    EXPECT_EQ(p.x, s.ptcls->x);
    EXPECT_EQ(p.y, s.ptcls->y);
    EXPECT_EQ(p.dprops, s.ptcls->dprops);
    EXPECT_EQ(p.iprops, s.ptcls->iprops);
    EXPECT_EQ((j.at("grid_vars").get<std::map<std::string, std::vector<double>>>()), s.grid_vars);
}
