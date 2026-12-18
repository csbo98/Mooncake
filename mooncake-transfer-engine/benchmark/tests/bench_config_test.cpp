// Copyright 2026 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "common.h"
#include "bench_config.h"

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace mooncake::tent {
namespace {

constexpr uint64_t kBlock = 4096;

AddressLayout build(const std::string& spec, uint64_t batch = 64) {
    AddressLayout layout;
    std::string error;
    EXPECT_TRUE(buildAddressLayout(spec, kBlock, batch, &layout, &error))
        << spec << ": " << error;
    return layout;
}

TEST(BenchConfigTest, ContiguousDefaultAndSingleRun) {
    for (const char* spec : {"", "contiguous", "uniform:1", "random:1"}) {
        const auto layout = build(spec);
        EXPECT_FALSE(layout.isDiscrete()) << spec;
        EXPECT_EQ(layout.offsetData(), nullptr) << spec;
        EXPECT_EQ(layout.span_bytes, 64 * kBlock);
        EXPECT_EQ(layout.run_lengths, std::vector<uint64_t>{64});
    }
}

TEST(BenchConfigTest, UniformSkewedAndExplicitRuns) {
    const auto uniform = build("uniform:8");
    EXPECT_EQ(uniform.run_lengths, std::vector<uint64_t>(8, 8));
    EXPECT_EQ(uniform.offsets[7], 7 * kBlock);
    EXPECT_EQ(uniform.offsets[8], 9 * kBlock);
    EXPECT_EQ(uniform.offsets[63], 70 * kBlock);
    EXPECT_EQ(uniform.span_bytes, 71 * kBlock);

    EXPECT_EQ(build("uniform:3").run_lengths,
              (std::vector<uint64_t>{22, 21, 21}));
    EXPECT_EQ(build("skewed:8").run_lengths,
              (std::vector<uint64_t>{57, 1, 1, 1, 1, 1, 1, 1}));
    EXPECT_EQ(build("40, 12,4,2,2,2,1,1").run_lengths,
              (std::vector<uint64_t>{40, 12, 4, 2, 2, 2, 1, 1}));

    const auto discrete = build("uniform:64");
    EXPECT_EQ(discrete.span_bytes, 127 * kBlock);
    EXPECT_EQ(discrete.offsets[63], 126 * kBlock);
}

TEST(BenchConfigTest, RandomIsDeterministicPerSeed) {
    const auto first = build("random:8:42").run_lengths;
    EXPECT_EQ(first, build("random:8:42").run_lengths);
    ASSERT_EQ(first.size(), 8u);
    EXPECT_EQ(std::accumulate(first.begin(), first.end(), uint64_t{0}), 64u);
    for (uint64_t len : first) EXPECT_GE(len, 1u);
    EXPECT_NE(first, build("random:8:43").run_lengths);
    EXPECT_EQ(build("random:8").run_lengths, build("random:8:0").run_lengths);
}

TEST(BenchConfigTest, RejectsInvalidSpecs) {
    for (const char* bad :
         {"64", "uniform:0", "uniform:65", "uniform:8:1", "zigzag:8",
          "random:8:abc", "1,,2", "1,2,", ",64", "0,64", "32,31", "32,33"}) {
        AddressLayout layout;
        std::string error;
        EXPECT_FALSE(buildAddressLayout(bad, kBlock, 64, &layout, &error))
            << bad;
        EXPECT_FALSE(error.empty()) << bad;
    }
    AddressLayout layout;
    std::string error;
    EXPECT_FALSE(buildAddressLayout("uniform:8", uint64_t{1} << 60, 64, &layout,
                                    &error));
}

TEST(BenchConfigTest, HpTcpDiscreteGapConsistency) {
    const auto saved_transport = XferBenchConfig::xport_type;
    const bool saved_check = XferBenchConfig::check_consistency;
    XferBenchConfig::xport_type = "hp_tcp";
    XferBenchConfig::check_consistency = true;

    const auto layout = build("uniform:4", 16);
    std::vector<uint8_t> buf(layout.span_bytes, 0);
    const auto base = reinterpret_cast<uint64_t>(buf.data());
    constexpr uint8_t kPattern = 0x5A;
    constexpr uint8_t kGapSeed = static_cast<uint8_t>(kPattern ^ 0xFF);

    fillOrVerifyLayoutGaps(base, kBlock, layout, kGapSeed, false);
    fillOrVerifyLayoutRuns(base, kBlock, layout, kPattern, false);
    fillOrVerifyLayoutRuns(base, kBlock, layout, kPattern, true);
    fillOrVerifyLayoutGaps(base, kBlock, layout, kGapSeed, true);

    std::vector<uint8_t> whole_span(layout.span_bytes, 0);
    fillData(whole_span.data(), whole_span.size(), kGapSeed);
    const uint64_t first_gap = layout.offsets[3] + kBlock;
    EXPECT_NE(std::memcmp(buf.data() + first_gap, whole_span.data() + first_gap,
                          kBlock),
              0);

    XferBenchConfig::xport_type = saved_transport;
    XferBenchConfig::check_consistency = saved_check;
}

// Reloads XferBenchConfig from the flags when it goes out of scope.
struct ReloadConfigOnExit {
    ~ReloadConfigOnExit() { XferBenchConfig::loadFromFlags(); }
};

// Parses `args` the way tebench's main() does, then validates them. Afterwards
// the flags are restored and XferBenchConfig is reloaded from them, so parsed
// values do not leak into later tests.
bool validateArgs(std::vector<std::string> args, std::string* error) {
    // Declared before `saver` so it runs after the flags are restored.
    ReloadConfigOnExit reload;
    gflags::FlagSaver saver;
    std::string program = "tebench";
    std::vector<char*> argv{program.data()};
    for (auto& arg : args) argv.push_back(arg.data());
    int argc = static_cast<int>(argv.size());
    char** argv_ptr = argv.data();
    gflags::ParseCommandLineFlags(&argc, &argv_ptr, true);
    XferBenchConfig::loadFromFlags();
    BenchConfig config;
    return validateConfig(&config, error);
}

const std::vector<std::string> kClassicInitiator = {
    "--backend=classic", "--xport_type=tcp", "--target_seg_name=127.0.0.1:1"};

std::vector<std::string> with(std::vector<std::string> args,
                              const std::string& extra) {
    args.push_back(extra);
    return args;
}

TEST(BenchConfigTest, ClassicInitiatorRejectsNotifi) {
    for (const char* enable : {"--notifi", "--notifi=true", "--notifi=1"}) {
        std::string error;
        EXPECT_FALSE(validateArgs(with(kClassicInitiator, enable), &error))
            << enable;
        EXPECT_NE(error.find("--notifi"), std::string::npos)
            << enable << ": " << error;
    }
}

TEST(BenchConfigTest, ClassicAcceptsNotifiOff) {
    for (const char* disable : {"--notifi=false", "--nonotifi"}) {
        std::string error;
        EXPECT_TRUE(validateArgs(with(kClassicInitiator, disable), &error))
            << disable << ": " << error;
    }
    std::string error;
    EXPECT_TRUE(validateArgs(kClassicInitiator, &error)) << error;
}

TEST(BenchConfigTest, TentInitiatorAcceptsNotifi) {
    std::string error;
    EXPECT_TRUE(validateArgs({"--backend=tent", "--xport_type=tcp",
                              "--target_seg_name=127.0.0.1:1", "--notifi=true"},
                             &error))
        << error;
}

TEST(BenchConfigTest, ClassicTargetIgnoresNotifi) {
    std::string error;
    EXPECT_TRUE(validateArgs(
        {"--backend=classic", "--xport_type=tcp", "--notifi=true"}, &error))
        << error;
}

TEST(BenchConfigTest, ValidateArgsDoesNotLeakIntoConfig) {
    std::string error;
    validateArgs(with(kClassicInitiator, "--notifi=true"), &error);
    EXPECT_NE(XferBenchConfig::backend, "classic");
    EXPECT_NE(XferBenchConfig::xport_type, "tcp");
    EXPECT_TRUE(XferBenchConfig::target_seg_name.empty());
    EXPECT_FALSE(XferBenchConfig::notifi);
}

}  // namespace
}  // namespace mooncake::tent
