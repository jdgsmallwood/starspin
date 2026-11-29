#include "spatial/starspin_monitor.hpp"
#include <cstdlib>
#include <iostream>
#include <thread>

using namespace spatial_monitor;
using Clock = std::chrono::steady_clock;

namespace {
void check(bool condition, const char *expr, int line) {
  if (!condition) {
    std::cerr << "test_monitor check failed at line " << line << ": " << expr
              << '\n';
    std::abort();
  }
}
} // namespace

#define CHECK(expr) check((expr), #expr, __LINE__)
struct Block {
  float data[2][3][2][2][2]{};
  uint64_t start_seq_num = 100, end_seq_num = 164;
  int num_missing_packets = 0, num_total_packets = 4;
};

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "publish") {
    const int port = std::stoi(argv[2]);
    const double seconds = std::stod(argv[3]);
    const auto start = Clock::now();
    {
      StarspinMonitor monitor(
          "127.0.0.1", port, 1, {100e6, 101e6},
          {{0, 0, "rx0_p0", true, true}, {1, 0, "rx0_rx1_p0", true, false}},
          {{"waterfall_input", "rx0_p0"},
           {"observation", {{"boot_verification", "unverified"}}}});
      Block block;
      block.data[0][0][0][0][0] = 4;
      block.data[1][0][0][0][0] = 8;
      block.data[0][1][0][0][0] = 3;
      block.data[0][1][0][0][1] = 4;
      while (std::chrono::duration<double>(Clock::now() - start).count() <
             seconds) {
        block.data[0][0][0][0][0] = 4;
        monitor.observe(block);
        block.data[0][0][0][0][0] = 999; // worker must own its copy
        monitor.counters({{"packets_received", 100},
                          {"packets_processed", 100},
                          {"packets_missing", 0},
                          {"packets_discarded", 0},
                          {"nic_drops", 0},
                          {"pipeline_backlog", 0}});
        monitor.written(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    CHECK(std::chrono::duration<double>(Clock::now() - start).count() <
          seconds + 2);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "publisher") {
    const auto start = Clock::now();
    {
      RedisPublisher publisher("127.0.0.1", std::stoi(argv[2]));
      publisher.setup([](const auto &create) {
        create({"SET", "monitor-test:setup", "1"});
      });
      publisher.start();
      for (int i = 0; i < 300; ++i) {
        const auto before = Clock::now();
        publisher.submit(
            {{"SET", "monitor-test:latest", std::to_string(i)},
             {"SET", "monitor-test:heartbeat", std::to_string(i)}});
        CHECK(Clock::now() - before < std::chrono::milliseconds(100));
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      std::cout << "published=" << publisher.published
                << " failures=" << publisher.failures
                << " dropped=" << publisher.dropped << '\n';
    }
    CHECK(Clock::now() - start < std::chrono::seconds(5));
    return 0;
  }
  CHECK(sampled_monitor_baselines({}).empty());
  CHECK(sampled_monitor_baselines({3}).empty());
  for (size_t receivers :
       {size_t(2), size_t(4), size_t(10), size_t(40), size_t(64)}) {
    std::vector<size_t> connected;
    for (size_t i = 0; i < receivers; ++i)
      connected.push_back(2 * i + 1);
    const auto pairs = sampled_monitor_baselines(connected);
    CHECK(pairs.size() == std::min(size_t(8), receivers * (receivers - 1) / 2));
    CHECK(pairs == sampled_monitor_baselines(connected));
    CHECK(pairs.front() == std::make_pair(connected[0], connected[1]));
    CHECK(pairs.back() ==
          std::make_pair(connected[receivers - 2], connected.back()));
    for (size_t i = 0; i < pairs.size(); ++i) {
      const auto [first, second] = pairs[i];
      CHECK(first < second);
      CHECK(std::find(connected.begin(), connected.end(), first) !=
            connected.end());
      CHECK(std::find(connected.begin(), connected.end(), second) !=
            connected.end());
      CHECK(std::find(pairs.begin(), pairs.begin() + i, pairs[i]) ==
            pairs.begin() + i);
    }
  }
  const auto selected = monitor_baseline_pairs(4, "0:1,2:3");
  CHECK(selected.size() == 2 && selected[1].first == 2 &&
        selected[1].second == 3);
  for (const auto &bad :
       {"", "0:1,", "0:1,,1:2", "-1:0", "1:0", "0:4", "0:1x", "oops"}) {
    bool rejected = false;
    try {
      monitor_baseline_pairs(4, bad);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }
  const auto cpus = parse_cpu(
      "cpu 10 2 3 80 5 0 0 0 999 999\ncpu0 1 0 2 7 0 0 0 0\nctxt 123\n");
  CHECK(cpus.size() == 2);
  const auto delta = cpu_delta({}, cpus.at("cpu"));
  CHECK(delta.at("user") == 12);
  CHECK(delta.at("system") == 3);
  CHECK(delta.at("busy") == 15);
  CHECK(cpu_delta(cpus.at("cpu"), {}).empty());
  CHECK(cpu_delta({}, {}).empty());
  CHECK(parse_kib("MemAvailable: 123 kB\nNoUnits: 10\n").at("MemAvailable") ==
        123 * 1024);
  bool bad_host = false;
  try {
    RedisPublisher bad("hostname.invalid");
  } catch (const std::invalid_argument &) {
    bad_host = true;
  }
  CHECK(bad_host);
  bool empty_freq_msg_ok = false;
  try {
    StarspinMonitor bad_freq("127.0.0.1", 6379, 5.0, {}, {}, {});
  } catch (const std::invalid_argument &e) {
    empty_freq_msg_ok =
        std::string(e.what()).find("frequenc") != std::string::npos;
  }
  CHECK(empty_freq_msg_ok);
  Snapshot snapshot;
  snapshot.total = 10;
  snapshot.values = {{3, 4}, {0, 0}};
  const Spectrum cross{1, 0, "cross", true, false};
  auto result = StarspinMonitor::summarize(snapshot, 0, {100e6, 101e6}, cross);
  CHECK(result[0]["frequency_mhz"] == 100);
  CHECK(std::stod(result[0]["amplitude"].get<std::string>()) == 5);
  CHECK(std::abs(std::stod(result[0]["phase_deg"].get<std::string>()) -
                 53.130102) < 1e-5);
  CHECK(result[1]["phase_deg"] == "NaN");
  CHECK(result[0]["power"] == "NaN");
  snapshot.missing = snapshot.total;
  result = StarspinMonitor::summarize(snapshot, 0, {100e6, 101e6}, cross);
  CHECK(!result[0]["valid"].get<bool>());
  CHECK(result[0]["amplitude"] == "NaN");
  snapshot.missing = 0;
  snapshot.values.assign(513, {4, 0});
  result = StarspinMonitor::summarize(
      snapshot, 0, std::vector<double>(513, 100e6), {0, 0, "auto", true, true});
  CHECK(result.size() <= 256);
  CHECK(std::stod(result.back()["power"].get<std::string>()) == 4);
  {
    RedisPublisher publisher;
    publisher.submit({{"SET", "large", std::string(16 * 1024 * 1024, 'x')}});
    CHECK(publisher.dropped == 1);
    publisher.submit({{"SET", "key", "old"}});
    publisher.submit({{"SET", "key", "new"}});
    CHECK(publisher.dropped ==
          2); // at most one pending update, even before start
  }
  HostSampler sampler;
  auto first = sampler.sample();
  CHECK(!first.contains("cpu_busy_percent"));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto second = sampler.sample();
  CHECK(second.contains("cpu_busy_percent"));
  CHECK(second.contains("process_rss_bytes"));
  CHECK(second.at("process_rss_bytes").get<uint64_t>() > 0);
  CHECK(second.contains("process_cpu_percent"));
  std::cout << "monitor unit checks passed\n";
}
