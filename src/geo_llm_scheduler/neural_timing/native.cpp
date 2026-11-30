#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using Seconds = std::chrono::duration<double>;
using Clock = std::chrono::steady_clock;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Operation {
    double duration, compute, memory;
};

struct Machine {
    int region;
    double memory, idle, active;
};

struct Tariff {
    double start, end, price;
};

struct Interval {
    int operation;
    double start, end;
};

struct SegmentLoad {
    double compute = 0, memory = 0;
};

struct Sum {
    double high = 0, correction = 0;

    void add(double value) {
        // Match the CPython 3.12+ float sum used by the frozen engine.
        const double next = high + value;
        correction += std::abs(high) >= std::abs(value)
            ? (high - next) + value
            : (value - next) + high;
        high = next;
    }

    double value() const {
        return correction != 0 && std::isfinite(correction) ? high + correction : high;
    }
};

struct Calendar {
    std::vector<Interval> items;
    std::vector<double> bounds;
    std::vector<SegmentLoad> loads;
};

struct Bill {
    double flow = 0, tou = 0, horizon = 0, total = 0;
    std::vector<double> demands;
    std::vector<std::vector<double>> windows;
};

struct Row {
    std::vector<double> starts;
    std::vector<int> order;
    Bill bill;
    bool fallback = false;
    double decode_seconds = 0, bill_seconds = 0;
};

bool over(double value, double cap, double absolute, double relative) {
    return value > cap && value - cap > std::max(absolute, relative * value);
}

class Engine {
    std::vector<Operation> ops;
    std::vector<Machine> machines;
    std::vector<std::vector<Tariff>> tariffs;
    std::vector<std::vector<int>> regional_machines;
    std::vector<double> releases, kv, rates;
    double horizon = std::numeric_limits<double>::infinity();
    double relative, compute_tol, memory_tol;

    static std::size_t index(const Calendar& calendar, double time) {
        return std::lower_bound(calendar.bounds.begin(), calendar.bounds.end(), time)
               - calendar.bounds.begin();
    }

    void commit(Calendar& calendar, int op, double start) const {
        const double end = start + ops[op].duration;
        auto position = std::lower_bound(calendar.items.begin(), calendar.items.end(), op,
            [](const Interval& interval, int id) { return interval.operation < id; });
        calendar.items.insert(position, {op, start, end});
        for (double point : {start, end}) {
            const auto i = index(calendar, point);
            if (i == calendar.bounds.size() || calendar.bounds[i] != point) {
                const auto previous = i ? calendar.loads[i - 1] : SegmentLoad{};
                calendar.bounds.insert(calendar.bounds.begin() + i, point);
                calendar.loads.insert(calendar.loads.begin() + i, previous);
            }
        }
        for (auto i = index(calendar, start); i < index(calendar, end); ++i) {
            Sum compute, memory;
            for (const auto& interval : calendar.items) {
                const double time = calendar.bounds[i];
                if (interval.start <= time && time < interval.end) {
                    compute.add(ops[interval.operation].compute);
                    memory.add(ops[interval.operation].memory);
                }
            }
            calendar.loads[i] = {compute.value(), memory.value()};
        }
    }

    bool fits(const Calendar& calendar, int op, int machine, double start) const {
        const auto& profile = ops[op];
        const double end = start + profile.duration;
        auto i = std::upper_bound(calendar.bounds.begin(), calendar.bounds.end(), start)
                 - calendar.bounds.begin();
        for (auto j = i - 1; j < static_cast<std::ptrdiff_t>(calendar.bounds.size()); ++j) {
            if (j >= 0 && calendar.bounds[j] >= end) break;
            const auto load = j >= 0 ? calendar.loads[j] : SegmentLoad{};
            if (over(profile.compute + load.compute, 1.0, compute_tol, relative)
                || over(profile.memory + load.memory, machines[machine].memory, memory_tol, relative)) {
                return false;
            }
        }
        return true;
    }

    double earliest(const Calendar& calendar, int op, int machine, double target) const {
        if (fits(calendar, op, machine, target)) return target;
        // Candidate order need not be sorted if each event is tested below the current minimum.
        double first = std::numeric_limits<double>::infinity();
        for (const auto& interval : calendar.items) {
            const double t = interval.end;
            if (target < t && t < first && fits(calendar, op, machine, t)) first = t;
        }
        return first;
    }

    void decode(Row& row, const std::vector<int>& ms, const double* offsets,
                const std::vector<double>& fallback, const std::vector<int>& fallback_order) const {
        using Key = std::tuple<double, double, int>;  // operation index orders job then phase
        std::vector<Key> initial;
        initial.reserve(releases.size());
        for (std::size_t i = 0; i < releases.size(); ++i)
            initial.emplace_back(releases[i] + offsets[2*i], ops[2*i].duration, static_cast<int>(2*i));
        std::priority_queue<Key, std::vector<Key>, std::greater<Key>> queue(
            std::greater<Key>{}, std::move(initial));
        std::vector<Calendar> calendars(machines.size());
        row.starts.resize(ops.size());
        row.order.reserve(ops.size());
        while (!queue.empty()) {
            auto [target, duration, o] = queue.top();
            queue.pop();
            const int m = ms[o];
            const double start = std::isfinite(target) && target + duration <= horizon
                ? earliest(calendars[m], o, m, target)
                : std::numeric_limits<double>::infinity();
            const double end = start + duration;
            if (end > horizon) {
                row.starts = fallback;
                row.order = fallback_order;
                row.fallback = true;
                return;
            }
            commit(calendars[m], o, start);
            row.starts[o] = start;
            row.order.push_back(o);
            if (!(o % 2)) {
                const double ready = end + (m == ms[o + 1] ? 0.0 : kv[o/2]);
                queue.emplace(ready + offsets[o+1], ops[o+1].duration, o+1);
            }
        }
    }

    Bill charge(const std::vector<int>& ms, const std::vector<double>& starts,
                const std::vector<std::vector<int>>& regional_ops) const {
        Bill result;
        result.windows.resize(rates.size());
        result.demands.resize(rates.size());
        Sum flow;
        for (std::size_t i = 0; i < releases.size(); ++i) {
            const auto o = 2*i+1;
            const double end = starts[o] + ops[o].duration;
            result.horizon = std::max(result.horizon, end);
            flow.add(end - releases[i]);
        }
        result.flow = flow.value();
        const auto window_count = static_cast<std::size_t>(std::ceil(result.horizon / 900.0));
        std::vector<int> count(machines.size());
        for (std::size_t r = 0; r < rates.size(); ++r) {
            auto& windows = result.windows[r];
            windows.resize(window_count);
            using Event = std::pair<double, int>;
            std::vector<Event> events{{0,0},{result.horizon,0}};
            events.reserve(2*regional_ops[r].size()+2);
            for (int o : regional_ops[r]) {
                const double end = starts[o] + ops[o].duration;
                if (end <= starts[o]) continue;
                events.emplace_back(starts[o], ms[o]+1);
                events.emplace_back(end, -ms[o]-1);
            }
            std::sort(events.begin(), events.end());
            std::size_t tariff_index = 0;
            for (std::size_t i = 0; i < events.size();) {
                const double start = events[i].first;
                do {
                    const int code = events[i].second;
                    if (code != 0) count[std::abs(code)-1] += code > 0 ? 1 : -1;
                    ++i;
                } while (i < events.size() && events[i].first == start);
                if (i == events.size()) break;
                const double end = events[i].first;
                Sum power_sum;
                for (int m : regional_machines[r]) {
                    // The compiled engine accepts only v8. Load power belongs in a separate
                    // per-machine state using phase-weighted compute, not active count alone.
                    power_sum.add(count[m] ? machines[m].active : machines[m].idle);
                }
                const double power = power_sum.value();
                const auto& prices = tariffs[r];
                while (tariff_index < prices.size() && prices[tariff_index].end <= start)
                    ++tariff_index;
                for (auto j = tariff_index; j < prices.size() && prices[j].start < end; ++j) {
                    const auto& t = prices[j];
                    const double overlap = std::max(0.0, std::min(end,t.end)-std::max(start,t.start));
                    result.tou += power * overlap * t.price / 3600.0;
                }
                const auto first = static_cast<std::size_t>(std::floor(start / 900.0));
                const auto last = std::min(window_count, static_cast<std::size_t>(std::ceil(end / 900.0)));
                for (auto w = first; w < last; ++w) {
                    const double overlap = std::max(0.0,
                        std::min(end, 900.0*(w+1)) - std::max(start, 900.0*w));
                    windows[w] += power * overlap / 900.0;
                }
            }
            result.demands[r] = windows.empty() ? 0 : rates[r] * *std::max_element(windows.begin(), windows.end());
        }
        Sum demand;
        for (double item : result.demands) demand.add(item);
        result.total = result.tou + demand.value();
        return result;
    }

    std::vector<std::vector<int>> group(const std::vector<int>& ms) const {
        if (ms.size() != ops.size()) throw std::invalid_argument("MS dimension mismatch");
        std::vector<std::vector<int>> grouped(rates.size());
        for (std::size_t o = 0; o < ms.size(); ++o) {
            if (ms[o] < 0 || static_cast<std::size_t>(ms[o]) >= machines.size())
                throw std::invalid_argument("Invalid machine index");
            grouped[machines[ms[o]].region].push_back(static_cast<int>(o));
        }
        return grouped;
    }

public:
    Engine(const std::vector<std::tuple<double,double,double>>& profiles,
           const std::vector<std::tuple<int,double,double,double>>& servers,
           const std::vector<std::vector<std::tuple<double,double,double>>>& prices,
           std::vector<double> release, std::vector<double> delay, std::vector<double> demand,
           double relative_tol, double compute_tolerance, double memory_tolerance)
        : releases(std::move(release)), kv(std::move(delay)), rates(std::move(demand)),
          relative(relative_tol), compute_tol(compute_tolerance), memory_tol(memory_tolerance) {
        for (auto [duration, compute, memory] : profiles) ops.push_back({duration, compute, memory});
        regional_machines.resize(prices.size());
        for (auto [region, memory, idle, active] : servers) {
            regional_machines.at(region).push_back(static_cast<int>(machines.size()));
            machines.push_back({region, memory, idle, active});
        }
        for (const auto& region : prices) {
            auto& row = tariffs.emplace_back();
            for (auto [start,end,price] : region) row.push_back({start,end,price});
            horizon = std::min(horizon, row.back().end);
        }
    }

    py::dict run(const std::vector<int>& ms, const Array& actions,
                 const std::vector<double>& fallback, const std::vector<int>& fallback_order,
                 bool emit_windows, int workers, bool profiling) const {
        if (actions.ndim() != 2 || actions.shape(1) != static_cast<py::ssize_t>(ops.size()))
            throw std::invalid_argument("Expected [K, 2N] offsets");
        const auto k = actions.shape(0);
        if (workers < 1) throw std::invalid_argument("workers must be positive");
        if (fallback.size() != ops.size() || fallback_order.size() != ops.size())
            throw std::invalid_argument("A certified fallback is required");
        const auto* data = actions.data();
        for (py::ssize_t i = 0; i < actions.size(); ++i) {
            if (!std::isfinite(data[i]) || data[i] < 0)
                throw std::invalid_argument("Offsets must be finite and nonnegative");
        }
        auto region_ops = group(ms);
        std::vector<Row> output(k);
        const int count = static_cast<int>(std::min<py::ssize_t>(k, workers));
        std::vector<std::exception_ptr> errors(count);
        {
            py::gil_scoped_release release;
            auto run_rows = [&](int worker) {
                try {
                    for (py::ssize_t i = worker; i < k; i += count) {
                        auto& row = output[i];
                        const auto begin = profiling ? Clock::now() : Clock::time_point{};
                        decode(row, ms, data + i*ops.size(), fallback, fallback_order);
                        const auto decoded = profiling ? Clock::now() : Clock::time_point{};
                        row.bill = charge(ms, row.starts, region_ops);
                        if (profiling) {
                            row.decode_seconds = Seconds(decoded - begin).count();
                            row.bill_seconds = Seconds(Clock::now() - decoded).count();
                        }
                    }
                } catch (...) { errors[worker] = std::current_exception(); }
            };
            std::vector<std::jthread> threads;
            for (int i = 1; i < count; ++i) threads.emplace_back(run_rows, i);
            if (count) run_rows(0);
        }
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        const auto n = static_cast<py::ssize_t>(ops.size());
        const auto r = static_cast<py::ssize_t>(rates.size());
        py::array_t<double> starts({k,n}), demands({k,r});
        py::array_t<int> order({k,n});
        py::array_t<double> flows(k), tous(k), bills(k), horizons(k), decode_seconds(k), bill_seconds(k);
        py::array_t<bool> fell_back(k);
        py::list windows;
        for (py::ssize_t i = 0; i < k; ++i) {
            const auto& row = output[i];
            std::copy(row.starts.begin(), row.starts.end(), starts.mutable_data(i));
            std::copy(row.order.begin(), row.order.end(), order.mutable_data(i));
            std::copy(row.bill.demands.begin(), row.bill.demands.end(), demands.mutable_data(i));
            *flows.mutable_data(i) = row.bill.flow;
            *tous.mutable_data(i) = row.bill.tou;
            *bills.mutable_data(i) = row.bill.total;
            *horizons.mutable_data(i) = row.bill.horizon;
            *fell_back.mutable_data(i) = row.fallback;
            *decode_seconds.mutable_data(i) = row.decode_seconds;
            *bill_seconds.mutable_data(i) = row.bill_seconds;
            if (emit_windows) windows.append(py::cast(row.bill.windows));
        }
        py::dict result;
        result["starts"] = starts;
        result["commit_orders"] = order;
        result["flows"] = flows;
        result["tous"] = tous;
        result["demands"] = demands;
        result["bills"] = bills;
        result["horizons"] = horizons;
        result["fell_back"] = fell_back;
        result["windows"] = windows;
        result["decode_seconds"] = decode_seconds;
        result["bill_seconds"] = bill_seconds;
        return result;
    }
};

PYBIND11_MODULE(_neural_timing, module) {
    py::class_<Engine>(module, "Engine")
        .def(py::init<const std::vector<std::tuple<double,double,double>>&,
                      const std::vector<std::tuple<int,double,double,double>>&,
                      const std::vector<std::vector<std::tuple<double,double,double>>>&,
                      std::vector<double>, std::vector<double>, std::vector<double>,
                      double, double, double>())
        .def("run", &Engine::run);
}
