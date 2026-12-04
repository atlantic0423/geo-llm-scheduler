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
using namespace pybind11::literals;
using Seconds = std::chrono::duration<double>;
using Clock = std::chrono::steady_clock;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Operation {
    double duration, compute, memory;
};

struct Machine {
    int region;
    double memory, idle, active;
    int roles;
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
    bool compensated = PY_VERSION_HEX >= 0x030C0000;

    void add(double value) {
        // Match the CPython 3.12+ float sum used by the frozen engine.
        const double next = high + value;
        if (compensated)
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
                const std::vector<double>& fallback, const std::vector<int>& fallback_order,
                const double* anchors = nullptr) const {
        using Key = std::tuple<double, double, int>;  // operation index orders job then phase
        std::vector<Key> initial;
        initial.reserve(releases.size());
        auto target_time = [&](int o, double ready) {
            const double wait = anchors ? std::max(0.0, anchors[o] - ready) + offsets[o] : offsets[o];
            return ready + wait;
        };
        for (std::size_t i = 0; i < releases.size(); ++i)
            initial.emplace_back(target_time(static_cast<int>(2*i), releases[i]),
                                 ops[2*i].duration, static_cast<int>(2*i));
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
                queue.emplace(target_time(o+1, ready), ops[o+1].duration, o+1);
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
            const auto& m = machines[ms[o]];
            if (!(m.roles & (1 << (o%2))) || ops[o].compute > 1 || ops[o].memory > m.memory)
                throw std::invalid_argument("Ineligible assignment");
            if (o%2 && machines[ms[o-1]].region != m.region)
                throw std::invalid_argument("P/D must share region");
            grouped[m.region].push_back(static_cast<int>(o));
        }
        return grouped;
    }

    double ready(const std::vector<int>& ms, const std::vector<double>& starts, int o) const {
        if (!(o%2)) return releases[o/2];
        return (starts[o-1]+ops[o-1].duration) + (ms[o] != ms[o-1] ? kv[o/2] : 0.0);
    }

    double tariff_integral(int r,double a,double b) const {
        Sum sum;
        sum.compensated = true;  // Follows the reference math.fsum, including Python 3.10.
        for (const auto& t:tariffs[r]) {
            if (t.start>=b) break;
            if (t.end>a)
                sum.add(std::max(0.0,std::min(t.end,b)-std::max(t.start,a))*t.price);
        }
        return sum.value();
    }

    Row ordered(const std::vector<int>& ms, bool serial) const {
        using Key = std::pair<double,int>;
        std::priority_queue<Key,std::vector<Key>,std::greater<Key>> queue;
        for (int o = 0; o < static_cast<int>(ops.size()); o+=2) {
            double priority = serial ? releases[o/2] :
                (ops[o].duration+ops[o+1].duration)+(ms[o]!=ms[o+1] ? kv[o/2] : 0.0);
            queue.emplace(priority,o);
        }
        Row row;
        row.starts.resize(ops.size());
        std::vector<Calendar> calendars(machines.size());
        double previous_end = 0;
        while (!queue.empty()) {
            const auto [priority,o] = queue.top();
            queue.pop();
            const int m = ms[o];
            const double release = ready(ms,row.starts,o);
            const double start = serial ? std::max(release, previous_end) :
                earliest(calendars[m],o,m,release);
            previous_end = start + ops[o].duration;
            if (previous_end > horizon) {
                row.fallback = true;
                return row;
            }
            if (!serial) commit(calendars[m],o,start);
            row.starts[o] = start;
            row.order.push_back(o);
            if (!(o%2)) queue.emplace(serial ? priority : ops[o+1].duration,o+1);
        }
        return row;
    }

    Row serial_priority(const std::vector<int>& ms, const std::vector<int>& order) const {
        Row row;
        row.starts.resize(ops.size());
        std::vector<Calendar> calendars(machines.size());
        for (int o : order) {
            const int m = ms[o];
            const double start = earliest(calendars[m], o, m, ready(ms, row.starts, o));
            if (start + ops[o].duration > horizon) {
                row.fallback = true;
                return row;
            }
            commit(calendars[m], o, start);
            row.starts[o] = start;
        }
        row.order = order;
        return row;
    }

    // Frozen-profile diagnostics remove only the queried operation. Recompute
    // its active segments in operation order and reuse all unmodified sums.
    std::pair<std::vector<double>,std::vector<double>> waits(
        const std::vector<int>& ms,const std::vector<double>& starts) const {
        std::vector<Calendar> calendars(machines.size());
        for (int o = 0; o < static_cast<int>(ops.size()); ++o) {
            const auto m=ms[o];
            commit(calendars[m],o,starts[o]);
        }
        std::vector<double> ready_times(ops.size()), resource(ops.size());
        for (int o = 0; o < static_cast<int>(ops.size()); ++o) {
            const int m = ms[o];
            auto& c = calendars[m];
            const auto first = index(c,starts[o]);
            const auto end = index(c,starts[o]+ops[o].duration);
            std::vector<SegmentLoad> restore;
            for (auto k=first; k<end; ++k) {
                restore.push_back(c.loads[k]);
                Sum compute, memory;
                for (const auto& item:c.items)
                    if (item.operation!=o && item.start<=c.bounds[k] && c.bounds[k]<item.end) {
                        compute.add(ops[item.operation].compute);
                        memory.add(ops[item.operation].memory);
                    }
                c.loads[k] = {compute.value(),memory.value()};
            }
            ready_times[o] = ready(ms,starts,o);
            double start = ready_times[o];
            const auto& profile = ops[o];
            auto j = std::upper_bound(c.bounds.begin(), c.bounds.end(), start) - c.bounds.begin() - 1;
            for (; j+1 < static_cast<std::ptrdiff_t>(c.bounds.size()); ++j) {
                if (j < 0) continue;
                if (c.bounds[j] >= start + profile.duration) break;
                const auto& load = c.loads[j];
                if (over(profile.compute+load.compute,1.0,compute_tol,relative) ||
                    over(profile.memory+load.memory,machines[m].memory,memory_tol,relative))
                    start=c.bounds[j+1];
            }
            resource[o] = std::max(0.0,start-ready_times[o]);
            std::copy(restore.begin(),restore.end(),c.loads.begin()+first);
        }
        return {std::move(ready_times),std::move(resource)};
    }

public:
    Engine(const std::vector<std::tuple<double,double,double>>& profiles,
           const std::vector<std::tuple<int,double,double,double,int>>& servers,
           const std::vector<std::vector<std::tuple<double,double,double>>>& prices,
           std::vector<double> release, std::vector<double> delay, std::vector<double> demand,
           double relative_tol, double compute_tolerance, double memory_tolerance)
        : releases(std::move(release)), kv(std::move(delay)), rates(std::move(demand)),
          relative(relative_tol), compute_tol(compute_tolerance), memory_tol(memory_tolerance) {
        for (auto [duration, compute, memory] : profiles) ops.push_back({duration, compute, memory});
        regional_machines.resize(prices.size());
        for (auto [region, memory, idle, active, roles] : servers) {
            regional_machines.at(region).push_back(static_cast<int>(machines.size()));
            machines.push_back({region, memory, idle, active, roles});
        }
        for (const auto& region : prices) {
            auto& row = tariffs.emplace_back();
            for (auto [start,end,price] : region) row.push_back({start,end,price});
            horizon = std::min(horizon, row.back().end);
        }
    }

    py::dict prepare(const std::vector<int>& ms, bool features, bool extra_os,
                     bool paired_os, bool single_os, bool work_metrics) const {
        if (single_os && (extra_os || paired_os)) {
            throw std::invalid_argument("Single OS is an independent witness mode");
        }
        const auto regional = group(ms);
        std::vector<std::pair<std::string,Row>> rows, os_rows;
        std::vector<std::vector<double>> loads;
        std::vector<double> gaps, release, resource;
        int decoded = 0, charged = 0;
        {
            py::gil_scoped_release unlocked;
            Row zero;
            const std::vector<double> offsets(ops.size(),0);
            decode(zero,ms,offsets.data(),{},{});
            decoded += 2;
            auto shorter=ordered(ms,false);
            if (!zero.fallback) rows.emplace_back("zero_target",std::move(zero));
            if (!shorter.fallback && (rows.empty() || shorter.starts!=rows[0].second.starts))
                rows.emplace_back("short_remaining",std::move(shorter));
            if (rows.empty()) {
                auto serial=ordered(ms,true);
                ++decoded;
                if (!serial.fallback) rows.emplace_back("serial",std::move(serial));
            }
            for (auto& entry:rows) entry.second.bill=charge(ms,entry.second.starts,regional);
            charged += static_cast<int>(rows.size());
            std::stable_sort(rows.begin(),rows.end(),[](const auto& a,const auto& b) {
                return std::tie(a.second.bill.flow,a.second.bill.total) <
                       std::tie(b.second.bill.flow,b.second.bill.total);
            });
            if (extra_os || paired_os || single_os) {
                std::vector<int> order;
                order.reserve(ops.size());
                // Phase-first SSGS with stable job index ties. Every D follows its P.
                for (int phase : {0, 1}) {
                    for (int o = phase; o < static_cast<int>(ops.size()); o += 2) order.push_back(o);
                }
                auto add_order = [&](const std::string& name) {
                    auto row = serial_priority(ms, order);
                    ++decoded;
                    if (row.fallback || (!rows.empty() && row.starts == rows.front().second.starts)) {
                        return;
                    }
                    for (const auto& entry : os_rows) if (row.starts == entry.second.starts) return;
                    row.bill = charge(ms, row.starts, regional);
                    ++charged;
                    os_rows.emplace_back(name, std::move(row));
                };
                add_order("all_prefill_then_decode");
                if (paired_os) {
                    order.resize(releases.size());
                    for (std::size_t j = 0; j < releases.size(); ++j)
                        order[j] = static_cast<int>(2 * j);
                    auto work = [&](int p) {
                        return ops[p].duration + ops[p+1].duration
                            + (ms[p] == ms[p+1] ? 0.0 : kv[p/2]);
                    };
                    std::stable_sort(order.begin(), order.end(),
                        [&](int a, int b) { return work(a) > work(b); });
                    order.resize(ops.size());
                    for (std::size_t j = releases.size(); j-- > 0;) {
                        const int p = order[j];
                        order[2*j] = p;
                        order[2*j+1] = p+1;
                    }
                    add_order("paired_job_lpt");
                } else if (!single_os) {
                    const auto split = order.begin() + static_cast<std::ptrdiff_t>(releases.size());
                    auto longer = [&](int a, int b) { return ops[a].duration > ops[b].duration; };
                    std::stable_sort(order.begin(), split, longer);
                    std::stable_sort(split, order.end(), longer);
                    add_order("phase_lpt");
                }
            }
            if (features && !rows.empty()) {
                const auto& best=rows[0].second;
                std::tie(release,resource)=waits(ms,best.starts);
                loads.resize(machines.size(),std::vector<double>(3,0));
                std::vector<std::vector<std::pair<double,double>>> intervals(machines.size());
                for (std::size_t o=0;o<ops.size();++o) {
                    const auto& op=ops[o];
                    loads[ms[o]][0]+=op.duration*op.compute;
                    loads[ms[o]][1]+=op.duration*op.memory;
                    intervals[ms[o]].emplace_back(best.starts[o],best.starts[o]+op.duration);
                }
                for (std::size_t m=0;m<machines.size();++m) {
                    std::sort(intervals[m].begin(),intervals[m].end());
                    double last=0;
                    for (auto [a,b]:intervals[m]) {
                        loads[m][2]+=std::max(0.0,b-std::max(last,a));
                        last=std::max(last,b);
                    }
                }
                for (auto w:best.bill.windows) {
                    std::sort(w.begin(),w.end(),std::greater<double>());
                    gaps.push_back(w.empty() ? 0 : w[0]-(w.size()>1 ? w[1] : 0));
                }
            }
        }
        auto export_row = [](const std::string& origin, const Row& row) {
            return py::dict("origin"_a=origin,"starts"_a=row.starts,"order"_a=row.order,
                "flow"_a=row.bill.flow,"bill"_a=row.bill.total,"tou"_a=row.bill.tou,
                "demand"_a=row.bill.demands,"windows"_a=row.bill.windows,"horizon"_a=row.bill.horizon);
        };
        py::list frontier;
        double best_bill=std::numeric_limits<double>::infinity();
        for (const auto& [origin,row]:rows) {
            if (row.bill.total>=best_bill) continue;
            best_bill=row.bill.total;
            frontier.append(export_row(origin, row));
        }
        auto out = py::dict("frontier"_a=frontier,"ready"_a=release,"resource_wait"_a=resource,
                            "machine_load"_a=loads,"peak_gap"_a=gaps);
        if (work_metrics) {
            out["decoded_rows"] = decoded;
            out["charged_rows"] = charged;
        }
        if (extra_os || paired_os || single_os) {
            py::list additional;
            for (const auto& [origin, row] : os_rows) additional.append(export_row(origin, row));
            out["os_ssgs"] = additional;
        }
        return out;
    }

    // BILL4 prefix path scoring. The caller supplies Python's actual
    // randrange stream so arbitrary candidate-list sizes retain its RNG law.
    py::dict bill_guide(const std::vector<int>& jobs,double weight,const py::object& pick) const {
        using Pair=std::pair<double,double>;
        using Union=std::vector<Pair>;
        using WindowRows=std::vector<std::vector<double>>;
        struct Trial {
            int p,d;
            double ps,ds,flow,h,delta_tou,cost;
            std::vector<std::pair<int,Union>> unions;
            WindowRows delta;
        };
        std::vector<Calendar> calendars(machines.size());
        std::vector<Union> busy(machines.size());
        std::vector<double> idle(rates.size());
        for (std::size_t r=0;r<rates.size();++r) {
            Sum sum;
            for (int m:regional_machines[r]) sum.add(machines[m].idle);
            idle[r]=sum.value();
        }
        WindowRows energy(rates.size());
        std::vector<int> ms(ops.size());
        std::vector<double> starts(ops.size());
        double prefix_h=0,active_tou=0;
        auto eligible=[&](int o,int m) {
            return (machines[m].roles&(1<<(o%2))) && ops[o].memory<=machines[m].memory;
        };
        auto combine=[](Union current,const std::vector<Pair>& extra) {
            current.insert(current.end(),extra.begin(),extra.end());
            std::sort(current.begin(),current.end());
            Union merged;
            for (auto [a,b]:current)
                if (!merged.empty() && a<=merged.back().second)
                    merged.back().second=std::max(merged.back().second,b);
                else merged.emplace_back(a,b);
            return merged;
        };
        for (int j:jobs) {
            const int p=2*j,d=p+1;
            std::vector<Trial> trials;
            for (int m=0;m<static_cast<int>(machines.size());++m) {
                if (!eligible(p,m)) continue;
                const double ps=earliest(calendars[m],p,m,releases[j]);
                const double pe=ps+ops[p].duration;
                for (int n=0;n<static_cast<int>(machines.size());++n) {
                    if (!eligible(d,n) || machines[m].region!=machines[n].region) continue;
                    const double ds=earliest(calendars[n],d,n,pe+(m==n?0:kv[j]));
                    const double de=ds+ops[d].duration;
                    Trial t{m,n,ps,ds,de-releases[j],std::max(prefix_h,de),0,0,{},
                            WindowRows(rates.size())};
                    if (t.h>horizon) throw std::invalid_argument("BILL4 prefix exceeds tariff horizon");
                    const auto count=static_cast<std::size_t>(std::ceil(t.h/900));
                    for (auto& row:t.delta) row.resize(count);
                    if (m==n) t.unions.emplace_back(m,combine(busy[m],{{ps,pe},{ds,de}}));
                    else {
                        t.unions.emplace_back(m,combine(busy[m],{{ps,pe}}));
                        t.unions.emplace_back(n,combine(busy[n],{{ds,de}}));
                    }
                    for (const auto& [machine,updated]:t.unions) {
                        const int r=machines[machine].region;
                        const double kw=machines[machine].active-machines[machine].idle;
                        for (int sign:{-1,1}) {
                            const auto& intervals=sign<0?busy[machine]:updated;
                            const double power=sign*kw;
                            for (auto [a,b]:intervals) {
                                for (auto w=static_cast<std::size_t>(std::floor(a/900));
                                     w<static_cast<std::size_t>(std::ceil(b/900));++w) {
                                    const double overlap=std::max(0.0,
                                        std::min(b,(w+1)*900.0)-std::max(a,w*900.0));
                                    t.delta[r][w]+=power*overlap;
                                }
                                t.delta_tou+=power*tariff_integral(r,a,b)/3600;
                            }
                        }
                    }
                    Sum idle_tou, demand;
                    idle_tou.compensated = demand.compensated = true;
                    for (std::size_t r=0;r<rates.size();++r) {
                        idle_tou.add(idle[r]*tariff_integral(static_cast<int>(r),0,t.h)/3600);
                        double peak=0;
                        for (std::size_t w=0;w<count;++w) {
                            const double e=w<energy[r].size()?energy[r][w]:0.0;
                            const double overlap=std::max(0.0,std::min(900.0,t.h-w*900.0));
                            peak=std::max(peak,((e+t.delta[r][w])+idle[r]*overlap)/900);
                        }
                        demand.add(rates[r]*peak);
                    }
                    t.cost=((active_tou+t.delta_tou)+idle_tou.value())+demand.value();
                    trials.push_back(std::move(t));
                }
            }
            if (trials.empty()) throw std::invalid_argument("No BILL4 paths");
            auto by_cost=[](const Trial& a,const Trial& b){return a.cost<b.cost;};
            auto by_flow=[](const Trial& a,const Trial& b){return a.flow<b.flow;};
            auto [c0,c1]=std::minmax_element(trials.begin(),trials.end(),by_cost);
            auto [f0,f1]=std::minmax_element(trials.begin(),trials.end(),by_flow);
            const double cspan=c1->cost-c0->cost, fspan=f1->flow-f0->flow;
            // Very small cost ranges magnify rounding. Defer the whole
            // guide to the Python implementation when such a range matters.
            if (cspan>0 && cspan<1e-10)
                return py::dict("reference_required"_a=true);
            std::vector<double> scores;
            for (const auto& t:trials)
                scores.push_back((1-weight)*(t.cost-c0->cost)/(cspan?cspan:1) +
                                 weight*(t.flow-f0->flow)/(fspan?fspan:1));
            auto [lo,hi]=std::minmax_element(scores.begin(),scores.end());
            const double threshold=(*lo+0.05*(*hi-*lo))+1e-12;
            std::vector<int> rcl;
            for (int i=0;i<static_cast<int>(scores.size());++i)
                if (scores[i]<=threshold) rcl.push_back(i);
            Trial& chosen=trials[rcl[pick(rcl.size()).cast<std::size_t>()]];
            ms[p]=chosen.p; ms[d]=chosen.d;
            starts[p]=chosen.ps; starts[d]=chosen.ds;
            commit(calendars[chosen.p],p,chosen.ps);
            commit(calendars[chosen.d],d,chosen.ds);
            active_tou+=chosen.delta_tou;
            prefix_h=chosen.h;
            for (auto& [m,updated]:chosen.unions) busy[m]=std::move(updated);
            for (std::size_t r=0;r<energy.size();++r) {
                energy[r].resize(chosen.delta[r].size());
                for (std::size_t w=0;w<energy[r].size();++w)
                    energy[r][w]+=chosen.delta[r][w];
            }
        }
        return py::dict("ms"_a=ms,"starts"_a=starts,"reference_required"_a=false);
    }

    py::dict score_orders(
        const std::vector<int>& ms,
        const py::array_t<std::int32_t, py::array::c_style>& orders,
        int workers, bool return_starts
    ) const {
        const auto n = static_cast<py::ssize_t>(ops.size());
        const auto regions = static_cast<py::ssize_t>(rates.size());
        if (orders.ndim() != 2 || orders.shape(1) != n || workers < 1 || n == 0) {
            throw std::invalid_argument("Expected nonempty [B, 2N] operation orders and positive workers");
        }
        const auto grouped = group(ms);
        const auto k = orders.shape(0);
        const auto data = orders.unchecked<2>();
        std::vector<std::vector<int>> valid;
        valid.reserve(k);
        for (py::ssize_t i = 0; i < k; ++i) {
            std::vector<bool> seen(n, false);
            std::vector<int> row;
            row.reserve(n);
            for (py::ssize_t j = 0; j < n; ++j) {
                const int op = data(i, j);
                if (op < 0 || op >= n || seen[op] || (op % 2 && !seen[op - 1]))
                    throw std::invalid_argument("Orders must be permutations with Prefill before Decode");
                row.push_back(op);
                seen[op] = true;
            }
            valid.push_back(std::move(row));
        }
        std::vector<Row> output(k);
        const int count = static_cast<int>(std::min<py::ssize_t>(k, workers));
        std::vector<std::exception_ptr> errors(count);
        {
            py::gil_scoped_release release;
            auto process = [&](int worker) {
                try {
                    for (py::ssize_t i = worker; i < k; i += count) {
                        output[i] = serial_priority(ms, valid[i]);
                        if (!output[i].fallback)
                            output[i].bill = charge(ms, output[i].starts, grouped);
                    }
                } catch (...) { errors[worker] = std::current_exception(); }
            };
            struct Join {
                std::vector<std::thread> threads;
                ~Join() { for (auto& thread : threads) thread.join(); }
            } join;
            join.threads.reserve(count);
            for (int w = 1; w < count; ++w) join.threads.emplace_back(process, w);
            if (count) process(0);
        }
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        py::array_t<double> flows(k), bills(k), tous(k), horizons(k), demands({k, regions});
        py::array_t<double> starts({return_starts ? k : 0, n});
        py::array_t<bool> fell_back(k);
        const auto inf = std::numeric_limits<double>::infinity();
        for (py::ssize_t i = 0; i < k; ++i) {
            const auto& row = output[i];
            *fell_back.mutable_data(i) = row.fallback;
            *flows.mutable_data(i) = row.fallback ? inf : row.bill.flow;
            *bills.mutable_data(i) = row.fallback ? inf : row.bill.total;
            *tous.mutable_data(i) = row.fallback ? inf : row.bill.tou;
            *horizons.mutable_data(i) = row.fallback ? inf : row.bill.horizon;
            if (row.fallback) {
                std::fill_n(demands.mutable_data(i), regions, inf);
                if (return_starts) std::fill_n(starts.mutable_data(i), n, inf);
            } else {
                std::copy(row.bill.demands.begin(), row.bill.demands.end(), demands.mutable_data(i));
                if (return_starts)
                    std::copy(row.starts.begin(), row.starts.end(), starts.mutable_data(i));
            }
        }
        auto result = py::dict("flows"_a=flows, "bills"_a=bills, "tous"_a=tous,
                               "demands"_a=demands, "horizons"_a=horizons, "fell_back"_a=fell_back);
        if (return_starts) result["starts"] = starts;
        return result;
    }

    std::optional<std::vector<int>> priority_order(
        const std::vector<int>& ms, double alpha, int window, const std::vector<double>& bias
    ) const {
        if (ops.empty() || !(alpha >= 0 && alpha <= 1) || window < 0
            || (!bias.empty() && bias.size() != ops.size())) {
            throw std::invalid_argument("Invalid priority configuration");
        }
        group(ms);
        for (double x : bias) if (!std::isfinite(x)) return std::nullopt;
        py::gil_scoped_release release;
        const int n = static_cast<int>(ops.size());
        std::vector<double> durations;
        durations.reserve(n);
        for (const auto& op : ops) durations.push_back(op.duration);
        std::sort(durations.begin(), durations.end());
        const auto scale = std::max(1.0, (durations[n/2-1] + durations[n/2]) * 0.5);
        std::vector<Calendar> calendars(machines.size());
        std::vector<int> calendar_version(machines.size(), 0), cached_version(n, -1);
        std::vector<double> starts(n, -1), feasible_start(n), bonus(n), remaining(n);
        std::vector<int> order, legal;
        order.reserve(n);
        legal.reserve(n);
        int open = 0;
        for (int o = 0; o < n; ++o) {
            double work = ops[o].duration;
            if (!(o % 2)) work += ops[o+1].duration + (ms[o] != ms[o+1] ? kv[o/2] : 0.0);
            remaining[o] = work / scale - (o % 2 ? 0.5 : 0.0);
        }
        for (int step = 0; step < n; ++step) {
            legal.clear();
            double earliest_any = std::numeric_limits<double>::infinity();
            for (int o = 0; o < n; ++o) {
                if (starts[o] >= 0 || (o % 2 ? starts[o-1] < 0 : window > 0 && open >= window))
                    continue;
                const int m = ms[o];
                const auto& cal = calendars[m];
                if (cached_version[o] != calendar_version[m]) {
                    const auto start = earliest(cal, o, m, ready(ms, starts, o));
                    if (!std::isfinite(start) || start + ops[o].duration > horizon)
                        return std::nullopt;
                    const auto boundary = std::upper_bound(cal.bounds.begin(), cal.bounds.end(), start);
                    const auto i = boundary - cal.bounds.begin();
                    const auto load = i ? cal.loads[i-1] : SegmentLoad{};
                    feasible_start[o] = start;
                    bonus[o] = 0;
                    if (load.compute > 0 || load.memory > 0) {
                        const auto c = load.compute + ops[o].compute;
                        const auto v = (load.memory + ops[o].memory) / machines[m].memory;
                        bonus[o] = 0.5 * (c + v) - 0.5 * std::abs(c - v);
                    }
                    cached_version[o] = calendar_version[m];
                }
                earliest_any = std::min(earliest_any, feasible_start[o]);
                legal.push_back(o);
            }
            int choice = -1;
            std::tuple<double, double, int> best;
            for (int o : legal) {
                double key = alpha * ((feasible_start[o] - earliest_any) / scale + remaining[o])
                           - (1 - alpha) * bonus[o] + (bias.empty() ? 0.0 : bias[o]);
                if (!std::isfinite(key)) return std::nullopt;
                auto trial = std::make_tuple(key, feasible_start[o], o);
                if (choice < 0 || trial < best) {
                    best = trial;
                    choice = o;
                }
            }
            if (choice < 0) return std::nullopt;
            const int m = ms[choice];
            starts[choice] = feasible_start[choice];
            commit(calendars[m], choice, starts[choice]);
            ++calendar_version[m];
            order.push_back(choice);
            open += choice % 2 ? -1 : 1;
        }
        return order;
    }

    py::dict run(const std::vector<int>& ms, const Array& actions,
                 const std::vector<double>& fallback, const std::vector<int>& fallback_order,
                 bool emit_windows, int workers, bool profiling,
                 const std::optional<Array>& anchors, bool endpoint) const {
        if (actions.ndim() != 2 || actions.shape(1) != static_cast<py::ssize_t>(ops.size()))
            throw std::invalid_argument("Expected [K, 2N] offsets");
        const auto k = actions.shape(0);
        if (anchors && (anchors->ndim()!=2 || anchors->shape(0)!=k ||
                        anchors->shape(1)!=actions.shape(1)))
            throw std::invalid_argument("Anchor shape must equal the offset shape");
        if (workers < 1) throw std::invalid_argument("workers must be positive");
        if (fallback.size() != ops.size() || fallback_order.size() != ops.size())
            throw std::invalid_argument("A certified fallback is required");
        const auto* data = actions.data();
        const auto* absolute = anchors ? anchors->data() : nullptr;
        for (py::ssize_t i = 0; i < actions.size(); ++i) {
            if (!std::isfinite(data[i]) || data[i] < 0)
                throw std::invalid_argument("Offsets must be finite and nonnegative");
            if (absolute && (!std::isfinite(absolute[i]) || absolute[i]<-1))
                throw std::invalid_argument("Anchors must be finite and >= -1");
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
                        if (endpoint && i==0) {
                            row.starts=fallback;
                            row.order=fallback_order;
                        } else {
                            const auto pos=i*ops.size();
                            decode(row, ms, data+pos, fallback, fallback_order,
                                   absolute ? absolute+pos : nullptr);
                        }
                        const auto decoded = profiling ? Clock::now() : Clock::time_point{};
                        row.bill = charge(ms, row.starts, region_ops);
                        if (profiling) {
                            row.decode_seconds = Seconds(decoded - begin).count();
                            row.bill_seconds = Seconds(Clock::now() - decoded).count();
                        }
                    }
                } catch (...) { errors[worker] = std::current_exception(); }
            };
            struct JoinedThreads {
                std::vector<std::thread> workers;
                ~JoinedThreads() { for (auto& worker : workers) worker.join(); }
            } threads;
            threads.workers.reserve(count);
            for (int i = 1; i < count; ++i) threads.workers.emplace_back(run_rows, i);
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
                      const std::vector<std::tuple<int,double,double,double,int>>&,
                      const std::vector<std::vector<std::tuple<double,double,double>>>&,
                      std::vector<double>, std::vector<double>, std::vector<double>,
                      double, double, double>())
        .def("prepare", &Engine::prepare, "ms"_a, "features"_a,
             "extra_os"_a=false, "paired_os"_a=false, "single_os"_a=false, "work_metrics"_a=false)
        .def("bill_guide", &Engine::bill_guide)
        .def("run", &Engine::run)
        .def("score_orders", &Engine::score_orders, "ms"_a, "orders"_a.noconvert(),
             "workers"_a=1, "return_starts"_a=false)
        .def("priority_order", &Engine::priority_order, "ms"_a, "alpha"_a,
             "window"_a=0, "bias"_a=std::vector<double>{});
}
