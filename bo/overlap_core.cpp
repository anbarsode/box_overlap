// Single-threaded constant-density box overlap, with a sorted interval sweep.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <limits>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

struct Block {
    size_t n, d, axis, stride;
    bool unit_weights = true;
    std::vector<double> rows, inverse_volume, lower, upper;

    Block(Array input, size_t coordinate)
        : axis(coordinate) {
        if (input.ndim() != 2 || input.shape(1) < 4 || (input.shape(1) - 2) % 2)
            throw std::invalid_argument("Box rows must have shape (n, 2*d+2)");
        n = input.shape(0);
        stride = input.shape(1);
        d = (stride - 2) / 2;
        if (axis >= d) throw std::invalid_argument("Ordering coordinate outside block");
        // Own one compact copy, so subsequent changes in Python cannot invalidate the sweep.
        if (!std::all_of(input.data(), input.data() + input.size(),
                         [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("Box values must be finite");
        rows.resize(n * stride);
        const double* source = input.data();
        std::vector<size_t> order;
        for (size_t i = 1; i < n; ++i) {
            if (source[i*stride + axis] < source[(i-1)*stride + axis]) {
                order.resize(n);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](size_t j, size_t k) {
                    return source[j*stride + axis] < source[k*stride + axis];
                });
                break;
            }
        }
        lower.assign(d, 0);
        upper.assign(d, 0);
        inverse_volume.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double* row = rows.data() + i * stride;
            std::copy_n(source + (order.empty() ? i : order[i]) * stride, stride, row);
            unit_weights = unit_weights && row[stride - 1] == 1;
            if (row[stride - 2] <= 0 || row[stride - 1] < 0)
                throw std::invalid_argument("Box densities must be positive and weights nonnegative");
            double volume = 1;
            for (size_t k = 0; k < d; ++k) {
                const double width = row[d + k] - row[k];
                if (!(width > 0)) throw std::invalid_argument("Box widths must be positive");
                volume *= width;
                if (i == 0 || row[k] < lower[k]) lower[k] = row[k];
                if (i == 0 || row[d + k] > upper[k]) upper[k] = row[d + k];
            }
            inverse_volume[i] = 1 / volume;
            if (!(volume > 0) || !std::isfinite(volume) || !std::isfinite(inverse_volume[i]))
                throw std::invalid_argument("Box volumes must be positive and finite");
        }
    }
};

// One regular population grid is shared by the prepared events in a pair job.
struct PriorGrid {
    size_t bins;
    std::array<double, 3> lower, upper, inverse_step;
    std::vector<double> density;
    double floor;

    PriorGrid(std::array<double, 3> lo, std::array<double, 3> hi, Array values, double minimum)
        : lower(lo), upper(hi), floor(minimum) {
        if (values.ndim() != 3 || values.shape(0) < 2 || values.shape(0) != values.shape(1)
            || values.shape(0) != values.shape(2))
            throw std::invalid_argument("Population prior requires a cubic density grid");
        bins = values.shape(0);
        if (!std::isfinite(floor) || floor <= 0)
            throw std::invalid_argument("Population prior floor must be positive and finite");
        for (size_t k = 0; k < 3; ++k) {
            double span = upper[k] - lower[k];
            if (!(span > 0) || !std::isfinite(span))
                throw std::invalid_argument("Population prior ranges must be positive and finite");
            inverse_step[k] = bins / span;
        }
        density.assign(values.data(), values.data() + values.size());
        if (!std::all_of(density.begin(), density.end(),
                         [](double x) { return std::isfinite(x) && x > 0; }))
            throw std::invalid_argument("Population density must be positive and finite");
    }

    double evaluate(const std::array<double, 3>& point) const {
        // Match linear interpolation between bin centers with constant edge extensions.
        std::array<size_t, 3> index;
        std::array<double, 3> fraction;
        for (size_t axis = 0; axis < 3; ++axis) {
            if (point[axis] < lower[axis] || point[axis] > upper[axis]) return floor;
            double pos = std::clamp((point[axis] - lower[axis])*inverse_step[axis] - .5,
                                    0., double(bins - 1));
            index[axis] = std::min(size_t(pos), bins - 2);
            fraction[axis] = pos - index[axis];
        }
        size_t i = (index[0]*bins + index[1])*bins + index[2];
        size_t plane = bins*bins;
        double f = fraction[2], g = fraction[1], h = fraction[0];
        double a = (1-f)*density[i] + f*density[i+1];
        double b = (1-f)*density[i+bins] + f*density[i+bins+1];
        double c = (1-f)*density[i+plane] + f*density[i+plane+1];
        double d = (1-f)*density[i+plane+bins] + f*density[i+plane+bins+1];
        return (1-h)*((1-g)*a + g*b) + h*((1-g)*c + g*d);
    }
};

// Count the unlensed samples in an axis-aligned box. A covered node
// contributes its complete sample count without visiting its points.
struct SampleIndex {
    using Point = std::array<double, 3>;
    struct Node {
        Point lower, upper;
        size_t begin, end;
        size_t left = 0, right = 0;
    };
    std::vector<Point> samples;
    std::vector<Node> nodes;

    explicit SampleIndex(Array input) {
        if (input.ndim() != 2 || input.shape(1) != 3 || input.shape(0) == 0)
            throw std::invalid_argument("Unlensed samples must have shape (N, 3) with N > 0");
        const double* values = input.data();
        if (!std::all_of(values, values + input.size(),
                         [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("Unlensed samples must be finite");
        samples.resize(input.shape(0));
        for (size_t i = 0; i < samples.size(); ++i)
            std::copy_n(values + 3*i, 3, samples[i].begin());
        build(0, samples.size());
    }

    size_t build(size_t begin, size_t end) {
        Node node{samples[begin], samples[begin], begin, end};
        for (size_t i = begin + 1; i < end; ++i) {
            for (size_t k = 0; k < 3; ++k) {
                node.lower[k] = std::min(node.lower[k], samples[i][k]);
                node.upper[k] = std::max(node.upper[k], samples[i][k]);
            }
        }
        size_t id = nodes.size();
        nodes.push_back(node);
        if (end - begin <= 32) return id;

        // Bisect the widest axis at its sample median.
        size_t axis = 0;
        for (size_t k = 1; k < 3; ++k)
            if (node.upper[k] - node.lower[k] > node.upper[axis] - node.lower[axis]) axis = k;
        size_t middle = begin + (end - begin)/2;
        std::nth_element(samples.begin()+begin, samples.begin()+middle, samples.begin()+end,
                         [axis](const Point& a, const Point& b) { return a[axis] < b[axis]; });
        size_t left = build(begin, middle), right = build(middle, end);
        nodes[id].left = left;
        nodes[id].right = right;
        return id;
    }

    int64_t count_node(size_t id, const double* lower, const double* upper) const {
        const auto& node = nodes[id];
        bool enclosed = true;
        for (size_t k = 0; k < 3; ++k) {
            if (node.upper[k] < lower[k] || node.lower[k] > upper[k]) return 0;
            enclosed &= lower[k] <= node.lower[k] && node.upper[k] <= upper[k];
        }
        if (enclosed) return node.end - node.begin;
        if (node.left)
            return count_node(node.left, lower, upper) + count_node(node.right, lower, upper);

        int64_t count = 0;
        for (size_t i = node.begin; i < node.end; ++i) {
            const auto& p = samples[i];
            count += lower[0] <= p[0] && p[0] <= upper[0] &&
                     lower[1] <= p[1] && p[1] <= upper[1] &&
                     lower[2] <= p[2] && p[2] <= upper[2];
        }
        return count;
    }

    py::array_t<int64_t> count(Array boxes) const {
        if (boxes.ndim() != 2 || boxes.shape(1) != 8)
            throw std::invalid_argument("Unlensed counts require packed three-dimensional boxes");
        const double* row = boxes.data();
        py::array_t<int64_t> result(boxes.shape(0));
        auto* out = result.mutable_data();
        const auto n = boxes.shape(0);
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i, row += 8)
            out[i] = count_node(0, row, row + 3);
        return result;
    }
};

struct Event {
    std::array<Block, 2> blocks;
    double unlensed_mass;
    bool has_prior;
    std::string coordinates;
    std::shared_ptr<PriorGrid> prior;

    Event(Array first, Array second, size_t axis0, size_t axis1, double mass,
          std::string layout, std::shared_ptr<PriorGrid> grid)
        : blocks{Block(first, axis0), Block(second, axis1)}, unlensed_mass(mass),
          has_prior(mass > 0), coordinates(std::move(layout)), prior(std::move(grid)) {
        if (!std::isfinite(mass) || mass < 0 ||
            (has_prior && (blocks[0].d != 3 || blocks[1].d != 2)) || (prior && !has_prior))
            throw std::invalid_argument("Invalid unlensed integral or block dimensions");
    }
};
static void check_layout(const Event& a, const Event& b) {
    if (a.coordinates != b.coordinates || a.has_prior != b.has_prior)
        throw std::invalid_argument("Pair events must use the same coordinates and scoring model");
    for (size_t k = 0; k < 2; ++k)
        if (a.blocks[k].d != b.blocks[k].d || a.blocks[k].axis != b.blocks[k].axis)
            throw std::invalid_argument("Pair events must use matching block dimensions and sort axes");
}

using EventPtr = std::shared_ptr<Event>;
struct Events {
    std::vector<EventPtr> values;
    explicit Events(std::vector<EventPtr> events) : values(std::move(events)) {}
};

template <size_t Dimension, bool FirstAxis>
static double sweep_overlap(const Block& a, const Block& b,
                            const PriorGrid* prior, bool unit_weight) {
    const size_t d = Dimension ? Dimension : a.d;
    const size_t axis = FirstAxis ? 0 : a.axis;
    const size_t stride = 2*d + 2;
    double total = 0;
    size_t start = 0;
    for (size_t i = 0; i < a.n; ++i) {
        const double* x = a.rows.data() + i * stride;
        // Lower bounds of A are monotone. Only discard a PREFIX of B here:
        // sorted lower bounds do not imply sorted upper bounds.
        while (start < b.n && b.rows[start * stride + d + axis] <= x[axis])
            ++start;
        for (size_t j = start; j < b.n; ++j) {
            const double* y = b.rows.data() + j * stride;
            if (y[axis] >= x[d + axis]) break;
            double width = std::min(x[d + axis], y[d + axis]) - std::max(x[axis], y[axis]);
            if (width <= 0) continue;
            double volume = width;
            for (size_t k = 0; k < d; ++k) {
                if (k == axis) continue;
                width = std::min(x[d + k], y[d + k]) - std::max(x[k], y[k]);
                if (width <= 0) { volume = 0; break; }
                volume *= width;
            }
            if (volume == 0) continue;
            // fA=Vintersection/VA, fB=Vintersection/VB. Cancel Vintersection
            // in (fA*wA + fB*wB)/(fA+fB); inverse volumes are cached once.
            double effective_weight = 1;
            if (Dimension != 2 && prior) {
                std::array<double, 3> mid;
                for (size_t k = 0; k < 3; ++k) {
                    const double lo = std::max(x[k], y[k]);
                    mid[k] = lo + (std::min(x[3+k], y[3+k]) - lo)/2;
                }
                effective_weight = prior->evaluate(mid);
            } else if (!unit_weight) {
                effective_weight = (x[stride - 1] * a.inverse_volume[i]
                                  + y[stride - 1] * b.inverse_volume[j])
                                 / (a.inverse_volume[i] + b.inverse_volume[j]);
            }
            total += volume * x[stride - 2] * y[stride - 2] * effective_weight;
        }
    }
    return total;
}

static double block_overlap(const Block& a, const Block& b,
                            const PriorGrid* prior = nullptr) {
    if (a.d != b.d || a.axis != b.axis)
        throw std::invalid_argument("Events must use matching dimensions and ordering coordinates");
    if (!a.n || !b.n) return 0;
    for (size_t k = 0; k < a.d; ++k)
        if (a.upper[k] <= b.lower[k] || b.upper[k] <= a.lower[k]) return 0;

    // The standard intrinsic and sky layouts use their first axis. Specialize
    // the same sweep so the compiler can unroll coordinate checks and row access.
    const bool unit_weight = a.unit_weights && b.unit_weights;
    if (a.axis == 0) {
        if (a.d == 3) return sweep_overlap<3, true>(a, b, prior, unit_weight);
        if (a.d == 2) return sweep_overlap<2, true>(a, b, nullptr, unit_weight);
    }
    return sweep_overlap<0, false>(a, b, prior, unit_weight);
}

static std::array<double, 3> overlap_scores(const Event& a, const Event& b) {
    check_layout(a, b);
    if (a.has_prior && (!a.prior || a.prior != b.prior))
        throw std::invalid_argument("Use one shared population grid for both events");
    double io = block_overlap(a.blocks[0], b.blocks[0], a.prior.get());
    double so = block_overlap(a.blocks[1], b.blocks[1]);
    if (a.has_prior) {
        if (io != 0) io = (io / a.unlensed_mass) / b.unlensed_mass;
        so *= 4 * std::acos(-1.0);
    }
    const double score = io * so;
    if (!std::isfinite(io) || !std::isfinite(so) || !std::isfinite(score))
        throw std::overflow_error("Nonfinite box integral");
    return {io, so, score};
}

static double event_overlap(const Event& a, const Event& b) {
    return overlap_scores(a, b)[2];
}


// Geometry-only existence check. Densities and weights do not influence filtering.
static bool block_intersects(const Block& a, const Block& b) {
    if (a.d != b.d || a.axis != b.axis)
        throw std::invalid_argument("Events must use matching dimensions and ordering coordinates");
    if (!a.n || !b.n) return false;
    for (size_t k = 0; k < a.d; ++k)
        if (a.upper[k] <= b.lower[k] || b.upper[k] <= a.lower[k]) return false;
    size_t start = 0;
    for (size_t i = 0; i < a.n; ++i) {
        const double* x = a.rows.data() + i * a.stride;
        while (start < b.n && b.rows[start*b.stride + b.d + b.axis] <= x[a.axis]) ++start;
        for (size_t j = start; j < b.n; ++j) {
            const double* y = b.rows.data() + j*b.stride;
            if (y[b.axis] >= x[a.d + a.axis]) break;
            bool hit = true;
            for (size_t k = 0; k < a.d; ++k)
                if (x[a.d+k] <= y[k] || y[b.d+k] <= x[k]) { hit = false; break; }
            if (hit) return true;
        }
    }
    return false;
}

struct Node {
    std::vector<double> lower, upper;
    size_t begin, end;
    int left = -1, right = -1;
};

// Whole-box subdivision levels. Each level splits EVERY splittable group.
// For each group, examine cuts between adjacent box centers on every axis,
// minimising the sum of the two enclosing hypervolumes. Prefix/suffix bound
// unions evaluate all cuts in O(d*n*log(n)) work per level. This is a local
// minimum over center-ordered cuts, not a global optimum over groupings.
// Whole boxes are never cut, so enclosing bounds cover every density box.
struct Bounds {
    std::vector<double> lower, upper;
    double volume() const {
        double v = 1;
        for (size_t k = 0; k < lower.size(); ++k) v *= upper[k] - lower[k];
        return v;
    }
};
static Bounds box_bounds(const Block& b, size_t i) {
    const double* row = b.rows.data() + i*b.stride;
    return {std::vector<double>(row, row+b.d),
            std::vector<double>(row+b.d, row+2*b.d)};
}
static void extend(Bounds& a, const Bounds& b) {
    for (size_t k = 0; k < a.lower.size(); ++k) {
        a.lower[k] = std::min(a.lower[k], b.lower[k]);
        a.upper[k] = std::max(a.upper[k], b.upper[k]);
    }
}
static Bounds group_bounds(const Block& b, const std::vector<size_t>& group) {
    Bounds bounds = box_bounds(b, group[0]);
    for (size_t i = 1; i < group.size(); ++i) extend(bounds, box_bounds(b, group[i]));
    return bounds;
}
static std::vector<Bounds> partition_block(const Block& b, size_t levels) {
    if (!b.n) return {};
    if (levels == 0) return {{b.lower, b.upper}};
    std::vector<std::vector<size_t>> groups(1);
    groups[0].resize(b.n);
    std::iota(groups[0].begin(), groups[0].end(), 0);
    for (size_t level = 0; level < levels && groups.size() < b.n; ++level) {
        std::vector<std::vector<size_t>> next;
        for (const auto& group : groups) {
            if (group.size() < 2) { next.push_back(group); continue; }
            double best_cost = std::numeric_limits<double>::infinity();
            size_t best_cut = 0;
            std::vector<size_t> best_order;
            for (size_t axis = 0; axis < b.d; ++axis) {
                auto order = group;
                std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
                    const double* x = b.rows.data()+i*b.stride;
                    const double* y = b.rows.data()+j*b.stride;
                    return x[axis]+x[b.d+axis] < y[axis]+y[b.d+axis];
                });
                std::vector<Bounds> suffix(order.size());
                suffix.back() = box_bounds(b, order.back());
                for (size_t i = order.size()-1; i > 0; --i) {
                    suffix[i-1] = suffix[i];
                    extend(suffix[i-1], box_bounds(b, order[i-1]));
                }
                Bounds prefix = box_bounds(b, order[0]);
                bool improved = false;
                for (size_t cut = 1; cut < order.size(); ++cut) {
                    double cost = prefix.volume()+suffix[cut].volume();
                    if (cost < best_cost) {
                        best_cost = cost; best_cut = cut; improved = true;
                    }
                    extend(prefix, box_bounds(b, order[cut]));
                }
                // Keep one order per winning axis, rather than copying it for every cut.
                if (improved) best_order = std::move(order);
            }
            next.emplace_back(best_order.begin(), best_order.begin()+best_cut);
            next.emplace_back(best_order.begin()+best_cut, best_order.end());
        }
        groups = std::move(next);
    }
    std::vector<Bounds> result;
    for (const auto& group : groups) result.push_back(group_bounds(b, group));
    return result;
}

struct Entry {
    size_t event;
    Bounds bounds; // Coordinates follow the index block_order.
};
static std::vector<Entry> event_entries(const Event& event, size_t id,
                                       const std::array<size_t, 2>& counts,
                                       const std::array<size_t, 2>& block_order) {
    auto first = partition_block(event.blocks[0], counts[0]);
    auto second = partition_block(event.blocks[1], counts[1]);
    std::vector<Entry> entries;
    entries.reserve(first.size() * second.size());
    for (const auto& b : second) for (const auto& a : first) {
        const Bounds& start = block_order[0] == 0 ? a : b;
        const Bounds& end = block_order[0] == 0 ? b : a;
        Bounds bounds = start;
        bounds.lower.insert(bounds.lower.end(), end.lower.begin(), end.lower.end());
        bounds.upper.insert(bounds.upper.end(), end.upper.begin(), end.upper.end());
        entries.push_back({id, std::move(bounds)});
    }
    return entries;
}

// BVH over a few enclosing partitions per event. Tree entries retain the
// original event index. Queries consolidate repeated event indices BEFORE
// the exact sorted sub-box checks, so every candidate event is checked once.
struct EventIndex {
    std::vector<EventPtr> events;
    std::vector<Entry> entries;
    std::vector<size_t> order;
    std::vector<Node> nodes;
    std::array<size_t, 2> counts, block_order;
    std::vector<std::pair<size_t, size_t>> event_ranges;
    size_t d = 0;

    EventIndex(const Events& input, std::array<size_t, 2> partitions,
               std::array<size_t, 2> check_order)
        : events(input.values), counts(partitions), block_order(check_order) {
        if (block_order[0] > 1 || block_order[1] > 1 || block_order[0] == block_order[1])
            throw std::invalid_argument("block_order must be (0,1) or (1,0)");
        if (events.empty()) return;
        d = events[0]->blocks[1].d + events[0]->blocks[0].d;
        for (size_t i = 0; i < events.size(); ++i) {
            check_layout(*events[i], *events.front());
            size_t begin = entries.size();
            auto parts = event_entries(*events[i], i, counts, block_order);
            entries.insert(entries.end(), std::make_move_iterator(parts.begin()),
                           std::make_move_iterator(parts.end()));
            event_ranges.emplace_back(begin, entries.size());
        }
        order.resize(entries.size());
        std::iota(order.begin(), order.end(), 0);
        if (!order.empty()) build(0, order.size());
    }

    int build(size_t begin, size_t end) {
        Node node;
        node.begin = begin; node.end = end;
        Bounds bounds = entries[order[begin]].bounds;
        for (size_t i = begin+1; i < end; ++i) extend(bounds, entries[order[i]].bounds);
        node.lower = std::move(bounds.lower); node.upper = std::move(bounds.upper);
        int id = nodes.size();
        nodes.push_back(std::move(node));
        if (end-begin <= 8) return id;
        size_t axis = 0;
        double best = -1;
        for (size_t k = 0; k < d; ++k) {
            const auto& b = entries[order[begin]].bounds;
            double lo = b.lower[k]+b.upper[k], hi = lo;
            for (size_t i = begin+1; i < end; ++i) {
                const auto& x = entries[order[i]].bounds;
                double center = x.lower[k]+x.upper[k];
                lo = std::min(lo, center); hi = std::max(hi, center);
            }
            if (hi-lo > best) { best = hi-lo; axis = k; }
        }
        size_t middle = begin+(end-begin)/2;
        std::nth_element(order.begin()+begin, order.begin()+middle, order.begin()+end,
            [&](size_t i, size_t j) {
                const auto& a = entries[i].bounds;
                const auto& b = entries[j].bounds;
                return a.lower[axis]+a.upper[axis] < b.lower[axis]+b.upper[axis];
            });
        int left = build(begin, middle), right = build(middle, end);
        nodes[id].left = left; nodes[id].right = right;
        return id;
    }

    bool intersects_bounds(const Bounds& a, const std::vector<double>& lo,
                           const std::vector<double>& hi) const {
        for (size_t k = 0; k < d; ++k)
            if (a.upper[k] <= lo[k] || hi[k] <= a.lower[k]) return false;
        return true;
    }
    void visit(int id, const Bounds& query, int64_t after,
               std::vector<int64_t>& hits) const {
        const Node& node = nodes[id];
        if (!intersects_bounds(query, node.lower, node.upper)) return;
        if (node.left >= 0) {
            visit(node.left, query, after, hits); visit(node.right, query, after, hits);
            return;
        }
        for (size_t i = node.begin; i < node.end; ++i) {
            const Entry& entry = entries[order[i]];
            if (int64_t(entry.event) <= after) continue;
            if (intersects_bounds(query, entry.bounds.lower, entry.bounds.upper))
                hits.push_back(entry.event);
        }
    }

    std::vector<int64_t> query(const Event& event, int64_t after = -1,
                              bool exact = true, size_t* candidate_count = nullptr) const {
        std::vector<int64_t> hits;
        if (events.empty()) return hits;
        check_layout(event, *events.front());
        if (nodes.empty()) return hits;
        // Within-set queries reuse cached partitions. External queries create
        // only their own small partition set once per call.
        if (after >= 0) {
            auto range = event_ranges[after];
            for (size_t i = range.first; i < range.second; ++i)
                visit(0, entries[i].bounds, after, hits);
        } else {
            for (const auto& entry : event_entries(event, 0, counts, block_order))
                visit(0, entry.bounds, after, hits);
        }
        std::sort(hits.begin(), hits.end());
        hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
        if (candidate_count) *candidate_count += hits.size();
        if (exact) hits.erase(std::remove_if(hits.begin(), hits.end(), [&](int64_t j) {
            const Event& other = *events[j];
            return !block_intersects(event.blocks[block_order[0]], other.blocks[block_order[0]]) ||
                   !block_intersects(event.blocks[block_order[1]], other.blocks[block_order[1]]);
        }), hits.end());
        return hits;
    }
};

static py::tuple find_pairs_range(const EventIndex& index,
                                            size_t begin, size_t end) {
        if (begin > end || end > index.events.size())
            throw std::out_of_range("Event range outside index");
        std::vector<std::array<int64_t, 2>> pairs;
        size_t candidate_count = 0;
        {
            py::gil_scoped_release release;
            for (size_t i = begin; i < end; ++i)
                for (int64_t j : index.query(*index.events[i], i, true, &candidate_count))
                    pairs.push_back({int64_t(i), j});
        }
        py::array_t<int64_t> result({py::ssize_t(pairs.size()), py::ssize_t(2)});
        int64_t* out = result.mutable_data();
        for (size_t i = 0; i < pairs.size(); ++i) {
            out[2*i] = pairs[i][0]; out[2*i+1] = pairs[i][1];
        }
        return py::make_tuple(std::move(result), candidate_count);
}

PYBIND11_MODULE(_overlap, m) {
    m.doc() = "Single-threaded sorted box overlap calculations";
    py::class_<SampleIndex>(m, "SampleIndex")
        .def(py::init<Array>())
        .def("count", &SampleIndex::count);
    py::class_<PriorGrid, std::shared_ptr<PriorGrid>>(m, "PriorGrid")
        .def(py::init<std::array<double, 3>, std::array<double, 3>, Array, double>());
    py::class_<Event, EventPtr>(m, "PreparedEvent")
        .def(py::init<Array, Array, size_t, size_t, double, std::string,
                      std::shared_ptr<PriorGrid>>(),
             py::arg("first"), py::arg("second"), py::arg("axis0"), py::arg("axis1"),
             py::arg("unlensed_mass") = 0., py::arg("coordinates") = "",
             py::arg("prior") = nullptr);
    m.def("intersects", [](const Event& a, const Event& b, std::array<size_t, 2> order) {
        if (order[0] > 1 || order[1] != 1 - order[0])
            throw std::invalid_argument("Block order must contain 0 and 1");
        py::gil_scoped_release release;
        check_layout(a, b);
        return block_intersects(a.blocks[order[0]], b.blocks[order[0]]) &&
               block_intersects(a.blocks[order[1]], b.blocks[order[1]]);
    });
    m.def("overlap_scores", &overlap_scores, py::call_guard<py::gil_scoped_release>());
    py::class_<Events>(m, "PreparedEvents")
        .def(py::init<std::vector<EventPtr>>())
        .def("__len__", [](const Events& e) { return e.values.size(); });

    py::class_<EventIndex>(m, "EventIndex")
        .def(py::init<const Events&, std::array<size_t, 2>, std::array<size_t, 2>>(),
             py::arg("events"), py::arg("subdivisions") = std::array<size_t, 2>{0, 0},
             py::arg("block_order") = std::array<size_t, 2>{0, 1},
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("entry_count", [](const EventIndex& x) {return x.entries.size();})
        .def("__len__", [](const EventIndex& x) { return x.events.size(); });
    m.def("find_1vN", [](const Event& event, const EventIndex& index) {
        std::vector<int64_t> hits;
        { py::gil_scoped_release release; hits = index.query(event); }
        py::array_t<int64_t> result(hits.size());
        std::copy(hits.begin(), hits.end(), result.mutable_data());
        return result;
    });
    m.def("find_indexed_row", [](const EventIndex& index, size_t i) {
        if (i >= index.events.size()) throw std::out_of_range("Event outside index");
        size_t candidates = 0;
        std::vector<int64_t> hits;
        {
            py::gil_scoped_release release;
            hits = index.query(*index.events[i], i, true, &candidates);
        }
        py::array_t<int64_t> result(hits.size());
        std::copy(hits.begin(), hits.end(), result.mutable_data());
        return py::make_tuple(std::move(result), candidates);
    });
    m.def("overlap_score_row", [](const Event& event, const Events& events,
             py::array_t<int64_t, py::array::c_style | py::array::forcecast> hits) {
        if (hits.ndim() != 1) throw std::invalid_argument("Hits must be one-dimensional");
        auto positions = hits.unchecked<1>();
        py::array_t<double> result({hits.size(), py::ssize_t(3)});
        double* out = result.mutable_data();
        py::gil_scoped_release release;
        for (py::ssize_t k = 0; k < hits.size(); ++k) {
            int64_t j = positions(k);
            if (j < 0 || size_t(j) >= events.values.size())
                throw std::out_of_range("Event outside indexed score row");
            auto scores = overlap_scores(event, *events.values[j]);
            std::copy(scores.begin(), scores.end(), out + 3*k);
        }
        return result;
    });
    m.def("partition_bounds", [](const Event& event, size_t block, size_t count) {
        if (block > 1) throw std::out_of_range("Block index must be zero or one");
        std::vector<Bounds> parts;
        { py::gil_scoped_release release; parts = partition_block(event.blocks[block], count); }
        size_t d = event.blocks[block].d;
        py::array_t<double> result({py::ssize_t(parts.size()), py::ssize_t(2*d)});
        double* out = result.mutable_data();
        for (size_t i = 0; i < parts.size(); ++i) {
            std::copy(parts[i].lower.begin(), parts[i].lower.end(), out+i*2*d);
            std::copy(parts[i].upper.begin(), parts[i].upper.end(), out+i*2*d+d);
        }
        return result;
    });
    m.def("find_candidate_1vN", [](const Event& event, const EventIndex& index) {
        std::vector<int64_t> hits;
        { py::gil_scoped_release release; hits = index.query(event, -1, false); }
        py::array_t<int64_t> result(hits.size());
        std::copy(hits.begin(), hits.end(), result.mutable_data());
        return result;
    });
    m.def("find_NvN", [](const EventIndex& index) {
        return find_pairs_range(index, 0, index.events.size())[0].cast<py::array>();
    });
    m.def("find_NvN_range", &find_pairs_range);
    m.def("find_cross_row", [](const Event& event, const EventIndex& index) {
        size_t candidates = 0;
        std::vector<int64_t> hits;
        {
            py::gil_scoped_release release;
            hits = index.query(event, -1, true, &candidates);
        }
        py::array_t<int64_t> result(hits.size());
        std::copy(hits.begin(), hits.end(), result.mutable_data());
        return py::make_tuple(std::move(result), candidates);
    });
    m.def("overlap_1v1", [](const Event& a, const Event& b) {
        py::gil_scoped_release release;
        return event_overlap(a, b);
    });
    // Matching pairs only: no event tree, partitions, or cross product.
    m.def("find_paired", [](const Events& a, const Events& b) {
        if (a.values.size() != b.values.size())
            throw std::invalid_argument("Matching event sets must have equal lengths");
        py::array_t<bool> result(a.values.size());
        bool* output = result.mutable_data();
        py::gil_scoped_release release;
        for (size_t i = 0; i < a.values.size(); ++i) {
            check_layout(*a.values[i], *b.values[i]);
            output[i] = block_intersects(a.values[i]->blocks[0], b.values[i]->blocks[0]) &&
                        block_intersects(a.values[i]->blocks[1], b.values[i]->blocks[1]);
        }
        return result;
    });
    m.def("overlap_paired", [](const Events& a, const Events& b) {
        if (a.values.size() != b.values.size())
            throw std::invalid_argument("Matching event sets must have equal lengths");
        py::array_t<double> result(a.values.size());
        double* output = result.mutable_data();
        py::gil_scoped_release release;
        for (size_t i = 0; i < a.values.size(); ++i)
            output[i] = event_overlap(*a.values[i], *b.values[i]);
        return result;
    });
    m.def("overlap_1vN", [](const Event& a, const Events& events) {
        py::array_t<double> result(events.values.size());
        double* output = result.mutable_data();
        {
            py::gil_scoped_release release;
            for (size_t j = 0; j < events.values.size(); ++j)
                output[j] = event_overlap(a, *events.values[j]);
        }
        return result;
    });
    m.def("overlap_NvN_pairs", [](const Events& events,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> pairs) {
        if (pairs.ndim() != 2 || pairs.shape(1) != 2)
            throw std::invalid_argument("event_pairs must have shape (n_pairs, 2)");
        auto indices = pairs.unchecked<2>();
        for (py::ssize_t i = 0; i < pairs.shape(0); ++i)
            for (int k = 0; k < 2; ++k)
                if (indices(i, k) < 0 || size_t(indices(i, k)) >= events.values.size())
                    throw std::out_of_range("Event pair index outside event set");
        py::array_t<double> result(pairs.shape(0));
        double* output = result.mutable_data();
        {
            py::gil_scoped_release release;
            for (py::ssize_t i = 0; i < pairs.shape(0); ++i)
                output[i] = event_overlap(*events.values[indices(i, 0)],
                                          *events.values[indices(i, 1)]);
        }
        return result;
    });
    m.def("overlap_NvN", [](const Events& events) {
        py::ssize_t n = events.values.size();
        py::array_t<double> result({n, n});
        double* output = result.mutable_data();
        {
            py::gil_scoped_release release;
            for (py::ssize_t i = 0; i < n; ++i)
                for (py::ssize_t j = i; j < n; ++j) {
                    double value = event_overlap(*events.values[i], *events.values[j]);
                    output[i * n + j] = output[j * n + i] = value;
                }
        }
        return result;
    });
}
