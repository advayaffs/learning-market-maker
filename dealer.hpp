// A dealer who sees neither the true value nor how informed the crowd is.
//
// Hidden state: value v is -1 or +1, and the informed share a is low or high.
// Both switch at random. Each step the dealer posts a bid and an ask around
// his own estimate of the value, then sees a buy, a sell or nothing.
//   informed trader (chance a):  trades only when the quote is wrong in his favour
//   other trader (chance 1 - a): picks a side, trades with chance exp(-k * distance),
//                                where distance is measured from the fair public estimate
// The dealer's belief is four probabilities. The best policy is found by value
// iteration on a grid over all such beliefs.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

using Belief = std::array<double, 4>;       // (v-,low) (v+,low) (v-,high) (v+,high)
using Obs = std::array<double, 3>;          // chance of buy, sell, nothing

struct World {
    double low = 0.1, high = 0.5;           // informed share in each regime
    double k = 2.0;                         // how fast ordinary demand fades
    double flip = 0.01;                     // chance per step that the value switches
    double shift = 0.002;                   // chance per step that the crowd changes
    double discount = 0.99;
    double v(int x) const { return x & 1 ? 1 : -1; }
    double share(int x) const { return x & 2 ? high : low; }
};

struct Quote { double bid = 0, ask = 0; };  // distances from the estimated value

constexpr double EPS = 1e-9;                // a quote equal to the value gives no reason to trade

inline double mean(const Belief& b) { return b[1] + b[3] - b[0] - b[2]; }

inline Obs chances(const World& w, int x, double m, Quote q) {
    double a = w.share(x), ask = m + q.ask, bid = m - q.bid;
    double buy = (w.v(x) > ask + EPS ? a : 0) + (1 - a) / 2 * std::min(1.0, std::exp(-w.k * q.ask));
    double sell = (w.v(x) < bid - EPS ? a : 0) + (1 - a) / 2 * std::min(1.0, std::exp(-w.k * q.bid));
    return {buy, sell, 1 - buy - sell};
}

inline Belief drift(const World& w, const Belief& b) {
    Belief c, d;
    for (int x = 0; x < 4; ++x) c[x] = (1 - w.flip) * b[x] + w.flip * b[x ^ 1];
    for (int x = 0; x < 4; ++x) d[x] = (1 - w.shift) * c[x] + w.shift * c[x ^ 2];
    return d;
}

// Bayes' rule after seeing outcome o, then one step of random switching.
// Returns the chance of that outcome.
inline double update(const World& w, const Belief& b, Quote q, int o, Belief& next) {
    double z = 0, m = mean(b);
    for (int x = 0; x < 4; ++x) z += next[x] = b[x] * chances(w, x, m, q)[o];
    if (z <= 1e-300) { next = b; return 0; }
    for (double& p : next) p /= z;
    next = drift(w, next);
    return z;
}

inline double expected_profit(const World& w, const Belief& b, Quote q) {
    double m = mean(b), r = 0;
    for (int x = 0; x < 4; ++x) {
        Obs p = chances(w, x, m, q);
        r += b[x] * (p[0] * (m + q.ask - w.v(x)) + p[1] * (w.v(x) - m + q.bid));
    }
    return r;
}

// Grid over beliefs, stored as: chance the value is up, and the chance the crowd
// is informed given each value. Points crowd towards certainty, where beliefs
// spend most of their time. Values between points are interpolated linearly.
class Grid {
public:
    int np, nc;
    std::vector<Belief> points;
    struct Corner { std::array<int, 8> id; std::array<double, 8> w; };

    explicit Grid(int size) : np(4 * size + 1), nc(size + 1) {
        for (int i = 0; i < np; ++i) for (int j = 0; j < nc; ++j) for (int k = 0; k < nc; ++k) {
            double up = warp(double(i) / (np - 1)), hu = warp(double(j) / (nc - 1)), hd = warp(double(k) / (nc - 1));
            points.push_back({(1 - up) * (1 - hd), up * (1 - hu), (1 - up) * hd, up * hu});
        }
    }
    Corner locate(const Belief& b) const {
        double up = b[1] + b[3], down = b[0] + b[2];
        double hu = up > 1e-12 ? b[3] / up : 0.5, hd = down > 1e-12 ? b[2] / down : 0.5;
        auto [i, x] = cell(up, np); auto [j, y] = cell(hu, nc); auto [k, z] = cell(hd, nc);
        Corner c;
        for (int s = 0; s < 8; ++s) {
            int a = s >> 2, e = s >> 1 & 1, g = s & 1;
            c.id[s] = ((i + a) * nc + j + e) * nc + k + g;
            c.w[s] = (a ? x : 1 - x) * (e ? y : 1 - y) * (g ? z : 1 - z);
        }
        return c;
    }
    double read(const std::vector<double>& V, const Belief& b) const {
        Corner c = locate(b); double s = 0;
        for (int i = 0; i < 8; ++i) s += c.w[i] * V[c.id[i]];
        return s;
    }
private:
    static double warp(double u) { return (1 - std::cos(M_PI * u)) / 2; }
    static std::pair<int, double> cell(double p, int n) {
        p = std::clamp(p, 0.0, 1.0);
        int i = std::min(int(std::acos(1 - 2 * p) / M_PI * (n - 1)), n - 2);
        double lo = warp(double(i) / (n - 1)), hi = warp(double(i + 1) / (n - 1));
        return {i, std::clamp((p - lo) / (hi - lo), 0.0, 1.0)};
    }
};

class Dealer {
public:
    World w;
    Grid grid;
    std::vector<Quote> quotes;
    std::vector<double> V;
    std::vector<int> best, greedy;          // chosen quote at each grid belief
    int sweeps = 0;

    Dealer(World world, int n, double step = 0.1, double widest = 2.0) : w(world), grid(n) {
        int m = int(std::lround(widest / step));
        for (int i = 0; i <= m; ++i) for (int j = 0; j <= m; ++j) quotes.push_back({i * step, j * step});
        solve();
    }

    double lookahead(const Belief& b, Quote q) const {
        double s = expected_profit(w, b, q); Belief next;
        for (int o = 0; o < 3; ++o) { double p = update(w, b, q, o, next); if (p > 0) s += w.discount * p * grid.read(V, next); }
        return s;
    }
    // Best quote among those chosen at the surrounding grid beliefs.
    Quote act(const Belief& b, bool patient) const {
        auto c = grid.locate(b); const auto& plan = patient ? best : greedy;
        Quote top; double score = -1e300;
        for (int i = 0; i < 8; ++i) if (c.w[i] > 0) {
            Quote q = quotes[plan[c.id[i]]]; double s = patient ? lookahead(b, q) : expected_profit(w, b, q);
            if (s > score) { score = s; top = q; }
        }
        return top;
    }

private:
    void solve() {
        size_t P = grid.points.size(), Q = quotes.size();
        struct Entry { std::array<int, 24> id; std::array<float, 24> w; float r; };
        std::vector<Entry> table(P * Q);
        for (size_t i = 0; i < P; ++i) for (size_t j = 0; j < Q; ++j) {
            Entry& e = table[i * Q + j]; Belief next;
            e.r = float(expected_profit(w, grid.points[i], quotes[j]));
            for (int o = 0; o < 3; ++o) {
                double p = update(w, grid.points[i], quotes[j], o, next);
                auto c = grid.locate(next);
                for (int s = 0; s < 8; ++s) { e.id[8 * o + s] = c.id[s]; e.w[8 * o + s] = float(w.discount * p * c.w[s]); }
            }
        }
        V.assign(P, 0); best.assign(P, 0); greedy.assign(P, 0);
        auto score = [&](const Entry& e) { double s = e.r; for (int t = 0; t < 24; ++t) s += e.w[t] * V[e.id[t]]; return s; };
        for (size_t i = 0; i < P; ++i)
            for (size_t j = 1; j < Q; ++j) if (table[i * Q + j].r > table[i * Q + greedy[i]].r) greedy[i] = int(j);
        for (double change = 1; change > 1e-6 && sweeps < 2000; ++sweeps) {
            change = 0;
            for (size_t i = 0; i < P; ++i) {
                double top = -1e300;
                for (size_t j = 0; j < Q; ++j) { double s = score(table[i * Q + j]); if (s > top) { top = s; best[i] = int(j); } }
                change = std::max(change, std::abs(top - V[i])); V[i] = top;
            }
            for (int r = 0; r < 30; ++r) for (size_t i = 0; i < P; ++i) V[i] = score(table[i * Q + best[i]]);
        }
    }
};
