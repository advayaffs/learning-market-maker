// Runs every experiment in the README and writes results/*.csv.
// Build: g++ -O3 -march=native -std=c++17 experiments.cpp -o dealer
#include <cstdio>
#include <functional>
#include "dealer.hpp"

using Policy = std::function<Quote(const Belief&)>;
struct Path { double profit = 0, spread = 0, error = 0, given_up = 0; };

// One simulated market. All policies share the same random numbers for a seed.
Path play(const World& w, const World& belief_world, const Policy& policy, const Dealer& ref, int steps, unsigned seed) {
    std::mt19937_64 rng(seed); std::uniform_real_distribution<> U;
    // `b` is what this dealer believes. `fair` is the correct belief given the public
    // history of quotes and trades; ordinary traders judge prices against that, so a
    // dealer with the wrong view cannot drag their idea of fair value with him.
    int x = int(U(rng) * 4); Belief b{.25, .25, .25, .25}, fair = b; Path out;
    for (int t = 0; t < steps; ++t) {
        double u = U(rng), f = U(rng), s = U(rng);
        double m = mean(b), centre = mean(fair); Quote q = policy(b);
        Quote seen{centre - (m - q.bid), m + q.ask - centre};       // distances others see
        Obs p = chances(w, x, centre, seen);
        int o = u < p[0] ? 0 : u > 1 - p[1] ? 1 : 2;
        if (o == 0) out.profit += m + q.ask - w.v(x);
        if (o == 1) out.profit += w.v(x) - m + q.bid;
        out.spread += q.bid + q.ask; out.error += std::abs(w.v(x) - m);
        out.given_up += expected_profit(w, fair, ref.act(fair, false)) - expected_profit(w, fair, seen);
        Belief next; update(belief_world, b, q, o, next); b = next;
        update(w, fair, seen, o, next); fair = next;
        if (f < w.flip) x ^= 1;
        if (s < w.shift) x ^= 2;
    }
    out.profit /= steps; out.spread /= steps; out.error /= steps; out.given_up /= steps;
    return out;
}

// Widest simple policy: one fixed distance on each side, with Bayesian updating.
double best_fixed(const World& w, const Dealer& d) {
    double top = -1e9, arg = 0;
    for (double h = .1; h <= 1.5; h += .1) {
        double s = 0; for (unsigned r = 0; r < 60; ++r) s += play(w, w, [&](const Belief&) { return Quote{h, h}; }, d, 4000, 900000 + r).profit;
        if (s > top) { top = s; arg = h; }
    }
    return arg;
}

int main() {
    const int steps = 4000, paths = 400;
    FILE* f = fopen("results/policies.csv", "w");
    fprintf(f, "flip,high,policy,seed,profit,spread,error,given_up\n");
    for (double flip : {.002, .005, .01, .02, .05, .1}) for (double high : {.3, .5, .7}) {
        if (flip != .01 && high != .5) continue;
        World w; w.flip = flip; w.high = high;
        Dealer d(w, 8); double h = best_fixed(w, d);
        auto run = [&](const char* name, const Policy& p) {
            for (int r = 0; r < paths; ++r) { Path q = play(w, w, p, d, steps, r); fprintf(f, "%g,%g,%s,%d,%.6f,%.6f,%.6f,%.6f\n", flip, high, name, r, q.profit, q.spread, q.error, q.given_up); }
        };
        run("Patient", [&](const Belief& b) { return d.act(b, true); });
        run("Greedy", [&](const Belief& b) { return d.act(b, false); });
        run("Fixed spread", [&](const Belief&) { return Quote{h, h}; });
        // Assumes the crowd never changes from its average mix.
        World avg = w; avg.low = avg.high = (w.low + w.high) / 2; Dealer a(avg, 8);
        for (int r = 0; r < paths; ++r) { Path q = play(w, avg, [&](const Belief& b) { return a.act(b, true); }, d, steps, r); fprintf(f, "%g,%g,Ignores crowd,%d,%.6f,%.6f,%.6f,%.6f\n", flip, high, r, q.profit, q.spread, q.error, q.given_up); }
        printf("flip %.3f high %.1f fixed %.1f sweeps %d\n", flip, high, h, d.sweeps); fflush(stdout);
    }
    fclose(f);

    f = fopen("results/grid.csv", "w"); fprintf(f, "n,points,value\n");
    for (int n : {4, 6, 8, 10, 12}) { Dealer d(World{}, n); fprintf(f, "%d,%zu,%.6f\n", n, d.grid.points.size(), d.grid.read(d.V, {.25, .25, .25, .25})); }
    fclose(f);

    f = fopen("results/quotes.csv", "w"); fprintf(f, "chance_up,chance_high,patient_bid,patient_ask,greedy_bid,greedy_ask\n");
    Dealer d(World{}, 8);
    for (double hi : {.1, .5, .9}) for (int i = 0; i <= 40; ++i) {
        double up = i / 40.; Belief b{(1 - up) * (1 - hi), up * (1 - hi), (1 - up) * hi, up * hi};
        Quote p = d.act(b, true), g = d.act(b, false);
        fprintf(f, "%g,%g,%g,%g,%g,%g\n", up, hi, p.bid, p.ask, g.bid, g.ask);
    }
    fclose(f);
}
