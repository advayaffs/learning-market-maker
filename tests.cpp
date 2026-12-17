// Build: g++ -O3 -std=c++17 tests.cpp -o tests && ./tests
#include <cstdio>
#include <cstdlib>
#include "dealer.hpp"
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
    std::mt19937_64 rng(1); std::uniform_real_distribution<> U;
    auto random_belief = [&] { Belief b; double z = 0; for (double& p : b) z += p = -std::log(U(rng)); for (double& p : b) p /= z; return b; };
    World w;

    // Interpolation returns the grid points exactly, and weights always sum to one.
    Grid g(6); std::vector<double> V(g.points.size());
    for (size_t i = 0; i < V.size(); ++i) V[i] = mean(g.points[i]);
    for (int r = 0; r < 2000; ++r) {
        Belief b = random_belief(); auto c = g.locate(b); double s = 0;
        for (double x : c.w) { CHECK(x >= -1e-12); s += x; }
        CHECK(std::abs(s - 1) < 1e-12);
        CHECK(std::abs(g.read(V, b) - mean(b)) < 1e-12);      // exact for the estimated value
    }

    // Average belief after the update equals the belief before it, moved on one step.
    for (int r = 0; r < 500; ++r) {
        Belief b = random_belief(), next, total{}; Quote q{U(rng) * 2, U(rng) * 2}; double z = 0;
        for (int o = 0; o < 3; ++o) { double p = update(w, b, q, o, next); z += p; for (int x = 0; x < 4; ++x) total[x] += p * next[x]; }
        Belief want = drift(w, b); CHECK(std::abs(z - 1) < 1e-12);
        for (int x = 0; x < 4; ++x) CHECK(std::abs(total[x] - want[x]) < 1e-12);
    }

    // With nobody informed, the best distance is 1/k on each side.
    World plain = w; plain.low = plain.high = 0; Dealer easy(plain, 3);
    Quote q = easy.act({.25, .25, .25, .25}, true); CHECK(std::abs(q.bid - .5) < 1e-9 && std::abs(q.ask - .5) < 1e-9);

    // Beliefs are calibrated, and the solver's own value matches a fresh simulation.
    Dealer d(w, 8); double said[10]{}, came[10]{}, n[10]{}, sum = 0, sq = 0; const int paths = 6000, steps = 900;
    for (int r = 0; r < paths; ++r) {
        int x = int(U(rng) * 4); Belief b{.25, .25, .25, .25}, next; double v = 0, f = 1;
        for (int t = 0; t < steps; ++t) {
            double up = b[1] + b[3]; int k = std::min(9, int(up * 10)); said[k] += up; came[k] += x & 1; ++n[k];
            Quote a = d.act(b, true); double m = mean(b); Obs p = chances(w, x, m, a); double u = U(rng);
            int o = u < p[0] ? 0 : u < p[0] + p[1] ? 1 : 2;
            v += f * (o == 0 ? m + a.ask - w.v(x) : o == 1 ? w.v(x) - m + a.bid : 0); f *= w.discount;
            update(w, b, a, o, next); b = next;
            if (U(rng) < w.flip) x ^= 1;
            if (U(rng) < w.shift) x ^= 2;
        }
        sum += v; sq += v * v;
    }
    for (int k = 0; k < 10; ++k) CHECK(std::abs(said[k] - came[k]) / n[k] < 0.03);
    double avg = sum / paths, se = std::sqrt((sq / paths - avg * avg) / paths), solved = d.grid.read(d.V, {.25, .25, .25, .25});
    printf("value: solver %.3f, simulation %.3f (SE %.3f)\n", solved, avg, se);
    CHECK(std::abs(avg - solved) < 0.02 * solved + 3 * se);
    puts("all tests passed");
}
