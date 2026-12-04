// Batched conditional planning and complete-game evaluation for the Phase IX
// extension.
#include "ix_transfer_game.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <unordered_set>
namespace py = pybind11;
namespace transfer {
template <class T>
using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;
struct Simulator : Game {
  Simulator(int id, const std::vector<double> &m, const std::vector<double> &sp,
            const std::vector<double> &pat, const std::vector<double> &conn,
            const std::vector<double> &opp, const std::array<U, 4> &ks,
            Arr<float> tab)
      : Game(id) {
    if (id < 0 || id > 2)
      throw std::invalid_argument("unknown game");
    mix = m;
    spatial = sp;
    pattern = pat;
    connected = conn;
    opposite = opp;
    keys = ks;
    if (id == 0) {
      if (tab.size() != 19683 * 2 * 28)
        throw std::invalid_argument("tic table size");
      tic_table.assign(tab.data(), tab.data() + tab.size());
    }
    if (mix.size() != 40 || spatial.size() != 2u * n ||
        pattern.size() != 2 * lines.size() || connected.size() != 2u * n ||
        opposite.size() != 2u * (n / 2))
      throw std::invalid_argument("reward dimensions");
  }
  std::vector<State> collect(int train, int held, U seed) const {
    if (train < 0 || held < 0 || train % 2 || held % 2)
      throw std::invalid_argument(
          "use nonnegative even board counts for equal seat coverage");
    std::vector<State> pools[2][2];
    std::unordered_set<State, Hash> seen;
    int sizes[2] = {train, held};
    for (U game = 0;; game++) {
      bool done = true;
      for (int p = 0; p < 2; p++)
        for (int s = 0; s < 2; s++)
          done &= int(pools[p][s].size()) >= sizes[p] / 2;
      if (done)
        break;
      if (game > 200000)
        throw std::runtime_error("root collection exhausted");
      State s = initial();
      U key = scramble(seed + game);
      for (int d = 0; unsigned offered = moves(s); d++) {
        if (d > 0 && seen.insert(s).second) {
          int p = scramble(orbit(s) ^ seed) % 5 < 2;
          if (int(pools[p][s[2]].size()) < sizes[p] / 2)
            pools[p][s[2]].push_back(s);
        }
        key = scramble(key + 17);
        int a = pick(offered, key);
        // Half of Connect Four collection games preferentially avoid ending on
        // this move.
        if (id == 1 && game % 2) {
          unsigned quiet = 0;
          for (unsigned z = offered; z; z &= z - 1) {
            int j = first(z);
            if (moves(step(s, j)))
              quiet |= 1u << j;
          }
          if (quiet)
            a = pick(quiet, key);
        }
        s = step(s, a);
      }
    }
    std::vector<State> out;
    for (int p = 0; p < 2; p++)
      for (int i = 0; i < sizes[p] / 2; i++)
        for (int s = 0; s < 2; s++)
          out.push_back(pools[p][s][i]);
    return out;
  }
  py::tuple inputs(const std::vector<State> &states) const {
    int size = states.size();
    Arr<float> xx({size, n + 1});
    Arr<bool> mm({size, actions});
    auto x = xx.mutable_unchecked<2>();
    auto m = mm.mutable_unchecked<2>();
    for (int i = 0; i < size; i++) {
      auto s = states[i];
      auto legal = moves(s);
      for (int j = 0; j < n; j++)
        x(i, j) = bool(s[0] & bit(j)) - int(bool(s[1] & bit(j)));
      x(i, n) = 1 - 2 * int(s[2]);
      for (int a = 0; a < actions; a++)
        m(i, a) = (legal >> a) & 1;
    }
    return py::make_tuple(xx, mm);
  }
  struct Cache {
    std::array<std::unordered_map<State, Pay, Hash>, 2> ends;
    Pay result(const Game &g, State s, int seat) {
      auto &tab = ends[seat];
      auto it = tab.find(s);
      if (it != tab.end())
        return it->second;
      auto val = g.terminal(s, seat);
      if (tab.size() < 16000)
        tab.emplace(s, val);
      return val;
    }
  };
  static void plus(Flow &a, const Flow &b) {
    for (int j = 0; j < 3; j++)
      a[j] += b[j];
  }
  Pay finish(State s, unsigned legal, int seat, U key, Cache &cache) const {
    Flow sum{};
    while (legal) {
      key = scramble(key + 131);
      State child = step(s, pick(legal, key));
      unsigned after = moves(child);
      plus(sum, transition(s, child, legal, after)[seat]);
      s = child;
      legal = after;
    }
    Pay p = cache.result(*this, s, seat);
    for (int j = 0; j < 3; j++)
      p[16 + j] += sum[j];
    return p;
  }
  Arr<float> labels(const std::vector<State> &states, int replies, int paths,
                    U seed) const {
    if (replies < 1 || paths < 1)
      throw std::invalid_argument(
          "reply and continuation counts must be positive");
    int count = states.size();
    Arr<float> dest({jobs, count, actions});
    auto out = dest.mutable_unchecked<3>();
    std::fill_n(dest.mutable_data(), dest.size(), 0.f);
#pragma omp parallel
    {
      Cache cache;
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < count; i++) {
        auto s = states[i];
        int seat = s[2];
        unsigned menu = moves(s);
        for (unsigned offered = menu; offered; offered &= offered - 1) {
          int a = first(offered);
          auto child = step(s, a);
          unsigned opp = moves(child);
          Flow firstpay = transition(s, child, menu, opp)[seat];
          Pay sum{};
          for (int k = 0; k < replies; k++) {
            U key = scramble(seed ^ Hash{}(s) ^ scramble(3 + k));
            Pay best{};
            if (!opp)
              best = cache.result(*this, child, seat);
            else {
              auto next = step(child, pick(opp, key));
              unsigned offered2 = moves(next);
              Flow replypay = transition(child, next, opp, offered2)[seat];
              if (!offered2)
                best = cache.result(*this, next, seat);
              else {
                best.fill(-10.f);
                for (unsigned z = offered2; z; z &= z - 1) {
                  int action = first(z);
                  auto leaf = step(next, action);
                  unsigned legal = moves(leaf);
                  Flow base = transition(next, leaf, offered2, legal)[seat];
                  Pay avg{};
                  if (!legal)
                    avg = cache.result(*this, leaf, seat);
                  else {
                    for (int h = 0; h < paths; h++) {
                      auto v = finish(leaf, legal, seat,
                                      scramble(key + 1983 + h), cache);
                      for (int j = 0; j < jobs; j++)
                        avg[j] += v[j];
                    }
                    for (auto &v : avg)
                      v /= paths;
                  }
                  for (int j = 0; j < 3; j++)
                    avg[16 + j] += base[j];
                  for (int j = 0; j < jobs; j++)
                    best[j] = std::max(best[j], avg[j]);
                }
              }
              for (int j = 0; j < 3; j++)
                best[16 + j] += replypay[j];
            }
            for (int j = 0; j < jobs; j++)
              sum[j] += best[j];
          }
          for (int j = 0; j < jobs; j++)
            out(j, i, a) =
                sum[j] / replies + (j >= 16 && j < 19 ? firstpay[j - 16] : 0.f);
        }
      }
    }
    return dest;
  }
  py::tuple exact_parts(const std::vector<State> &states) const {
    int size = states.size();
    Arr<float> rewards({jobs, size, 2});
    Arr<float> edges({size, actions, 2, 3});
    std::fill_n(rewards.mutable_data(), rewards.size(), 0.f);
    std::fill_n(edges.mutable_data(), edges.size(), 0.f);
    auto r = rewards.mutable_unchecked<3>();
    auto e = edges.mutable_unchecked<4>();
    for (int i = 0; i < size; i++) {
      State s = states[i];
      unsigned menu = moves(s);
      if (!menu) {
        for (int k = 0; k < 2; k++) {
          auto v = terminal(s, k);
          for (int j = 0; j < jobs; j++)
            r(j, i, k) = v[j];
        }
      } else
        for (unsigned z = menu; z; z &= z - 1) {
          int a = first(z);
          State c = step(s, a);
          auto f = transition(s, c, menu, moves(c));
          for (int k = 0; k < 2; k++)
            for (int j = 0; j < 3; j++)
              e(i, a, k, j) = f[k][j];
        }
    }
    return py::make_tuple(rewards, edges);
  }
  struct Layer {
    const float *w;
    int models, outputs, inputs;
  };
  std::vector<Layer> unpack(const std::vector<Arr<float>> &packed,
                            int models) const {
    int last = n + 1;
    std::vector<Layer> layers;
    for (auto &a : packed) {
      if (a.ndim() != 3 || (a.shape(0) != models && a.shape(0) != 1) ||
          a.shape(2) != last + 1 || a.shape(1) < 1 || a.shape(1) > 128)
        throw std::invalid_argument("incorrect deployed layer size");
      layers.push_back({a.data(), int(a.shape(0)), int(a.shape(1)), last});
      last = a.shape(1);
    }
    if (!layers.empty() && last != actions)
      throw std::invalid_argument("selector must score each action");
    return layers;
  }

  void encode(State s, float *x) const {
    for (int j = 0; j < n; j++)
      x[j] = bool(s[0] & bit(j)) - int(bool(s[1] & bit(j)));
    x[n] = 1 - 2 * int(s[2]);
  }
  static void propagate(const Layer &l, int model, const float *x, float *out,
                        bool final) {
    const float *weights =
        l.w + (l.models == 1 ? 0 : model * l.outputs * (l.inputs + 1));
    for (int o = 0; o < l.outputs; o++) {
      auto w = weights + o * (l.inputs + 1);
      float val = w[l.inputs];
#pragma omp simd reduction(+ : val)
      for (int j = 0; j < l.inputs; j++)
        val += w[j] * x[j];
      out[o] = final ? val : std::max(val, 0.f);
    }
  }

  static int best_move(unsigned offered, const float *values) {
    int a = first(offered);
    for (unsigned z = offered; z; z &= z - 1) {
      int j = first(z);
      if (values[j] > values[a])
        a = j;
    }
    return a;
  }

  // All direct readers for one representation share their hidden computation.
  Arr<int> direct_choices(const std::vector<Arr<float>> &packed, int count,
                          const std::vector<State> &boards) const {
    auto layers = unpack(packed, count);
    if (layers.empty() || layers.size() > 2 ||
        (layers.size() == 2 && layers.front().models != 1))
      throw std::invalid_argument(
          "expected a shared representation and an affine move readout");
    Arr<int> table({count, int(boards.size())});
    auto choices = table.mutable_unchecked<2>();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < int(boards.size()); i++) {
      float x[128], h[128], score[128];
      encode(boards[i], x);
      unsigned legal = moves(boards[i]);
      if (layers.size() == 2)
        propagate(layers.front(), 0, x, h, false);
      for (int p = 0; p < count; p++) {
        if (bits(legal) > 1) {
          propagate(layers.back(), p, layers.size() == 2 ? h : x, score, true);
          choices(p, i) = best_move(legal, score);
        } else
          choices(p, i) = legal ? first(legal) : 0;
      }
    }
    return table;
  }
  Arr<float> play(const std::vector<Arr<float>> &packed,
                  const std::vector<int> &target,
                  const std::vector<State> &roots,
                  const std::vector<int> &seats,
                  const std::vector<U> &keys) const {
    int models = target.size(), cases = roots.size();
    if (seats.size() != roots.size() || keys.size() != roots.size())
      throw std::invalid_argument("case lengths");
    for (int job : target)
      if (job < 0 || job >= jobs)
        throw std::invalid_argument("unknown scoring rule");
    for (int seat : seats)
      if (seat < 0 || seat > 1)
        throw std::invalid_argument("unknown seat");
    auto layers = unpack(packed, models);
    Arr<float> dest({models, cases, 3});
    auto res = dest.mutable_unchecked<3>();
#pragma omp parallel
    {
      Cache cache;
#pragma omp for schedule(dynamic, 1)
      for (int p = 0; p < models; p++)
        for (int i = 0; i < cases; i++) {
          State s = roots[i];
          int seat = seats[i], length = 0;
          Flow sum{};
          unsigned offered = moves(s);
          while (offered) {
            int a = first(offered);
            if (bits(offered) > 1 && s[2] != U(seat))
              a = pick(offered, keys[i] + 193 * length);
            else if (bits(offered) > 1 && layers.empty())
              a = pick(offered, scramble(keys[i] + 247) + 193 * length);
            else if (bits(offered) > 1) {
              float buf[2][128];
              encode(s, buf[0]);
              int k = 0;
              for (const auto &l : layers) {
                propagate(l, p, buf[k], buf[1 - k], &l == &layers.back());
                k = 1 - k;
              }
              a = best_move(offered, buf[k]);
            }
            State c = step(s, a);
            unsigned after = moves(c);
            if (target[p] >= 16 && target[p] < 19)
              plus(sum, transition(s, c, offered, after)[seat]);
            s = c;
            offered = after;
            length++;
          }
          Pay v = cache.result(*this, s, seat);
          int j = target[p];
          res(p, i, 0) = v[j] + (j >= 16 && j < 19 ? sum[j - 16] : 0.f);
          res(p, i, 1) = winner(s) * (1 - 2 * seat);
          res(p, i, 2) = length;
        }
    }
    return dest;
  }
};
} // namespace transfer
PYBIND11_MODULE(_ix_transfer, m) {
  using namespace transfer;
  py::class_<Simulator>(m, "Simulator")
      .def(py::init<int, const std::vector<double> &,
                    const std::vector<double> &, const std::vector<double> &,
                    const std::vector<double> &, const std::vector<double> &,
                    const std::array<U, 4> &, Arr<float>>())
      .def("collect", &Simulator::collect)
      .def("inputs", &Simulator::inputs)
      .def("labels", &Simulator::labels)
      .def("exact_parts", &Simulator::exact_parts)
      .def("play", &Simulator::play)
      .def("direct_choices", &Simulator::direct_choices)
      .def("initial", &Simulator::initial)
      .def("moves", &Simulator::moves)
      .def("step", &Simulator::step)
      .def("orbit", &Simulator::orbit)
      .def("threats", &Simulator::threats)
      .def("winner", &Simulator::winner);
}
