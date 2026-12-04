// Batched conditional planning and complete-game evaluation for the Phase IX
// extension.
#include "ix_transfer_game.hpp"
#include "ix_random_rewards.hpp"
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
  struct StandardRewards {
    const Simulator &sim;
    using Values = Pay;
    using Cache = Simulator::Cache;
    Pay terminal(State s, int seat, Cache &c) const { return c.result(sim, s, seat); }
    Flow edge(State s, State child, unsigned menu, unsigned after, int seat) const {
      return sim.transition(s, child, menu, after)[seat];
    }
    void prepend(Pay &v, const Flow &pay, unsigned) const {
      for (int j = 0; j < 3; j++) v[16 + j] += pay[j];
    }
    Pay finish(State s, unsigned legal, int seat, U key, Cache &cache) const {
      return sim.finish(s, legal, seat, key, cache);
    }
  };
  template<class Reward>
  Arr<float> planned(const std::vector<State> &states, int replies, int paths,
                     U seed, const Reward &reward) const {
    using Values = typename Reward::Values;
    constexpr int count_jobs = std::tuple_size<Values>::value;
    if (replies < 1 || paths < 1)
      throw std::invalid_argument(
          "reply and continuation counts must be positive");
    int count = states.size();
    Arr<float> dest({count_jobs, count, actions});
    auto out = dest.mutable_unchecked<3>();
    std::fill_n(dest.mutable_data(), dest.size(), 0.f);
#pragma omp parallel
    {
      typename Reward::Cache cache;
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < count; i++) {
        auto s = states[i];
        int seat = s[2];
        unsigned menu = moves(s);
        for (unsigned offered = menu; offered; offered &= offered - 1) {
          int a = first(offered);
          auto child = step(s, a);
          unsigned opp = moves(child);
          auto firstpay = reward.edge(s, child, menu, opp, seat);
          Values sum{};
          for (int k = 0; k < replies; k++) {
            U key = scramble(seed ^ Hash{}(s) ^ scramble(3 + k));
            Values best{};
            if (!opp)
              best = reward.terminal(child, seat, cache);
            else {
              auto next = step(child, pick(opp, key));
              unsigned offered2 = moves(next);
              auto replypay = reward.edge(child, next, opp, offered2, seat);
              if (!offered2)
                best = reward.terminal(next, seat, cache);
              else {
                best.fill(-10.f);
                for (unsigned z = offered2; z; z &= z - 1) {
                  int action = first(z);
                  auto leaf = step(next, action);
                  unsigned legal = moves(leaf);
                  auto base = reward.edge(next, leaf, offered2, legal, seat);
                  Values avg{};
                  if (!legal)
                    avg = reward.terminal(leaf, seat, cache);
                  else {
                    for (int h = 0; h < paths; h++) {
                      auto v = reward.finish(leaf, legal, seat,
                                             scramble(key + 1983 + h), cache);
                      for (int j = 0; j < count_jobs; j++)
                        avg[j] += v[j];
                    }
                    for (auto &v : avg)
                      v /= paths;
                  }
                  reward.prepend(avg, base, legal);
                  for (int j = 0; j < count_jobs; j++)
                    best[j] = std::max(best[j], avg[j]);
                }
              }
              reward.prepend(best, replypay, offered2);
            }
            for (int j = 0; j < count_jobs; j++)
              sum[j] += best[j];
          }
          for (auto &v : sum) v /= replies;
          reward.prepend(sum, firstpay, opp);
          for (int j = 0; j < count_jobs; j++) out(j, i, a) = sum[j];
        }
      }
    }
    return dest;
  }
  Arr<float> labels(const std::vector<State> &states, int replies, int paths, U seed) const {
    return planned(states, replies, paths, seed, StandardRewards{*this});
  }
  Arr<float> random_labels(const std::vector<State> &states, int replies, int paths, U seed,
                           const std::array<U, 31> &keys) const {
    return planned(states, replies, paths, seed, RandomRewards{*this, keys});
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

  // Reuse the same floating-point sums for simulated play and enumerated move
  // tables. Factoring a dot product differently can reorder nearly tied moves.
  int select_move(const std::vector<Layer> &layers, int model, State s,
                  unsigned offered) const {
    int a = first(offered);
    float buf[2][128];
    for (int j = 0; j < n; j++)
      buf[0][j] = bool(s[0] & bit(j)) - int(bool(s[1] & bit(j)));
    buf[0][n] = 1 - 2 * int(s[2]);
    int k = 0;
    for (auto &l : layers) {
      const float *weights =
          l.w + (l.models == 1 ? 0 : model * l.outputs * (l.inputs + 1));
      for (int o = 0; o < l.outputs; o++) {
        auto w = weights + o * (l.inputs + 1);
        float val = w[l.inputs];
#pragma omp simd reduction(+ : val)
        for (int j = 0; j < l.inputs; j++)
          val += w[j] * buf[k][j];
        buf[1 - k][o] = (&l == &layers.back()) ? val : std::max(val, 0.f);
      }
      k = 1 - k;
    }
    for (unsigned z = offered; z; z &= z - 1) {
      int j = first(z);
      if (buf[k][j] > buf[k][a])
        a = j;
    }
    return a;
  }

  Arr<int> direct_choices(const std::vector<Arr<float>> &packed, int count,
                          const std::vector<State> &boards) const {
    auto layers = unpack(packed, count);
    if (layers.empty())
      throw std::invalid_argument(
          "a deterministic move table requires fitted weights");
    Arr<int> table({count, int(boards.size())});
    auto choices = table.mutable_unchecked<2>();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < int(boards.size()); i++) {
      unsigned legal = moves(boards[i]);
      for (int p = 0; p < count; p++)
        choices(p, i) = bits(legal) > 1
                            ? select_move(layers, p, boards[i], legal)
                            : (legal ? first(legal) : 0);
    }
    return table;
  }
  Arr<float> play(const std::vector<Arr<float>> &packed,
                  const std::vector<int> &target,
                  const std::vector<State> &roots,
                  const std::vector<int> &seats,
                  const std::vector<U> &keys,
                  const std::vector<U> &random_keys = {}) const {
    int models = target.size(), cases = roots.size();
    if (seats.size() != roots.size() || keys.size() != roots.size())
      throw std::invalid_argument("case lengths");
    RandomRewards random{*this, {}};
    if (!random_keys.empty() && random_keys.size() != random.keys.size())
      throw std::invalid_argument("expected 31 random reward keys");
    std::copy(random_keys.begin(), random_keys.end(), random.keys.begin());
    for (int job : target)
      if (job < 0 || job >= (random_keys.empty() ? jobs : 32))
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
          float running = 0, weight = 1;
          const int j = target[p];
          unsigned offered = moves(s);
          while (offered) {
            int a = first(offered);
            if (bits(offered) > 1 && s[2] != U(seat))
              a = pick(offered, keys[i] + 193 * length);
            else if (bits(offered) > 1 && layers.empty())
              a = pick(offered, scramble(keys[i] + 247) + 193 * length);
            else if (bits(offered) > 1)
              a = select_move(layers, p, s, offered);
            State c = step(s, a);
            unsigned after = moves(c);
            if (!random_keys.empty() && j >= 16 && after) {
              running += weight * RandomRewards::intermediate_weight * random.prize(random.board_key(c, seat), j);
              weight *= RandomRewards::discount;
            } else if (random_keys.empty() && j >= 16 && j < 19)
              plus(sum, transition(s, c, offered, after)[seat]);
            s = c;
            offered = after;
            length++;
          }
          res(p, i, 1) = winner(s) * (1 - 2 * seat);
          if (random_keys.empty()) {
            Pay v = cache.result(*this, s, seat);
            res(p, i, 0) = v[j] + (j >= 16 && j < 19 ? sum[j - 16] : 0.f);
          } else {
            res(p, i, 0) = j == 0 ? res(p, i, 1) : running + weight * random.prize(random.board_key(s, seat), j);
          }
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
      .def("random_labels", &Simulator::random_labels)
      .def("exact_parts", &Simulator::exact_parts)
      .def("play", &Simulator::play, py::arg("packed"), py::arg("target"),
           py::arg("roots"), py::arg("seats"), py::arg("keys"),
           py::arg("random_keys") = std::vector<U>{})
      .def("direct_choices", &Simulator::direct_choices)
      .def("initial", &Simulator::initial)
      .def("moves", &Simulator::moves)
      .def("step", &Simulator::step)
      .def("orbit", &Simulator::orbit)
      .def("threats", &Simulator::threats)
      .def("winner", &Simulator::winner);
}
