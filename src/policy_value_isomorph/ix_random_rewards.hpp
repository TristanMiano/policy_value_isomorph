// Independent board/seat prizes, with variance matched across payment timings.
#pragma once
#include "ix_transfer_game.hpp"

namespace transfer {
struct RandomRewards {
  const Game &game;
  std::array<U, 31> keys;
  using Values = std::array<float, 32>;
  struct Cache {};
  using Edge = std::array<float, 16>;
  static constexpr float discount = 0.8f;
  static constexpr float intermediate_weight = 0.6f;

  U board_key(State s, int seat) const {
    return scramble(s[0] ^ scramble(s[1] ^ 0x709ad150acb6248bULL) ^
                    scramble(0xbc2f4398d16942cdULL + 2 * s[2] + seat));
  }
  float prize(U board, int reward) const {
    return float(2 * noise(board ^ keys[reward - 1]) - 1);
  }
  Values terminal(State s, int seat, Cache &) const {
    Values v{};
    v[0] = game.winner(s) * (1 - 2 * seat);
    U key = board_key(s, seat);
    for (int j = 1; j < 32; j++)
      v[j] = prize(key, j);
    return v;
  }
  Edge edge(State, State child, unsigned, unsigned after, int seat) const {
    Edge pay{};
    if (after) {
      U key = board_key(child, seat);
      for (int j = 16; j < 32; j++)
        pay[j - 16] = intermediate_weight * prize(key, j);
    }
    return pay;
  }
  void prepend(Values &v, const Edge &pay, unsigned after) const {
    if (after)
      for (int j = 16; j < 32; j++)
        v[j] = pay[j - 16] + discount * v[j];
  }
  Values finish(State s, unsigned legal, int seat, U key, Cache &cache) const {
    Edge sum{};
    float weight = 1;
    while (legal) {
      key = scramble(key + 131);
      State child = game.step(s, game.pick(legal, key));
      unsigned after = game.moves(child);
      if (after) {
        auto pay = edge(s, child, legal, after, seat);
        for (int j = 0; j < 16; j++)
          sum[j] += weight * pay[j];
        weight *= discount;
      }
      s = child;
      legal = after;
    }
    Values v = terminal(s, seat, cache);
    for (int j = 16; j < 32; j++)
      v[j] = sum[j - 16] + weight * v[j];
    return v;
  }
};
} // namespace transfer
