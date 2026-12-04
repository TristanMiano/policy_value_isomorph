// Game adapter and terminal/transition prizes for the Phase IX cross-game
// study.
#pragma once
#include "phase_v_rules.hpp"
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace transfer {
constexpr int jobs = 44;
using Pay = std::array<float, jobs>;
using Flow = std::array<float, 3>;
struct Game : Rules {
  int id, rows, cols, n, horizon, line;
  U boardmask = 0, corners = 0;
  std::vector<U> lines, neighbors, rows_mask, cols_mask;
  std::vector<int> positions;
  std::vector<double> mix, spatial, pattern, connected, opposite;
  std::vector<float> tic_table;
  std::array<U, 4> keys{};
  Game(int game)
      : Rules(game == 2), id(game), rows(game == 0   ? 3
                                         : game == 1 ? 6
                                                     : 4),
        cols(game == 0   ? 3
             : game == 1 ? 7
                         : 4),
        n(rows * cols), horizon(game == 2 ? 24 : n), line(game == 0 ? 3 : 4) {
    actions = game == 0 ? 9 : game == 1 ? 7 : 17;
    for (int r = 0; r < rows; r++)
      for (int c = 0; c < cols; c++) {
        int p = game == 1 ? 7 * c + rows - 1 - r : r * cols + c;
        positions.push_back(p);
        boardmask |= 1ULL << p;
        if ((r == 0 || r == rows - 1) && (c == 0 || c == cols - 1))
          corners |= 1ULL << p;
      }
    rows_mask.resize(rows);
    cols_mask.resize(cols);
    for (int i = 0; i < n; i++) {
      int r = i / cols, c = i % cols;
      U near = 0;
      rows_mask[r] |= bit(i);
      cols_mask[c] |= bit(i);
      for (auto [dr, dc] : std::array<std::pair<int, int>, 4>{
               {{0, 1}, {1, 0}, {0, -1}, {-1, 0}}})
        if (inside(r + dr, c + dc))
          near |= bit((r + dr) * cols + c + dc);
      neighbors.push_back(near);
      for (auto [dr, dc] : std::array<std::pair<int, int>, 4>{
               {{0, 1}, {1, 0}, {1, 1}, {1, -1}}}) {
        if (!inside(r + (line - 1) * dr, c + (line - 1) * dc))
          continue;
        U m = 0;
        for (int t = 0; t < line; t++)
          m |= bit((r + t * dr) * cols + c + t * dc);
        lines.push_back(m);
      }
    }
  }
  bool inside(int r, int c) const {
    return r >= 0 && r < rows && c >= 0 && c < cols;
  }
  U bit(int i) const { return 1ULL << positions[i]; }
  State initial() const { return id == 0 ? State{0, 0, 0} : start(); }
  bool ticwin(U x) const {
    for (U m : lines)
      if ((m & x) == m)
        return true;
    return false;
  }
  unsigned moves(State s) const {
    if (id != 0)
      return Rules::legal(s);
    return ticwin(s[1 - s[2]]) ? 0u : unsigned(511u & ~(s[0] | s[1]));
  }
  State step(State s, int a) const {
    if (id != 0)
      return Rules::next(s, a);
    s[s[2]] |= 1ULL << a;
    s[2] ^= 1;
    return s;
  }
  int winner(State s) const {
    return id == 0 ? int(ticwin(s[0])) - int(ticwin(s[1])) : outcome(s);
  }
  U orbit(State s) const {
    if (id != 0)
      return canonical(s);
    State smallest = s;
    for (int t = 1; t < 8; t++) {
      State v{0, 0, s[2]};
      for (int i = 0; i < 9; i++) {
        int r = i / 3, c = i % 3;
        if (t >= 4)
          c = 2 - c;
        for (int k = 0; k < t % 4; k++) {
          int tmp = r;
          r = c;
          c = 2 - tmp;
        }
        for (int seat = 0; seat < 2; seat++)
          if (s[seat] & bit(i))
            v[seat] |= 1ULL << (3 * r + c);
      }
      smallest = std::min(v, smallest);
    }
    return Hash{}(smallest);
  }
  static int pick(unsigned mask, U key) {
    int k = int((uint64_t(uint32_t(scramble(key))) * bits(mask)) >> 32);
    while (k--)
      mask &= mask - 1;
    return first(mask);
  }
  U threats(State s, int side) const {
    U x = s[side], empty = boardmask & ~(s[0] | s[1]);
    if (id == 2)
      return placements(x, s[1 - side]) & corners;
    if (id == 1) {
      U slots = ((s[0] | s[1]) + 0x40810204081ULL) & empty;
      U result = 0;
      for (int d : {1, 6, 7, 8}) {
        U left = x << d, right = x >> d;
        result |= (left & (x << (2 * d)) & ((x << (3 * d)) | right));
        result |= (right & (x >> (2 * d)) & ((x >> (3 * d)) | left));
      }
      return result & slots;
    }
    U res = 0;
    for (U l : lines)
      if (bits(x & l) == 2 && !(s[1 - side] & l))
        res |= l & empty;
    return res;
  }
  // Each entry is the incremental score to each focal seat on one move.
  std::array<Flow, 2> transition(State s, State child, unsigned legal,
                                 unsigned next_menu) const {
    std::array<Flow, 2> out{};
    int side = s[2], opp = 1 - side;
    float scale = 1.f / horizon;
    if (2 * bits(s[0] | s[1]) >= n)
      out[side][1] = scale *
                     bits(legal & ((1u << (id == 2 ? 16 : actions)) - 1)) /
                     (id == 2 ? 16 : actions);
    if (!next_menu)
      return out;
    U before = threats(s, side), after = threats(child, side);
    if (bits(before) < 2 && bits(after) >= 2) {
      out[side][0] = scale;
      out[opp][0] = -scale;
    }
    double enabled = 0;
    if (id == 1) {
      U placed = child[side] ^ s[side];
      enabled = bool((placed << 1) & boardmask & ~(child[0] | child[1]));
    } else if (id == 2)
      enabled = bits(placements(child[side], child[opp]) &
                     ~placements(s[side], s[opp])) /
                16.;
    else
      enabled = bits(after & ~before) / 9.;
    out[side][2] = enabled * scale;
    out[opp][2] = -out[side][2];
    return out;
  }
  int tic_code(State s) const {
    int key = 0;
    for (int i = 8; i >= 0; i--)
      key = 3 * key + int(bool(s[0] & bit(i))) + 2 * int(bool(s[1] & bit(i)));
    return key;
  }
  Pay terminal(State s, int side) const {
    Pay v{};
    U own = s[side], enemy = s[1 - side], empty = boardmask & ~(own | enemy);
    int occupied = bits(own | enemy), win = winner(s) * (1 - 2 * side);
    int earliest = id == 0 ? 5 : id == 1 ? 7 : 4;
    float duration = (2.f * occupied - n - earliest) / (n - earliest);
    v[0] = win;
    v[1] = -win;
    v[2] = win == 0;
    v[3] = -v[2];
    v[4] = duration;
    v[5] = -duration;
    auto diff = [&](U m) { return bits(own & m) - bits(enemy & m); };
    v[7] = diff(corners) / 4.f;
    int center = 0, ncenter = 0, hp = 0, vp = 0, edges = 0, front = 0,
        isolated = 0, diagonal = 0, ndiag = 0;
    int weighted = 0, borderpairs = 0, nbp = 0, outer = 0, nouter = 0, top = 0,
        low = 0;
    double space[2]{}, oppair[2]{}, openn[2]{};
    std::array<int, 2> represented_rows{}, represented_cols{};
    for (U m : rows_mask) {
      represented_rows[0] += bool(own & m);
      represented_rows[1] += bool(enemy & m);
    }
    for (U m : cols_mask) {
      represented_cols[0] += bool(own & m);
      represented_cols[1] += bool(enemy & m);
    }
    for (int i = 0; i < n; i++) {
      int r = i / cols, c = i % cols, sign = diff(bit(i));
      U near = neighbors[i];
      auto central = [](int p, int size) {
        return std::abs(2 * p - size + 1) <= 1;
      };
      if (central(r, rows) && central(c, cols)) {
        center += sign;
        ncenter++;
      }
      bool edge = r == 0 || r == rows - 1 || c == 0 || c == cols - 1;
      if (edge) {
        outer += sign;
        nouter++;
      }
      if (r == 0)
        top += sign;
      if (r == rows - 1)
        low += sign;
      if (c == r || c == cols - 1 - r) {
        diagonal += sign;
        ndiag++;
      }
      weighted += (i + 1) * sign;
      if (sign != 0) {
        front += sign * bool(near & empty);
        isolated += sign * !(near & (sign > 0 ? own : enemy));
      }
      for (int j : {c + 1 < cols ? i + 1 : -1, r + 1 < rows ? i + cols : -1}) {
        if (j < 0)
          continue;
        edges++;
        int match = sign != 0 && diff(bit(j)) == sign ? sign : 0;
        if (j == i + 1)
          hp += match;
        else
          vp += match;
        int rj = j / cols, cj = j % cols;
        if (edge && (rj == 0 || rj == rows - 1 || cj == 0 || cj == cols - 1)) {
          borderpairs += match;
          nbp++;
        }
      }
      if (id != 0)
        for (int j = 0; j < 2; j++) {
          space[j] += spatial[j * n + i] * sign;
          if (i < n / 2 && sign && diff(bit(n - 1 - i)) == sign)
            oppair[j] += opposite[j * (n / 2) + i] * sign;
        }
    }
    int pairs = 0, bests[2]{}, line_mass = 0;
    for (int l = 0; l < int(lines.size()); l++) {
      U m = lines[l];
      int a = bits(own & m), b = bits(enemy & m);
      int z = int(a == line - 1 && !b) - int(b == line - 1 && !a);
      pairs += z;
      bests[0] = std::max(bests[0], b ? 0 : a);
      bests[1] = std::max(bests[1], a ? 0 : b);
      line_mass += (b ? 0 : a * a) - (a ? 0 : b * b);
      if (id != 0)
        for (int j = 0; j < 2; j++)
          openn[j] += z * pattern[j * lines.size() + l];
    }
    v[6] = float(center) / ncenter;
    v[8] = 2.f * weighted / (n * (n + 1));
    v[9] = float(pairs) / lines.size();
    v[10] = float(hp + vp) / edges;
    v[19] = float(outer) / nouter;
    v[20] = float(diagonal) / ndiag;
    v[21] = float(borderpairs) / nbp;
    v[22] = float(bests[0] - bests[1]) / line;
    v[23] = float(line_mass) / (lines.size() * line * line);
    v[24] = float(front) / n;
    v[25] = float(isolated) / n;
    v[26] = float(hp) / (rows * (cols - 1));
    v[27] = float(vp) / ((rows - 1) * cols);
    v[28] = float(represented_rows[0] - represented_rows[1]) / rows;
    v[29] = float(represented_cols[0] - represented_cols[1]) / cols;
    v[30] = float(top) / cols;
    v[31] = float(low) / cols;
    if (id == 0) {
      const float *exact = tic_table.data() + (tic_code(s) * 2 + side) * 28;
      std::copy(exact, exact + 16, v.begin());
      std::copy(exact + 16, exact + 28, v.begin() + 32);
      return v;
    }
    float base[8] = {v[0], v[2], v[4], v[6], v[7], v[8], v[9], v[10]};
    for (int j = 0; j < 5; j++) {
      double val = 0;
      for (int k = 0; k < 8; k++)
        val += base[k] * mix[j * 8 + k];
      v[j < 3 ? 11 + j : 36 + j - 3] = val;
    }
    U key = Hash{}(s) ^ scramble(side + 100);
    for (int j = 0; j < 4; j++)
      v[j < 2 ? 14 + j : 38 + j - 2] = 2 * noise(key ^ keys[j]) - 1;
    for (int j = 0; j < 2; j++) {
      v[32 + j] = space[j];
      v[34 + j] = openn[j];
      v[42 + j] = oppair[j];
      double biggest[2]{};
      for (int k = 0; k < 2; k++) {
        U left = s[k ? 1 - side : side];
        while (left) {
          U group = left & -left, fringe = group;
          left ^= group;
          while (fringe) {
            U near = 0;
            if (id == 1) {
              near =
                  (fringe << 7) | (fringe >> 7) | (fringe << 1) | (fringe >> 1);
            } else {
              for (int i = 0; i < n; i++)
                if (bit(i) & fringe)
                  near |= neighbors[i];
            }
            fringe = near & left;
            left ^= fringe;
            group |= fringe;
          }
          double mass = 0;
          while (group) {
            int p = first(group);
            group &= group - 1;
            int i = id == 1 ? (rows - 1 - p % 7) * cols + p / 7 : p;
            mass += connected[j * n + i];
          }
          biggest[k] = std::max(biggest[k], mass);
        }
      }
      v[40 + j] = biggest[0] - biggest[1];
    }
    return v;
  }
};
} // namespace transfer
