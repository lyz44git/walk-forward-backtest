// Part 8 (design/market_making_plan.md): replay NASDAQ ITCH 5.0 and simulate a small resting order at the back of the queue.
//
//   gzip -dc S120825-v50.txt.gz | mm_sim --symbols SPY,QQQ --out tmp/mm/2025-12-08
//
// The simulated orders do not affect the replayed market. Each scenario is one combination of latency, hidden-liquidity
// bound and quoting rule, and all scenarios run in the same pass. Writes, under the --out prefix:
//   _blocks.csv    per scenario, symbol and half-hour: share-weighted sums of half-spread earned, move against the order and
//                  realized half-spread at 1 s, 10 s, 1 min and 5 min, for simulated fills and for market executions
//   _strategy.csv  per scenario and symbol: fills, quoting time, position, cash and fees
//   _equity.csv    per scenario, symbol and half-hour: mark-to-mid result at the end of the half-hour, before fees
//   _fills.csv     every fill and closing trade of every scenario, for the independent ledger
//   _checks.csv    message counts and integrity checks
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr std::int64_t NS = 1000000000LL;
constexpr std::int64_t OPEN = 34200 * NS;              // 9:30:00 Eastern
constexpr std::int64_t CLOSE = 57600 * NS;             // 16:00:00
constexpr std::int64_t WINDOW_START = OPEN + 300 * NS; // 9:35:00
constexpr std::int64_t WINDOW_END = CLOSE - 300 * NS;  // 15:55:00
constexpr std::int64_t BLOCK = 1800 * NS;
constexpr int BLOCKS = 13;
constexpr int ORDER_SIZE = 100;
constexpr int POSITION_LIMIT = 500;
constexpr std::uint32_t TICK = 100;                    // one cent, in units of 1e-4 dollars
constexpr std::array<std::int64_t, 4> HORIZONS = {1 * NS, 10 * NS, 60 * NS, 300 * NS};

std::uint64_t be(const unsigned char* p, int n) {
  std::uint64_t v = 0;
  for (int i = 0; i < n; ++i) v = (v << 8) | p[i];
  return v;
}

int expected_length(char type) {
  switch (type) {
    case 'S': return 12;
    case 'R': return 39;
    case 'A': return 36;
    case 'F': return 40;
    case 'E': return 31;
    case 'C': return 36;
    case 'X': return 23;
    case 'D': return 19;
    case 'U': return 35;
    case 'P': return 44;
    default: return -1;
  }
}

struct Order {
  int sym;
  char side;
  std::uint32_t price;
  std::uint32_t shares;
  std::uint64_t seq;
};

struct Config {
  const char* name;
  std::int64_t latency;
  bool lenient;
  bool shade;
};

const std::array<Config, 7> SCENARIOS = {{{"base", 1000000, false, false},
                                          {"lenient", 1000000, true, false},
                                          {"latency_0", 0, false, false},
                                          {"latency_0_lenient", 0, true, false},
                                          {"latency_10ms", 10000000, false, false},
                                          {"latency_10ms_lenient", 10000000, true, false},
                                          {"shaded", 1000000, false, true}}};

struct Quote {
  bool live = false, pending = false, cancel_only = false;
  std::uint32_t price = 0, target = 0;
  int remaining = 0;
  std::uint64_t seq = 0;
  std::int64_t rest_ts = 0, due = 0;
};

struct Strategy {
  Quote bid, ask;
  int position = 0;
  std::int64_t cash = 0, traded_value = 0;           // units of 1e-4 dollars
  std::int64_t fills = 0, fill_shares = 0, close_shares = 0, quotes = 0, rejected = 0, ttf_n = 0;
  double ttf_s = 0, bid_s = 0, ask_s = 0, abs_position_s = 0;
  std::int64_t last = WINDOW_START;
  bool closed = false;
  int block = -1;
  std::array<double, BLOCKS> equity;
  Strategy() { equity.fill(NAN); }
};

struct Agg {
  double w = 0, earned = 0;
  std::array<double, 4> wh{}, move{}, realized{};
};

struct Exec {
  std::int64_t ts;
  double mid;
  std::uint32_t price, shares;
  std::int16_t sym, scenario;                         // scenario -1: a market execution
  std::int8_t d;
};

struct Mark {
  std::int64_t ts;
  double mid;
};

struct Book {
  std::string name;
  std::map<std::uint32_t, std::int64_t> bids, asks;
  std::vector<Mark> marks;
  std::uint32_t last_bid = 0, last_ask = 0;          // the last valid quotes
  bool valid() const { return !bids.empty() && !asks.empty() && bids.rbegin()->first < asks.begin()->first; }
  std::uint32_t bid() const { return bids.empty() ? 0 : bids.rbegin()->first; }
  std::uint32_t ask() const { return asks.empty() ? 0 : asks.begin()->first; }
  double mid() const { return valid() ? (static_cast<double>(bid()) + ask()) / 2e4 : NAN; }
  void mark(std::int64_t ts) {
    const double m = mid();
    if (valid()) { last_bid = bid(); last_ask = ask(); }
    if (marks.empty() || !(marks.back().mid == m || (std::isnan(marks.back().mid) && std::isnan(m)))) {
      if (!marks.empty() && marks.back().ts == ts) marks.back().mid = m; else marks.push_back({ts, m});
    }
  }
  double mid_at(std::int64_t ts) const {
    auto it = std::upper_bound(marks.begin(), marks.end(), ts, [](std::int64_t t, const Mark& x) { return t < x.ts; });
    return it == marks.begin() ? NAN : std::prev(it)->mid;
  }
};

struct Counts {
  std::array<std::int64_t, 256> by_type{};
  std::int64_t bad_length = 0, unknown_ref = 0, negative_level = 0, over_limit = 0;
};

void change(std::map<std::uint32_t, std::int64_t>& side, std::uint32_t price, std::int64_t delta, Counts& c) {
  auto it = side.find(price);
  const std::int64_t now = (it == side.end() ? 0 : it->second) + delta;
  if (now < 0) ++c.negative_level;
  if (now <= 0) {
    if (it != side.end()) side.erase(it);
  } else if (it == side.end()) {
    side.emplace(price, now);
  } else {
    it->second = now;
  }
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char ch : s) {
    if (ch == ',') { if (!cur.empty()) out.push_back(cur); cur.clear(); } else { cur += ch; }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

int block_of(std::int64_t ts) { return std::clamp(static_cast<int>((ts - OPEN) / BLOCK), 0, BLOCKS - 1); }

class Simulator {
 public:
  Simulator(std::vector<Book>& books, std::FILE* fills, Counts& counts)
      : books_(books), fills_(fills), c_(counts), state_(SCENARIOS.size(), std::vector<Strategy>(books.size())) {}

  std::uint64_t next_seq() { return ++seq_; }
  std::vector<Exec>& execs() { return execs_; }
  const std::vector<std::vector<Strategy>>& state() const { return state_; }

  // Before a message of `sym` changes the book: bring every scenario up to `ts`.
  void before(int sym, std::int64_t ts) {
    if (ts < WINDOW_START) return;
    Book& book = books_[sym];
    for (std::size_t k = 0; k < SCENARIOS.size(); ++k) {
      Strategy& s = state_[k][sym];
      if (s.closed) continue;
      const std::int64_t until = std::min(ts, WINDOW_END);
      accrue(s, until);
      roll_block(s, book, until);
      if (s.bid.pending && s.bid.due <= ts) arrive(k, sym, s, s.bid, true);
      if (s.ask.pending && s.ask.due <= ts) arrive(k, sym, s, s.ask, false);
      if (ts >= WINDOW_END) close(k, sym, s, WINDOW_END);
    }
  }

  // A displayed order of `side` at `price` with priority `seq` was executed for `shares`.
  void displayed_execution(int sym, std::int64_t ts, char side, std::uint32_t price, std::uint64_t seq, std::uint32_t shares) {
    if (ts < WINDOW_START || ts >= WINDOW_END) return;
    Book& book = books_[sym];
    const double mid = book.mid();
    const bool at_best = side == 'B' ? price == book.bid() : price == book.ask();
    if (at_best) {
      execs_.push_back({ts, mid, price, shares, static_cast<std::int16_t>(sym), -1, static_cast<std::int8_t>(side == 'B' ? 1 : -1)});
    }
    for (std::size_t k = 0; k < SCENARIOS.size(); ++k) {
      Strategy& s = state_[k][sym];
      if (s.closed) continue;
      Quote& q = side == 'B' ? s.bid : s.ask;
      if (!q.live) continue;
      const bool behind = price == q.price && seq > q.seq;
      const bool worse = side == 'B' ? price < q.price : price > q.price;
      if (behind || worse) fill(k, sym, s, q, side == 'B', shares, ts, mid);
    }
  }

  void hidden_execution(int sym, std::int64_t ts, std::uint32_t price, std::uint32_t shares) {
    if (ts < WINDOW_START || ts >= WINDOW_END) return;
    const double mid = books_[sym].mid();
    for (std::size_t k = 0; k < SCENARIOS.size(); ++k) {
      if (!SCENARIOS[k].lenient) continue;
      Strategy& s = state_[k][sym];
      if (s.closed) continue;
      if (s.bid.live && s.bid.price == price) fill(k, sym, s, s.bid, true, shares, ts, mid);
      else if (s.ask.live && s.ask.price == price) fill(k, sym, s, s.ask, false, shares, ts, mid);
    }
  }

  // After a message changed the book: decide what to send.
  void after(int sym, std::int64_t ts) {
    if (ts < WINDOW_START || ts >= WINDOW_END) return;
    Book& book = books_[sym];
    if (!book.valid()) return;
    for (std::size_t k = 0; k < SCENARIOS.size(); ++k) {
      Strategy& s = state_[k][sym];
      if (s.closed) continue;
      decide(k, s, s.bid, true, book.bid(), ts);
      decide(k, s, s.ask, false, book.ask(), ts);
      if (SCENARIOS[k].latency == 0) {
        if (s.bid.pending) arrive(k, sym, s, s.bid, true);
        if (s.ask.pending) arrive(k, sym, s, s.ask, false);
      }
    }
  }

  void finish() {
    for (std::size_t k = 0; k < SCENARIOS.size(); ++k) {
      for (std::size_t sym = 0; sym < books_.size(); ++sym) {
        Strategy& s = state_[k][sym];
        if (s.closed) continue;
        accrue(s, WINDOW_END);
        roll_block(s, books_[sym], WINDOW_END);
        close(k, static_cast<int>(sym), s, WINDOW_END);
      }
    }
  }

 private:
  static bool allowed(const Strategy& s, bool is_bid) {
    return is_bid ? s.position + ORDER_SIZE <= POSITION_LIMIT : s.position - ORDER_SIZE >= -POSITION_LIMIT;
  }

  void accrue(Strategy& s, std::int64_t t) {
    if (t <= s.last) return;
    const double dt = static_cast<double>(t - s.last) / NS;
    s.abs_position_s += std::abs(s.position) * dt;
    if (s.bid.live) s.bid_s += dt;
    if (s.ask.live) s.ask_s += dt;
    s.last = t;
  }

  void roll_block(Strategy& s, const Book& book, std::int64_t t) {
    const int now = block_of(t == WINDOW_END ? WINDOW_END - 1 : t);
    if (s.block < 0) s.block = now;
    if (now != s.block) {
      const double m = book.last_bid ? (static_cast<double>(book.last_bid) + book.last_ask) / 2e4 : 0.0;
      const double value = s.cash / 1e4 + s.position * m;
      for (int b = s.block; b < now; ++b) s.equity[b] = value;
      s.block = now;
    }
  }

  void decide(std::size_t k, Strategy& s, Quote& q, bool is_bid, std::uint32_t best, std::int64_t ts) {
    if (q.pending) return;
    const bool ok = allowed(s, is_bid);
    const bool adds = is_bid ? s.position > 0 : s.position < 0;
    std::uint32_t target = best;
    if (SCENARIOS[k].shade && adds) target = is_bid ? (best > TICK ? best - TICK : best) : best + TICK;
    if (q.live) {
      if (!ok) schedule(k, q, ts, 0, true);
      else if (q.price != target) schedule(k, q, ts, target, false);
    } else if (ok) {
      schedule(k, q, ts, target, false);
    }
  }

  static void schedule(std::size_t k, Quote& q, std::int64_t ts, std::uint32_t target, bool cancel_only) {
    q.pending = true;
    q.cancel_only = cancel_only;
    q.target = target;
    q.due = ts + SCENARIOS[k].latency;
  }

  void arrive(std::size_t, int sym, Strategy& s, Quote& q, bool is_bid) {
    q.pending = false;
    q.live = false;
    if (q.cancel_only || !allowed(s, is_bid)) return;
    const Book& book = books_[sym];
    const bool marketable = is_bid ? (!book.asks.empty() && q.target >= book.ask()) : (!book.bids.empty() && q.target <= book.bid());
    if (marketable) { ++s.rejected; return; }
    q.live = true;
    q.price = q.target;
    q.remaining = ORDER_SIZE;
    q.seq = next_seq();
    q.rest_ts = q.due;
    ++s.quotes;
  }

  void fill(std::size_t k, int sym, Strategy& s, Quote& q, bool is_bid, std::uint32_t shares, std::int64_t ts, double mid) {
    const int room = is_bid ? POSITION_LIMIT - s.position : POSITION_LIMIT + s.position;
    const int n = std::min({q.remaining, static_cast<int>(std::min<std::uint32_t>(shares, 1000000)), room});
    if (n <= 0) return;
    const std::int64_t value = static_cast<std::int64_t>(q.price) * n;
    s.cash += is_bid ? -value : value;
    s.position += is_bid ? n : -n;
    s.traded_value += value;
    ++s.fills;
    s.fill_shares += n;
    s.ttf_s += static_cast<double>(ts - q.rest_ts) / NS;
    ++s.ttf_n;
    if (std::abs(s.position) > POSITION_LIMIT) ++c_.over_limit;
    execs_.push_back({ts, mid, q.price, static_cast<std::uint32_t>(n), static_cast<std::int16_t>(sym),
                      static_cast<std::int16_t>(k), static_cast<std::int8_t>(is_bid ? 1 : -1)});
    std::fprintf(fills_, "%s,%s,%lld,F,%c,%u,%d\n", SCENARIOS[k].name, books_[sym].name.c_str(), static_cast<long long>(ts),
                 is_bid ? 'B' : 'S', q.price, n);
    q.remaining -= n;
    if (q.remaining == 0) q.live = false;
  }

  void close(std::size_t k, int sym, Strategy& s, std::int64_t ts) {
    Book& book = books_[sym];
    accrue(s, WINDOW_END);
    s.bid.live = s.ask.live = s.bid.pending = s.ask.pending = false;
    if (s.position != 0) {
      const bool sell = s.position > 0;
      const std::uint32_t price = sell ? book.last_bid : book.last_ask;
      const int n = std::abs(s.position);
      const std::int64_t value = static_cast<std::int64_t>(price) * n;
      s.cash += sell ? value : -value;
      s.traded_value += value;
      s.close_shares += n;
      std::fprintf(fills_, "%s,%s,%lld,C,%c,%u,%d\n", SCENARIOS[k].name, book.name.c_str(), static_cast<long long>(ts),
                   sell ? 'S' : 'B', price, n);
      s.position = 0;
    }
    const double value = s.cash / 1e4;
    for (int b = std::max(s.block, 0); b < BLOCKS; ++b) s.equity[b] = value;
    s.closed = true;
  }

  std::vector<Book>& books_;
  std::FILE* fills_;
  Counts& c_;
  std::vector<std::vector<Strategy>> state_;
  std::vector<Exec> execs_;
  std::uint64_t seq_ = 0;
};

void add_measures(Agg& a, const Exec& e, const Book& book) {
  if (!std::isfinite(e.mid)) return;
  const double weight = e.shares, price = e.price / 1e4;
  const double earned = e.d * (e.mid - price) / e.mid * 1e4;
  a.w += weight;
  a.earned += weight * earned;
  for (std::size_t h = 0; h < HORIZONS.size(); ++h) {
    const double later = book.mid_at(std::min(e.ts + HORIZONS[h], CLOSE));
    if (!std::isfinite(later)) continue;
    const double move = e.d * (e.mid - later) / e.mid * 1e4;
    a.wh[h] += weight;
    a.move[h] += weight * move;
    a.realized[h] += weight * (earned - move);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string symbols_arg, out;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--symbols")) symbols_arg = argv[i + 1];
    else if (!std::strcmp(argv[i], "--out")) out = argv[i + 1];
  }
  if (symbols_arg.empty() || out.empty()) {
    std::fprintf(stderr, "usage: mm_sim --symbols A,B,C --out prefix < decompressed.itch\n");
    return 2;
  }
  std::vector<Book> books;
  std::unordered_map<std::string, int> wanted;
  for (const auto& name : split(symbols_arg)) {
    wanted.emplace(name, static_cast<int>(books.size()));
    books.emplace_back();
    books.back().name = name;
  }
  std::vector<int> locate_to_sym(65536, -1);
  std::unordered_map<std::uint64_t, Order> orders;
  orders.reserve(1 << 22);
  Counts c;
  std::FILE* fills = std::fopen((out + "_fills.csv").c_str(), "w");
  if (!fills) { std::perror("fills file"); return 2; }
  std::fprintf(fills, "scenario,symbol,ts_ns,kind,side,price_e4,shares\n");
  Simulator sim(books, fills, c);
  static char buffer[1 << 22];
  std::setvbuf(stdin, buffer, _IOFBF, sizeof(buffer));
  unsigned char len_bytes[2], msg[65536];

  while (std::fread(len_bytes, 1, 2, stdin) == 2) {
    const int n = static_cast<int>(be(len_bytes, 2));
    if (n == 0 || std::fread(msg, 1, n, stdin) != static_cast<std::size_t>(n)) break;
    const char type = static_cast<char>(msg[0]);
    ++c.by_type[static_cast<unsigned char>(type)];
    const int want = expected_length(type);
    if (want < 0) continue;
    if (n != want) { ++c.bad_length; continue; }
    const int locate = static_cast<int>(be(msg + 1, 2));
    const std::int64_t ts = static_cast<std::int64_t>(be(msg + 5, 6));
    if (type == 'S') continue;
    if (type == 'R') {
      std::string name(reinterpret_cast<const char*>(msg + 11), 8);
      name.erase(name.find_last_not_of(' ') + 1);
      auto it = wanted.find(name);
      if (it != wanted.end()) locate_to_sym[locate] = it->second;
      continue;
    }
    const int sym = locate_to_sym[locate];
    if (sym < 0) continue;
    Book& book = books[sym];
    sim.before(sym, ts);

    switch (type) {
      case 'A':
      case 'F': {
        const std::uint64_t ref = be(msg + 11, 8);
        const char side = static_cast<char>(msg[19]);
        const auto shares = static_cast<std::uint32_t>(be(msg + 20, 4));
        const auto price = static_cast<std::uint32_t>(be(msg + 32, 4));
        orders[ref] = Order{sym, side, price, shares, sim.next_seq()};
        change(side == 'B' ? book.bids : book.asks, price, shares, c);
        break;
      }
      case 'E':
      case 'C': {
        auto it = orders.find(be(msg + 11, 8));
        const auto shares = static_cast<std::uint32_t>(be(msg + 19, 4));
        if (it == orders.end()) { ++c.unknown_ref; break; }
        Order& o = it->second;
        if (type == 'E' || msg[31] == 'Y') sim.displayed_execution(sym, ts, o.side, o.price, o.seq, shares);
        change(o.side == 'B' ? book.bids : book.asks, o.price, -static_cast<std::int64_t>(shares), c);
        if (shares >= o.shares) orders.erase(it); else o.shares -= shares;
        break;
      }
      case 'X': {
        auto it = orders.find(be(msg + 11, 8));
        const auto shares = static_cast<std::uint32_t>(be(msg + 19, 4));
        if (it == orders.end()) { ++c.unknown_ref; break; }
        Order& o = it->second;
        change(o.side == 'B' ? book.bids : book.asks, o.price, -static_cast<std::int64_t>(shares), c);
        if (shares >= o.shares) orders.erase(it); else o.shares -= shares;
        break;
      }
      case 'D': {
        auto it = orders.find(be(msg + 11, 8));
        if (it == orders.end()) { ++c.unknown_ref; break; }
        change(it->second.side == 'B' ? book.bids : book.asks, it->second.price,
               -static_cast<std::int64_t>(it->second.shares), c);
        orders.erase(it);
        break;
      }
      case 'U': {
        const std::uint64_t old_ref = be(msg + 11, 8), new_ref = be(msg + 19, 8);
        const auto shares = static_cast<std::uint32_t>(be(msg + 27, 4));
        const auto price = static_cast<std::uint32_t>(be(msg + 31, 4));
        auto it = orders.find(old_ref);
        if (it == orders.end()) { ++c.unknown_ref; break; }
        const Order old = it->second;
        auto& side = old.side == 'B' ? book.bids : book.asks;
        change(side, old.price, -static_cast<std::int64_t>(old.shares), c);
        orders.erase(it);
        orders[new_ref] = Order{sym, old.side, price, shares, sim.next_seq()};   // a replaced order loses its place
        change(side, price, shares, c);
        break;
      }
      case 'P':
        sim.hidden_execution(sym, ts, static_cast<std::uint32_t>(be(msg + 32, 4)), static_cast<std::uint32_t>(be(msg + 20, 4)));
        break;
      default:
        break;
    }
    if (ts >= OPEN && ts <= CLOSE) book.mark(ts); else if (book.valid()) { book.last_bid = book.bid(); book.last_ask = book.ask(); }
    sim.after(sym, ts);
  }
  sim.finish();
  std::fclose(fills);

  const std::size_t scenarios = SCENARIOS.size();
  std::vector<std::vector<std::array<Agg, BLOCKS>>> fill_agg(scenarios, std::vector<std::array<Agg, BLOCKS>>(books.size()));
  std::vector<std::array<Agg, BLOCKS>> market(books.size());
  for (const Exec& e : sim.execs()) {
    Agg& a = e.scenario < 0 ? market[e.sym][block_of(e.ts)] : fill_agg[e.scenario][e.sym][block_of(e.ts)];
    add_measures(a, e, books[e.sym]);
  }
  std::FILE* blocks = std::fopen((out + "_blocks.csv").c_str(), "w");
  std::FILE* strategy = std::fopen((out + "_strategy.csv").c_str(), "w");
  std::FILE* equity = std::fopen((out + "_equity.csv").c_str(), "w");
  std::FILE* checks = std::fopen((out + "_checks.csv").c_str(), "w");
  if (!blocks || !strategy || !equity || !checks) { std::perror("output"); return 2; }
  std::fprintf(blocks, "scenario,symbol,block,shares,earned");
  for (const char* h : {"1s", "10s", "60s", "300s"}) std::fprintf(blocks, ",w_%s,move_%s,realized_%s", h, h, h);
  std::fprintf(blocks, "\n");
  auto write_block = [&](const char* name, const std::string& symbol, int b, const Agg& a) {
    if (a.w <= 0) return;
    std::fprintf(blocks, "%s,%s,%d,%.0f,%.8f", name, symbol.c_str(), b, a.w, a.earned);
    for (std::size_t h = 0; h < 4; ++h) std::fprintf(blocks, ",%.0f,%.8f,%.8f", a.wh[h], a.move[h], a.realized[h]);
    std::fprintf(blocks, "\n");
  };
  std::fprintf(strategy, "scenario,symbol,fills,fill_shares,close_shares,quotes,rejected,bid_seconds,ask_seconds,"
                         "abs_position_share_seconds,time_to_fill_seconds,time_to_fill_n,cash_e4,traded_value_e4,final_position\n");
  std::fprintf(equity, "scenario,symbol,block,equity\n");
  for (std::size_t sym = 0; sym < books.size(); ++sym) {
    for (int b = 0; b < BLOCKS; ++b) write_block("market", books[sym].name, b, market[sym][b]);
    for (std::size_t k = 0; k < scenarios; ++k) {
      const Strategy& s = sim.state()[k][sym];
      for (int b = 0; b < BLOCKS; ++b) {
        write_block(SCENARIOS[k].name, books[sym].name, b, fill_agg[k][sym][b]);
        std::fprintf(equity, "%s,%s,%d,%.6f\n", SCENARIOS[k].name, books[sym].name.c_str(), b, s.equity[b]);
      }
      std::fprintf(strategy, "%s,%s,%lld,%lld,%lld,%lld,%lld,%.6f,%.6f,%.3f,%.6f,%lld,%lld,%lld,%d\n", SCENARIOS[k].name,
                   books[sym].name.c_str(), static_cast<long long>(s.fills), static_cast<long long>(s.fill_shares),
                   static_cast<long long>(s.close_shares), static_cast<long long>(s.quotes), static_cast<long long>(s.rejected),
                   s.bid_s, s.ask_s, s.abs_position_s, s.ttf_s, static_cast<long long>(s.ttf_n), static_cast<long long>(s.cash),
                   static_cast<long long>(s.traded_value), s.position);
    }
  }
  std::fclose(blocks);
  std::fclose(strategy);
  std::fclose(equity);
  std::fprintf(checks, "item,value\n");
  for (int t = 0; t < 256; ++t) {
    if (c.by_type[t]) std::fprintf(checks, "messages_%c,%lld\n", t, static_cast<long long>(c.by_type[t]));
  }
  std::fprintf(checks, "bad_length,%lld\nunknown_reference,%lld\nnegative_level,%lld\nover_position_limit,%lld\n",
               static_cast<long long>(c.bad_length), static_cast<long long>(c.unknown_ref),
               static_cast<long long>(c.negative_level), static_cast<long long>(c.over_limit));
  std::fclose(checks);
  return (c.bad_length || c.unknown_ref || c.negative_level || c.over_limit) ? 3 : 0;
}
