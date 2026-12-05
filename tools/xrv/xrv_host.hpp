// XRV host helpers shared by the Qwen4 fixture tools (no device code, no library): bf16 rounding as the device does it,
// a deterministic generator (no std:: distributions: their values differ between standard libraries), SHA-256, little-
// endian file I/O and the manifest's field readers.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace xrvh {

inline float f_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t u_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline uint16_t bf16_bits(float x) {
  const uint32_t u = u_of(x);
  if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0xffff) ? 0x40 : 0));
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_val(uint16_t b) { return f_of(static_cast<uint32_t>(b) << 16); }
inline float bfr(double x) { return bf16_val(bf16_bits(static_cast<float>(x))); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  double uni() { return (static_cast<double>(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
  double gauss() { return std::sqrt(-2.0 * std::log(uni())) * std::cos(6.283185307179586 * uni()); }
};

struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t len = 0;
  uint8_t buf[64];
  size_t nb = 0;
  static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t *p) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu,
        0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau,
        0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u,
        0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  void add(const void *data, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    len += n;
    while (n--) {
      buf[nb++] = *p++;
      if (nb == 64) { block(buf); nb = 0; }
    }
  }
  std::string hex() {
    const uint64_t bits = len * 8;
    const uint8_t one = 0x80, zero = 0;
    add(&one, 1);
    while (nb != 56) add(&zero, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    add(lb, 8);
    char s[65];
    for (int i = 0; i < 8; ++i) std::snprintf(s + 8 * i, 9, "%08x", h[i]);
    return s;
  }
};
inline std::string sha256_hex(const void *p, size_t n) {
  Sha256 h;
  h.add(p, n);
  return h.hex();
}

inline std::vector<uint8_t> read_file(const std::string &p) {
  std::vector<uint8_t> v;
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) return v;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  v.resize(n > 0 ? static_cast<size_t>(n) : 0);
  if (n > 0 && std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
  std::fclose(f);
  return v;
}
inline bool write_file(const std::string &p, const void *data, size_t n) {
  FILE *f = std::fopen(p.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(data, 1, n, f) == n;
  return std::fclose(f) == 0 && ok;
}
template <typename T>
std::vector<T> as_vec(const std::vector<uint8_t> &b) {
  std::vector<T> v(b.size() / sizeof(T));
  if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
  return v;
}
// a manifest's integer / string field (the first occurrence after `after`)
inline long long json_int(const std::string &s, const std::string &key, size_t after = 0) {
  const size_t k = s.find("\"" + key + "\":", after);
  return k == std::string::npos ? -1 : std::atoll(s.c_str() + k + key.size() + 3);
}
inline std::string json_str(const std::string &s, const std::string &key, size_t after = 0) {
  size_t k = s.find("\"" + key + "\": \"", after);
  if (k == std::string::npos) return "";
  k += key.size() + 5;
  return s.substr(k, s.find('"', k) - k);
}

// A fixture's tensors: written with their SHA-256 into the manifest's "tensors" block, read back checked.
struct Tensor {
  std::string name, file, dtype;
  std::vector<int> shape;
  std::vector<uint8_t> bytes;
};
template <typename T>
Tensor tensor(const std::string &name, const std::string &file, const std::string &dtype, std::vector<int> shape, const std::vector<T> &v) {
  Tensor t{name, file, dtype, std::move(shape), {}};
  t.bytes.resize(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
  return t;
}
// writes the files; returns the "tensors" JSON block's body ("" on a write failure)
inline std::string write_tensors(const std::string &dir, const std::vector<Tensor> &ts) {
  std::string tj;
  for (size_t i = 0; i < ts.size(); ++i) {
    const Tensor &t = ts[i];
    if (!write_file(dir + "/" + t.file, t.bytes.data(), t.bytes.size())) {
      std::fprintf(stderr, "cannot write %s/%s\n", dir.c_str(), t.file.c_str());
      return "";
    }
    std::string shape;
    for (size_t k = 0; k < t.shape.size(); ++k) shape += (k ? ", " : "") + std::to_string(t.shape[k]);
    char b[640];
    std::snprintf(b, sizeof b, "    \"%s\": {\"file\": \"%s\", \"dtype\": \"%s\", \"shape\": [%s], \"byte_order\": \"little\", \"size_bytes\": %zu, \"sha256\": \"%s\"}%s\n",
                  t.name.c_str(), t.file.c_str(), t.dtype.c_str(), shape.c_str(), t.bytes.size(), sha256_hex(t.bytes.data(), t.bytes.size()).c_str(),
                  i + 1 < ts.size() ? "," : "");
    tj += b;
  }
  return tj;
}
// a named tensor of a fixture, its size and SHA-256 checked against the manifest (empty + a message on a mismatch)
inline std::vector<uint8_t> read_tensor(const std::string &dir, const std::string &man, const std::string &name, size_t want_bytes) {
  const size_t at = man.find("\"" + name + "\": {", man.find("\"tensors\""));
  const std::string file = at == std::string::npos ? "" : json_str(man, "file", at), sha = at == std::string::npos ? "" : json_str(man, "sha256", at);
  if (file.empty() || file.find('/') != std::string::npos || file.find('\\') != std::string::npos) {
    std::fprintf(stderr, "tensor %s: bad entry\n", name.c_str());
    return {};
  }
  std::vector<uint8_t> b = read_file(dir + "/" + file);
  if (b.size() != want_bytes || static_cast<long long>(b.size()) != json_int(man, "size_bytes", at) || sha256_hex(b.data(), b.size()) != sha) {
    std::fprintf(stderr, "tensor %s: size / SHA-256 mismatch\n", name.c_str());
    return {};
  }
  return b;
}

}  // namespace xrvh
