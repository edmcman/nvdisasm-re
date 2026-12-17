#pragma once
#include <bitset>
#include <map>
#include <tuple>
#include <vector>
#include "sass/machine.hpp"
#include "sass/discovery_dependencies.hpp"

namespace sass::discovery {
inline uint32_t word(const std::string &message) {
  constexpr uint32_t iv[] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  constexpr uint8_t sigma[10][16] = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}, {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
    {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4}, {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
    {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13}, {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
    {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11}, {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
    {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5}, {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0}};
  uint32_t h[8]; std::copy(iv, iv+8, h); h[0] ^= 0x01010004;
  for (size_t offset = 0; offset < message.size() || !offset; offset += 64) {
    uint32_t m[16]{}, v[16];
    const size_t size = std::min(size_t(64), message.size()-offset), end = offset+size;
    for (size_t i = 0; i < size; ++i) m[i/4] |= uint32_t(uint8_t(message[offset+i])) << (8*(i%4));
    std::copy(h, h+8, v); std::copy(iv, iv+8, v+8);
    v[12] ^= uint32_t(end); v[13] ^= uint32_t(uint64_t(end) >> 32);
    if (end == message.size()) v[14] = ~v[14];
    const auto rotate = [](uint32_t x, int n) { return (x >> n) | (x << (32-n)); };
    const auto g = [&](int a, int b, int c, int d, uint32_t x, uint32_t y) {
      v[a] += v[b]+x; v[d] = rotate(v[d]^v[a],16); v[c] += v[d]; v[b] = rotate(v[b]^v[c],12);
      v[a] += v[b]+y; v[d] = rotate(v[d]^v[a],8); v[c] += v[d]; v[b] = rotate(v[b]^v[c],7);
    };
    for (const auto &s : sigma) {
      g(0,4,8,12,m[s[0]],m[s[1]]); g(1,5,9,13,m[s[2]],m[s[3]]);
      g(2,6,10,14,m[s[4]],m[s[5]]); g(3,7,11,15,m[s[6]],m[s[7]]);
      g(0,5,10,15,m[s[8]],m[s[9]]); g(1,6,11,12,m[s[10]],m[s[11]]);
      g(2,7,8,13,m[s[12]],m[s[13]]); g(3,4,9,14,m[s[14]],m[s[15]]);
    }
    for (int i = 0; i < 8; ++i) h[i] ^= v[i]^v[i+8];
    if (end == message.size()) break;
  }
  return h[0];
}

struct Page {
  std::bitset<256> initialized, initial, reads, writes;
  std::array<uint8_t,256> values{};
};
struct Byte { uint64_t address; uint8_t initial, final, flags; };
struct State {
  struct Repair { uint32_t offset, width, size; uint64_t base; u128 value; std::vector<Source> group; };
  Memory memory;
  Dependencies dependencies;
  std::vector<Repair> repairs;
  std::string report;
  bool tracking = false;
  std::map<uint64_t, Page> pages;
  std::vector<std::pair<uint64_t,uint64_t>> regions;
  std::map<std::tuple<uint64_t,uint32_t,bool>,uint64_t> branches;
  std::unordered_map<uint64_t,uint32_t> words;
  std::string seed;
  uint64_t limit, used = 0, accesses = 0;
  uint32_t pattern;
  bool generate;

  State(std::string seed, uint64_t limit, uint32_t pattern, bool generate)
    : seed(std::move(seed)), limit(limit), pattern(pattern), generate(generate) {}

  uint32_t value(uint64_t address) {
    if (auto it = words.find(address); it != words.end()) return it->second;
    const uint32_t hash = word(seed+"/"+std::to_string(address));
    constexpr uint32_t boundary[] = {0,1,0x7fffffff,0x80000000,0xffffffff};
    const uint32_t result = pattern == 0 ? hash%16 : pattern == 1 ? hash : boundary[hash%5];
    if (words.size() == 4096) words.clear();
    words.emplace(address,result);
    return result;
  }
  void branch(uint64_t pc, uint32_t position, bool taken) { ++branches[{pc,position,taken}]; }
  void access(const Ctx &c, uint64_t address, uint32_t size, bool write, Id address_tags = 0) {
    ++accesses;
    auto &d = dependencies;
    if (tracking) {
      d.addresses = d.pool.join(d.addresses,address_tags); d.use(address_tags,0);
      d.widths.insert(address_tags);
    }
    const bool valid = std::any_of(regions.begin(),regions.end(),[&](auto r) {
      return r.first <= address && address <= r.second && size <= r.second-address;
    });
    if (!valid) {
      if (tracking) { d.failure_kind = 1; d.failure = address_tags; }
      char message[128]; std::snprintf(message,sizeof message,"access outside allocations at 0x%llx (%u bytes)",
                                     (unsigned long long)address,size);
      throw Fault{message};
    }
    for (uint32_t i = 0; i < size; ++i) {
      const uint64_t a = address+i;
      auto &p = pages[a>>8]; const auto j = a&255;
      if (!p.reads[j] && !p.writes[j]) ++used;
    }
    if (used > limit) {
      if (tracking) { d.failure_kind = 2; d.failure = d.pool.join(address_tags,d.control); }
      throw Fault{"global memory budget exceeded"};
    }
    std::vector<Source> group;
    if (!repairs.empty()) group = d.pool.resolve(address_tags);
    for (uint32_t i = 0; i < size; ++i) {
      const uint64_t a = address+i;
      auto &p = pages[a>>8]; const auto j = a&255;
      if (write) { p.writes[j] = p.initialized[j] = true; continue; }
      p.reads[j] = true;
      if (tracking && !d.global.contains(a)) d.global[a] = d.pool.source({1,address,a,a+1});
      if (p.initialized[j]) continue;
      if (!generate) {
        char message[128]; std::snprintf(message,sizeof message,"missing initial byte at 0x%llx",(unsigned long long)a);
        throw Fault{message};
      }
      // A scalar 64-bit load is one integer, even when unaligned.
      const uint32_t shift = size == 8 ? i*8 : (a%4)*8;
      uint8_t byte = shift < 32 ? uint8_t(value(size == 8 ? address : a&~uint64_t(3)) >> shift) : 0;
      for (const auto &repair : repairs) {
        if (i >= repair.offset && i-repair.offset < repair.width && repair.size == size &&
            a >= repair.base && a-repair.base < (UINT64_C(1)<<30) && repair.group == group) {
          byte = uint8_t(repair.value >> (8*(i-repair.offset))); break;
        }
      }
      if (tracking) d.loads[a] = {c.t.pc,address,size,address_tags};
      p.initialized[j] = p.initial[j] = true; p.values[j] = byte;
      c.space(Ram).write(Ram,a,byte);
    }
  }
  std::vector<Byte> bytes() const {
    std::vector<Byte> out;
    for (const auto &[base,p] : pages)
      for (uint64_t i = 0; i < 256; ++i) {
        const uint8_t flags = p.initial[i] | (p.reads[i]<<1) | (p.writes[i]<<2);
        if (flags) out.push_back({(base<<8)+i,p.values[i],memory.read(Ram,(base<<8)+i),flags});
      }
    return out;
  }
};
inline thread_local State *current = nullptr;
}
