#pragma once
#include <map>
#include <set>
#include <sstream>
#include <vector>
#include "sass/machine.hpp"

namespace sass::discovery {
using Id = uint32_t;
struct Source {
  uint32_t kind;
  uint64_t index, start, stop;
  auto operator<=>(const Source &) const = default;
};
struct Pool {
  struct Node { Id a = 0, b = 0; Source source{}; bool leaf = false; };
  std::vector<Node> nodes{Node{}};
  std::map<Source,Id> sources;
  std::map<std::pair<Id,Id>,Id> unions;
  Id source(Source s) {
    if (auto it = sources.find(s); it != sources.end()) return it->second;
    const Id id = Id(nodes.size()); nodes.push_back({0,0,s,true}); sources.emplace(s,id); return id;
  }
  Id join(Id a, Id b) {
    if (!a || a == b) return b;
    if (!b) return a;
    if (a > b) std::swap(a,b);
    if (!nodes[b].leaf && (nodes[b].a == a || nodes[b].b == a)) return b;
    const auto key = std::pair{a,b};
    if (auto it = unions.find(key); it != unions.end()) return it->second;
    const Id id = Id(nodes.size()); nodes.push_back({a,b}); unions.emplace(key,id); return id;
  }
  std::vector<Source> resolve(Id id) const {
    std::vector<Id> pending{id}; std::set<Id> seen; std::set<Source> leaves;
    while (!pending.empty()) {
      const Id next = pending.back(); pending.pop_back();
      if (!next || !seen.insert(next).second) continue;
      const auto &node = nodes[next];
      if (node.leaf) leaves.insert(node.source);
      else { pending.push_back(node.a); pending.push_back(node.b); }
    }
    std::vector<Source> out;
    for (const auto &s : leaves) {
      if (!out.empty() && out.back().kind == s.kind && out.back().index == s.index && out.back().stop >= s.start)
        out.back().stop = std::max(out.back().stop,s.stop);
      else out.push_back(s);
    }
    return out;
  }
};
struct Parts {
  std::vector<Id> bytes;
  bool indexed = false;
  static Parts fill(size_t size, Id tag = 0, bool indexed = false) { return {std::vector<Id>(size,tag),indexed}; }
  Id joined(Pool &pool) const { Id id = 0; for (Id part : bytes) id = pool.join(id,part); return id; }
  Parts slice(size_t first, size_t stop) const {
    first = std::min(first,bytes.size()); stop = std::min(stop,bytes.size());
    return {{bytes.begin()+first,bytes.begin()+stop},indexed};
  }
  Parts extend(size_t size) const { Parts out = *this; out.bytes.resize(size); return out; }
};
inline Parts concat(std::initializer_list<Parts> parts) {
  Parts out;
  for (const auto &p : parts) { out.bytes.insert(out.bytes.end(),p.bytes.begin(),p.bytes.end()); out.indexed |= p.indexed; }
  return out;
}
struct Dependencies {
  struct Lane {
#ifdef SASS_ASSERTIONS
    Id decision = 0; uint64_t branch = 0;
#endif
    std::map<std::pair<uint32_t,uint32_t>,Parts> regs;
    std::map<uint32_t,Parts> temps;
    std::map<uint64_t,Id> local;
  };
  struct Load {
    uint64_t pc, start;
    uint32_t size;
    Id group;
    auto operator<=>(const Load &) const = default;
  };
  Pool pool;
  std::map<const Thread *,Lane> lanes;
  std::map<uint64_t,Id> global, parameters, shared;
  std::map<uint64_t,Load> loads;
  std::map<Id,uint32_t> roles;
  std::set<std::pair<Id,bool>> fields;
  std::set<Id> widths;
  Id addresses = 0, control = 0, stored = 0, failure = 0, first_decision = 0;
  uint64_t first_lane = UINT64_MAX;
  uint32_t failure_kind = 0;
  uint32_t tid[3]{}, ctaid[3]{}, block[3]{}, grid[3]{};
  std::set<uint32_t> thread_registers;

  Lane &enter(const Ctx &c, bool resume) {
    auto &lane = lanes[&c.t];
    if (!resume) lane.temps.clear();
    return lane;
  }
  uint64_t index(const Ctx &c) const {
    const auto rank = [&](const uint32_t *r, const uint32_t *dims) {
      return uint64_t(c.t.sr[r[0]])+uint64_t(dims[0])*(c.t.sr[r[1]]+uint64_t(dims[1])*c.t.sr[r[2]]);
    };
    return rank(ctaid,grid)*uint64_t(block[0])*block[1]*block[2]+rank(tid,block);
  }
  Parts combine(std::initializer_list<Parts> parts, size_t size) {
    Id id = 0; bool indexed = false;
    for (const auto &p : parts) { id = pool.join(id,p.joined(pool)); indexed |= p.indexed; }
    return Parts::fill(size,id,indexed);
  }
  Parts read(Lane &lane, uint32_t file, uint32_t start, uint32_t count, uint32_t width) {
    Parts out;
    const auto size = std::max(1u,width/8/count);
    for (uint32_t k = 0; k < count; ++k) {
      const auto it = lane.regs.find({file,start+k});
      const auto p = it == lane.regs.end() ? Parts::fill(size) : it->second;
      out.bytes.insert(out.bytes.end(),p.bytes.begin(),p.bytes.end());
      out.indexed |= p.indexed || (file == 2 && thread_registers.contains(start+k));
    }
    if (width == 64) fields.emplace(out.joined(pool),true);
    return out;
  }
  void write(Lane &lane, uint32_t file, uint32_t start, uint32_t count, const Parts &p) {
    const auto size = std::max(size_t(1),p.bytes.size()/count);
    for (uint32_t k = 0; k < count; ++k) lane.regs[{file,start+k}] = p.slice(k*size,(k+1)*size);
  }
  std::map<uint64_t,Id> &space(Lane &lane, uint32_t space) {
    switch (space) { case Ram: return global; case Shared: return shared; case Localmem: return lane.local; default: return parameters; }
  }
  Parts load(Lane &lane, uint32_t space_id, uint64_t address, uint32_t size) {
    auto &tags = space(lane,space_id); Parts parts;
    for (uint32_t i = 0; i < size; ++i) parts.bytes.push_back(tags[address+i]);
    if (space_id == Cbank) fields.emplace(parts.joined(pool),false);
    return parts;
  }
  void use(Id id, uint32_t role) { if (id) roles[id] |= 1u<<role; }
  void store(Lane &lane, uint32_t space_id, uint64_t address, const Parts &parts) {
    if (space_id == Ram) { const Id id = parts.joined(pool); stored = pool.join(stored,id); use(id,2); }
    auto &tags = space(lane,space_id);
    for (size_t i = 0; i < parts.bytes.size(); ++i) tags[address+i] = parts.bytes[i];
  }
  void branch(const Ctx &c, Id id) {
    control = pool.join(control,id); use(id,1);
    const uint64_t lane = index(c);
#ifdef SASS_ASSERTIONS
    if (id) { auto &l = lanes[&c.t]; l.decision = id; l.branch = c.t.pc; }
#endif
    if (id && lane <= first_lane) { first_lane = lane; first_decision = id; }
  }
#ifdef SASS_ASSERTIONS
  uint64_t setup_pc = 0, call_pc = 0, branch_pc = 0, assertion_lane = 0;
  void assertion(const Ctx &c, uint64_t pc, uint64_t call) {
    auto &lane = lanes[&c.t];
    failure_kind = 3; failure = lane.decision; branch_pc = lane.branch;
    setup_pc = pc; call_pc = call; assertion_lane = index(c);
  }
#endif
  void compact() {
    Pool next;
    std::map<Id,Id> remapped{{0,0}};
    const auto remap = [&](Id id) {
      if (auto it = remapped.find(id); it != remapped.end()) return it->second;
      Id out = 0;
      for (auto source : pool.resolve(id)) out = next.join(out,next.source(source));
      remapped[id] = out; return out;
    };
    for (auto *tags : {&global,&parameters}) for (auto &[address,id] : *tags) id = remap(id);
    for (auto &[address,load] : loads) load.group = remap(load.group);
    std::map<Id,uint32_t> next_roles;
    for (auto [id,role] : roles) next_roles[remap(id)] |= role;
    roles = std::move(next_roles);
    std::set<std::pair<Id,bool>> next_fields;
    for (auto [id,whole] : fields) next_fields.emplace(remap(id),whole);
    fields = std::move(next_fields);
    std::set<Id> next_widths;
    for (Id id : widths) next_widths.insert(remap(id));
    widths = std::move(next_widths);
    addresses = remap(addresses); control = remap(control); stored = remap(stored);
    failure = remap(failure); first_decision = remap(first_decision);
    lanes.clear(); shared.clear(); pool = std::move(next);
  }
  std::string json(bool failed) const {
    std::ostringstream out;
    const auto source = [&](const Source &s) {
      out << '[' << s.kind << ',' << s.index << ',' << s.start << ',' << s.stop << ']';
    };
    const auto array = [&](const auto &items, auto emit) {
      out << '[';
      bool first = true;
      for (const auto &item : items) {
        if (!first) out << ',';
        first = false;
        emit(item);
      }
      out << ']';
    };
    const auto controls = pool.resolve(control), failures = pool.resolve(failure);
    out << "{\"roots\":[";
    array(pool.resolve(addresses),source); out << ',';
    array(controls,source); out << ',';
    array(pool.resolve(stored),source); out << ',';
    array(failures,source); out << ',';
    array(pool.resolve(first_decision),source);
    out << "],\"first_lane\":" << first_lane << ",\"failure_kind\":" << failure_kind;

#ifdef SASS_ASSERTIONS
    if (failure_kind == 3)
      out << ",\"assertion\":[" << setup_pc << ',' << call_pc << ',' << assertion_lane << ',' << branch_pc << ']';
#endif
    std::map<Source,uint32_t> arguments;
    for (auto [id,mask] : roles)
      for (auto s : pool.resolve(id)) if (!s.kind) arguments[s] |= mask;
    out << ",\"roles\":";
    array(arguments,[&](const auto &entry) {
      out << '['; source(entry.first); out << ',' << entry.second << ']';
    });
    std::set<Source> argument_fields;
    for (auto [id,whole] : fields)
      for (auto s : pool.resolve(id))
        if (!s.kind && (!whole || s.stop-s.start == 8)) argument_fields.insert(s);
    out << ",\"fields\":";
    array(argument_fields,source);
    std::set<std::pair<uint64_t,uint64_t>> spans;
    for (auto id : widths)
      for (auto s : pool.resolve(id)) if (s.kind) spans.emplace(s.start,s.stop-s.start);
    out << ",\"widths\":";
    array(spans,[&](auto span) { out << '[' << span.first << ',' << span.second << ']'; });

    // Instruction limits use control dependencies. Inactive launches have no loads.
    out << ",\"repairs\":[";
    bool first = true;
    if (failed) for (auto s : failure_kind ? failures : controls) {
      if (!s.kind) continue;
      std::set<Load> records;
      for (auto it = loads.lower_bound(s.start); it != loads.end() && it->first < s.stop; ++it)
        records.insert(it->second);
      for (auto load : records) {
        if (!first) out << ',';
        first = false;
        out << '['; source(s);
        out << ',' << load.pc << ',' << load.start << ',' << load.size << ',';
        array(pool.resolve(load.group),source); out << ']';
      }
    }
    out << "]}";
    return out.str();
  }
};
}
