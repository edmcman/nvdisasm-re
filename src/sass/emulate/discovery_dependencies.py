"""Interned byte dependencies; unions are resolved only at observation boundaries."""
from collections import OrderedDict
from sys import getsizeof


RESOLVED_CACHE_BYTES = 16 << 20


class Pool:
    def __init__(self):
        self.nodes, self.interned = [()], {}
        self.resolved = OrderedDict()
        self.resolved_bytes = 0

    def source(self, source):
        if source not in self.interned:
            index = len(self.nodes)
            self.interned[source] = index
            self.nodes.append(source)
        return self.interned[source]

    def union(self, *indices):
        result = 0
        for index in dict.fromkeys(indices):
            if not index or result == index: continue
            if not result:
                result = index
                continue
            a, b = sorted((result, index))
            if isinstance(self.nodes[b], tuple) and a in self.nodes[b]:
                result = b
                continue
            key = a, b
            if key not in self.interned:
                self.interned[key] = len(self.nodes)
                self.nodes.append(key)
            result = self.interned[key]
        return result

    def resolve(self, index):
        if not index: return frozenset()
        if index in self.resolved:
            self.resolved.move_to_end(index)
            return self.resolved[index]
        node = self.nodes[index]
        if not isinstance(node, tuple): return frozenset((node,))
        pending, visited, sources = [index], set(), set()
        while pending:
            item = pending.pop()
            if item in visited: continue
            visited.add(item)
            if item in self.resolved:
                self.resolved.move_to_end(item)
                sources.update(self.resolved[item])
            elif isinstance(node := self.nodes[item], tuple):
                pending.extend(node)
            else:
                sources.add(node)
        from sass.emulate.discovery_trace import merged
        result = merged(sources)
        size = getsizeof(result)
        if size <= RESOLVED_CACHE_BYTES:
            while self.resolved_bytes + size > RESOLVED_CACHE_BYTES:
                _, evicted = self.resolved.popitem(last=False)
                self.resolved_bytes -= getsizeof(evicted)
            self.resolved[index] = result
            self.resolved_bytes += size
        return result

    def collect(self, sources): return self.union(*(self.source(source) for source in sources))
