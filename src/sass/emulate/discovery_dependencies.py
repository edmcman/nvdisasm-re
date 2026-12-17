"""Interned byte dependencies; unions are resolved only at observation boundaries."""


class Pool:
    def __init__(self):
        self.nodes, self.interned, self.resolved = [()], {}, {0: frozenset()}

    def source(self, source):
        if source not in self.interned:
            index = len(self.nodes)
            self.interned[source] = index
            self.nodes.append(source)
            self.resolved[index] = frozenset((source,))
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
        if index not in self.resolved:
            pending, visited, sources = [index], set(), set()
            while pending:
                item = pending.pop()
                if item in visited: continue
                visited.add(item)
                if item in self.resolved: sources.update(self.resolved[item])
                else: pending.extend(self.nodes[item])
            from sass.emulate.discovery_trace import merged
            self.resolved[index] = merged(sources)
        return self.resolved[index]

    def collect(self, sources): return self.union(*(self.source(source) for source in sources))
