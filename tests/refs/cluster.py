def exchange(blocks, threads, rounds):
    """Each pair of blocks exchanges lane values through a fresh slot per round."""
    values = list(range(blocks * threads))
    for _ in range(rounds):
        values = [values[(block ^ 1) * threads + lane] + 1
                  for block in range(blocks) for lane in range(threads)]
    return values


def generations(events, members, block):
    """Check completed instructions against the sets of arrivals for each round."""
    def warp(thread): return thread // block, thread % block // 32
    warps = set(map(warp, members))
    waits = dict.fromkeys(members, 0)
    arrivals = {}
    overlap = False
    for thread, op in events:
        phase = waits[thread]
        arrived = arrivals.setdefault(phase, set())
        match op:
            case "UCGABAR_ARV":
                assert thread not in arrived
                arrived.add(thread)
                overlap |= min(waits.values()) < phase
            case "UCGABAR_WAIT":
                # The first retired arrival proves all live lanes of that warp entered.
                assert thread in arrived
                assert set(map(warp, arrived)) == warps
                waits[thread] += 1
    assert all(count == len(arrivals) for count in waits.values())
    return len(arrivals), overlap
