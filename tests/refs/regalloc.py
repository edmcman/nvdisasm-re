def allocate(initial, warps, requests):
    limits = [initial] * warps
    units = lambda n: len(range(0, n, 8))
    results = []
    for warp, limit in requests:
        others = sum(units(limits[w]) for w in range(warp % 4, warps, 4) if w != warp)
        capacity = len(range(warp % 4, warps, 4)) * units(initial)
        success = others + units(limit) <= capacity
        if success: limits[warp] = limit
        results.append(success)
    return limits, results
