"""Refit SM89 MUFU coefficients from delta captures. Use --capture to refresh on SM89."""
import argparse
import gzip
import json
from pathlib import Path

import numpy
from research.mufu import probe, reciprocal_fit, reciprocal_observe

DIRECTORY = Path(__file__).with_suffix('')
OPS = ('SQRT', 'EX2')


def capture():
    DIRECTORY.mkdir(exist_ok=True)
    values = [0, 1, 0x7fffff, 0x800000, 0x3f800000, 0x7f800000, 0x7f800001, 0x7fc00000]
    values += [x | 1 << 31 for x in values]
    for op in OPS:
        reciprocal_observe.capture('SM89', op, 'F32', 'H0', values, DIRECTORY / f'{op}.json.gz')
    driver = probe.Driver('SM89')
    try:
        for op in OPS:
            count = 1 << (23 if op == 'EX2' else 24)
            runner = probe.Runner(driver, op, 1 << 20)
            results = numpy.empty(count, dtype=numpy.uint32)
            for i, block in enumerate(numpy.split(results, count >> 20)):
                start = i * len(block)
                x = numpy.arange(start, start + len(block), dtype=numpy.uint32)
                block[:] = x + 0x3f800000 if op == 'SQRT' else (x / 2**23).astype(numpy.float32).view(numpy.uint32)
                block[:] = runner(block)
            runner.close()
            deltas = numpy.diff(results, prepend=0).astype('<i4')
            (DIRECTORY / f'{op}.deltas.gz').write_bytes(gzip.compress(deltas.tobytes(), mtime=0))
    finally:
        driver.close()


def fit():
    local = numpy.arange(1 << 17)
    square = reciprocal_fit.square_terms(local, 17)
    inverse = numpy.linalg.pinv(numpy.stack([numpy.ones(len(local)), local, square], axis=1))
    header = ['#pragma once', '#include <cstdint>', '', 'namespace sass::mufu {']
    for op in OPS:
        raw = gzip.decompress((DIRECTORY / f'{op}.deltas.gz').read_bytes())
        data = numpy.cumsum(numpy.frombuffer(raw, dtype='<i4'), dtype=numpy.int64)
        rows = []
        for y in (data - 0x3f800000).reshape(-1, len(local)):
            _, b, c = numpy.rint((inverse @ y) * (1 << 17)).astype(numpy.int64)
            # Select the smallest intercept satisfying all lower rounding bounds.
            residual = (y << 17) - b * local - c * square
            a = residual.max()
            assert residual.min() > a - (1 << 17)
            rows.append(list(map(int, (a, b, c))))
        (DIRECTORY / f'{op}.json').write_text(json.dumps(rows).replace('], ', '],\n') + '\n')
        header.append(f'inline constexpr int64_t {op}32[][3] = {{')
        header.extend('  {' + ', '.join(map(str, row)) + '},' for row in rows)
        header.append('};')
    header.append('}  // namespace sass::mufu')
    Path('src/sass/emulate/include/sass/root_exp_coefficients.hpp').write_text('\n'.join(header) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true')
    if parser.parse_args().capture: capture()
    fit()
