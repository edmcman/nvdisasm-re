"""Check scalar FP16 SQRT and EX2 against SM89 captures and mathematical RZ."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path
import struct

from research.mufu import reciprocal_observe
from sass.emulate import native
from sass.semantics.fp import softfloat
from tests.refs import mufu

DIRECTORY = Path(__file__).with_suffix('')


def mathematical(bits, op):
    x = Decimal.from_float(struct.unpack('<e', struct.pack('<H', bits))[0])
    if x.is_nan(): return 0x7fff
    if op == 'SQRT':
        if x.is_zero(): return bits
        if x < 0: return 0x7fff
        if x.is_infinite(): return 0x7c00
        value = x.sqrt()
    else:
        if x >= 16: return 0x7c00
        if x < -24: return 0
        value = Decimal(2) ** x
    return softfloat.pack(Fraction(value), 16, 'RZ')


def verify(capture):
    report = {}
    for op in ('SQRT', 'EX2'):
        if capture:
            for extract in ('H0', 'H1'):
                path = DIRECTORY / f'SM89-{op}-{extract}.json.gz'
                reciprocal_observe.capture('SM89', op, 'F16', extract, list(range(65536)), path)
        hardware = mufu.half_outputs(op)
        assert hardware == mufu.half_outputs(op, 'H1')
        exceptions = []
        for bits, word in enumerate(hardware):
            result = native.primitive('mufu_' + op.lower(), [bits, 0])
            assert result == word, (op, hex(bits), hex(word), hex(result))
            ideal = mathematical(bits, op)
            if word != ideal:
                exceptions.append(dict(input=hex(bits), hardware=hex(word), mathematical=hex(ideal)))
        report[op] = dict(arch='SM89', inputs=len(hardware), selectors=['H0', 'H1'],
                          runtime_mismatches=0, rz_exceptions=exceptions)
    (DIRECTORY / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true')
    with localcontext() as context:
        context.prec = 80
        verify(parser.parse_args().capture)
