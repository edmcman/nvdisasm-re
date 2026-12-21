import ctypes
import json
import numpy
from sass.emulate import build
from research.mufu import root_exp, probe

SOURCE = """
#include "sass/mufu.hpp"
extern "C" void evaluate(uint32_t base, uint32_t *out, int n, int root) {
  for (int i = 0; i < n; ++i)
    out[i] = root == 2 ? sass::mufu::tanh32(base+i) : root ? sass::mufu::sqrt32(base+i) : sass::mufu::ex2(base+i);
}
"""


def main():
    native = build.library(SOURCE, 'root_exp_verify').evaluate
    driver = probe.Driver('SM89')
    count = 1 << 21
    inputs = numpy.arange(count, dtype=numpy.uint32)
    output = numpy.empty_like(inputs)
    report = {}
    for mode, op in enumerate(('EX2', 'SQRT', 'TANH')):
        runner = probe.Runner(driver, op, count)
        errors = 0
        for base in range(0, 1 << 32, count):
            hardware = runner(inputs + base)
            native(ctypes.c_uint32(base), ctypes.c_void_p(output.ctypes.data), count, mode)
            failures = numpy.flatnonzero(output != hardware)
            if len(failures) and errors < 10:
                for i in failures[:5]:
                    print(hex(base + int(i)), hex(output[i]), hex(hardware[i]), flush=True)
            errors += len(failures)
            if base % (1 << 28) == 0:
                print(op, hex(base), errors, flush=True)
        runner.close()
        report[op] = dict(arch='SM89', inputs=1 << 32, mismatches=errors)
    driver.close()
    print(report)
    assert not any(item['mismatches'] for item in report.values())
    (root_exp.DIRECTORY / 'verification.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
