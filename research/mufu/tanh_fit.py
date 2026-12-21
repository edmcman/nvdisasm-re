"""Recover Q39 coefficients from one SM89 result per input quantization interval."""
import numpy
from research.mufu import probe

SHIFTS = (6, 6, 6, 5, 5, 4, 4, 4, 3, 2, 3)


def coefficients(runner):
    x = numpy.arange(1 << 17)
    high, low = divmod(x, 1024)
    square = 2 * high**2 + sum((high >> bit & 1) * (low >> (8-bit)) for bit in range(7))
    fit = numpy.linalg.pinv(numpy.array([x, square]).T)
    for exponent, shift in enumerate(SHIFTS, 119):
        for segment in range(1 << (6-shift)):
            inputs = (exponent << 23) + (((segment << 17) + x) << shift)
            values = runner(inputs).view(numpy.float32)
            lower = values.astype(float) * 2**39
            width = numpy.spacing(values).astype(float) * 2**39
            b, c = numpy.rint(fit @ (lower - lower[0] + width/2)).astype(int)
            for curvature in (c, c+1, c-1):
                residual = lower[0] + b*x + curvature*square - lower
                if ((0 <= residual) & (residual < width)).all():
                    yield (int(lower[0]) >> 14, int(b), int(curvature))
                    break
            else:
                raise ValueError((exponent, segment))


if __name__ == '__main__':
    driver = probe.Driver('SM89')
    runner = probe.Runner(driver, 'TANH', 1 << 17)
    try:
        for row in coefficients(runner):
            print('    {%d, %d, %d},' % row)
    finally:
        runner.close()
        driver.close()
