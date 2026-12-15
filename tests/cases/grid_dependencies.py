from tests.harness import gpu


def emulator_cases(c):
    return c


def gpu_fixtures(arch="SM89"):
    if arch != "SM90": return []
    values = [0, 1, 0xffffffff, 0x80000000] * 16
    data = b"".join(value.to_bytes(4, "little") + bytes(8) for value in values)
    return [gpu.Fixture("grid_wait_standalone", gpu.compile("grid_wait", arch=arch), "grid_wait", data, values,
                        targets=("ACQBULK",), exit=True, scope="launch", modes=("exact", "readable"))]
