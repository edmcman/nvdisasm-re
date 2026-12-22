from tests.harness import gpu


def emulator_cases(c):
    return c


def gpu_fixtures(arch="SM89"):
    if arch != "SM90": return []
    values = [0, 1, 0xffffffff, 0x80000000] * 16
    data = b"".join(value.to_bytes(4, "little") + bytes(8) for value in values)
    return [gpu.Fixture(f"{name}_standalone", gpu.compile(name, arch=arch), name, data, values,
                        targets=(opcode,), exit=True, scope="launch", modes=("exact", "readable"))
            for name, opcode in (("grid_wait", "ACQBULK"), ("grid_trigger", "PREEXIT"))]
