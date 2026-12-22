"""A producer grid and a dependent grid in one stream, launched through cuLaunchKernelEx."""
import ctypes as C
import struct
from collections import namedtuple
from contextlib import contextmanager

PROGRAMMATIC_STREAM_SERIALIZATION = 6
DELAY = 10_000_000  # ns, far longer than launch latency
State = namedtuple("State", "prepared finished start_prepared start_finished wait_prepared wait_finished finish_time start_time wait_time")
LAYOUT = struct.Struct("<6I3Q")


class Attribute(C.Structure):
    _fields_ = [("id", C.c_int), ("pad", C.c_int), ("value", C.c_int), ("rest", C.c_byte * 60)]


class Config(C.Structure):
    _fields_ = [("grid", C.c_uint * 3), ("block", C.c_uint * 3), ("shared", C.c_uint), ("stream", C.c_void_p),
                ("attributes", C.POINTER(Attribute)), ("count", C.c_uint)]


@contextmanager
def pair(driver, image):
    """launch(producer, *masks, programmatic=...) -> the State both grids left."""
    module, stream = C.c_void_p(), C.c_void_p()
    driver.call("cuModuleLoadData", C.byref(module), C.c_char_p(image))
    driver.call("cuStreamCreate", C.byref(stream), 0)

    def start(kernel, blocks, *values, programmatic=False):
        function = C.c_void_p()
        driver.call("cuModuleGetFunction", C.byref(function), module, kernel.encode())
        attribute = Attribute(id=PROGRAMMATIC_STREAM_SERIALIZATION, value=1)
        config = Config((blocks, 1, 1), (1, 1, 1), 0, stream, C.pointer(attribute), int(programmatic))
        driver.call("cuLaunchKernelEx", C.byref(config), function,
                    (C.c_void_p * len(values))(*(C.addressof(v) for v in values)), None)

    def launch(producer, *masks, programmatic=True):
        with driver.arena(bytes(LAYOUT.size)) as state:
            start(producer, 2, state, *map(C.c_uint, (*masks, DELAY)))
            start("consumer", 1, state, programmatic=programmatic)
            driver.call("cuStreamSynchronize", stream)
            out = C.create_string_buffer(LAYOUT.size)
            driver.call("cuMemcpyDtoH_v2", out, state, C.c_size_t(LAYOUT.size))
        return State(*LAYOUT.unpack(out.raw))

    try:
        # A kernel's first launch waits for running grids, which would hide an early start.
        with driver.arena(bytes(LAYOUT.size)) as state:
            start("consumer", 1, state)
            driver.call("cuStreamSynchronize", stream)
        yield launch
    finally:
        driver.call("cuStreamDestroy_v2", stream)
        driver.call("cuModuleUnload", module)
