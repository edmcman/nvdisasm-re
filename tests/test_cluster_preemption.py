import pytest
from sass.emulate import kernel, reference
from sass.semantics import lifter


# libcuda.so.595.112.07, SM90 ELF at 0x272c1fc, cilp_traphandler_save
# +0x9a0 and +0x1ab0, cilp_traphandler_restore +0x9f0.
WORDS = [
    ("c7790000000000000001000800c00f00", "UCGABAR_ARV.SYNCALL", "UCGABAR_ARV.SYNCALL"),
    ("c7750700000000000000000800d83f00", "__HIR0X1F2 UR7", "UCGABARGET"),
    ("c7730000070000000000000800ea3f00", "__HIR0X1F3 UR7", "UCGABARSET"),
]


@pytest.mark.parametrize("arch", ["SM90", "SM100", "SM101", "SM103", "SM107", "SM120"])
@pytest.mark.parametrize("word,text,op", WORDS)
def test_driver_preemption_words(arch, word, text, op):
    lifted = lifter.lift(arch, bytes.fromhex(word))
    assert lifted.text == text
    assert lifted.status == "opaque"
    assert op in lifted.reason and "cluster preemption context" in lifted.reason


@pytest.mark.parametrize("word,text,op", WORDS)
def test_preemption_fault(word, text, op):
    request = dict(kernel=dict(name="preempt", code=word, threads=1), output=dict(address=0, size=0))
    for engine in (reference, kernel):
        error = engine.run_kernel(request, "SM90").get("error", "")
        assert op in error and "cluster preemption context" in error, error


def test_ordinary_arrival_is_not_preemption():
    word = bytearray.fromhex(WORDS[0][0])
    word[9] = 0
    lifted = lifter.lift("SM90", word)
    assert lifted.text == "UCGABAR_ARV"
    assert "preemption" not in lifted.reason
