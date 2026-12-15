from pathlib import Path
import subprocess
import pytest
from tests.harness import gpu


@pytest.fixture
def compiler_cache(tmp_path, monkeypatch):
    source = tmp_path / 'tests/kernels/example.cu'
    source.parent.mkdir(parents=True)
    source.write_text('__global__ void example() {}')
    monkeypatch.setattr(gpu, 'ROOT', tmp_path)
    monkeypatch.setattr(gpu, 'CACHE', tmp_path / 'cache')
    monkeypatch.setattr(gpu, 'missing', lambda _: None)
    return tmp_path / 'cache/kernels'


def test_compile_publishes_complete_cubins(compiler_cache, monkeypatch):
    calls = []
    complete = b'complete cubin'

    def compile(argv, check):
        out = Path(argv[-1])
        calls.append(out)
        out.write_bytes(b'partial')
        if len(calls) == 1:
            assert gpu.compile('example') == complete
        out.write_bytes(complete)

    monkeypatch.setattr(gpu.subprocess, 'run', compile)
    assert gpu.compile('example') == complete
    assert gpu.compile('example') == complete
    assert len(calls) == 2
    assert len(list(compiler_cache.iterdir())) == 1


def test_failed_compile_leaves_no_cache_entry(compiler_cache, monkeypatch):
    def compile(argv, check):
        Path(argv[-1]).write_bytes(b'partial')
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(gpu.subprocess, 'run', compile)
    with pytest.raises(subprocess.CalledProcessError): gpu.compile('example')
    assert not list(compiler_cache.iterdir())
