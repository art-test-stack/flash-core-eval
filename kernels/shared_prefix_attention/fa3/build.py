"""Build only on a CUDA development host, before starting the benchmark."""
import argparse
import subprocess
from pathlib import Path

from runpy import run_path

UPSTREAM = run_path(str(Path(__file__).resolve().parents[3] / 'src/flash_core_eval/_direct_fa3.py'))["UPSTREAM"]


def pinned(path, revision, scope):
    def git(*args):
        return subprocess.check_output(['git', '-C', path, *args], text=True).strip()
    if git('rev-parse', 'HEAD') != revision or git('status', '--porcelain', '--ignored', '--', scope):
        raise ValueError(f'expected clean {revision} in {path}/{scope}')


def build(source, output):
    from torch.utils.cpp_extension import load

    cutlass = source / 'csrc/cutlass'
    pinned(source, UPSTREAM, 'hopper')
    pinned(cutlass, '7127592069c2fe01b041e174ba4345ef9b279671', 'include')
    output.mkdir(parents=True, exist_ok=True)
    return load(name='core_eval_direct_sm90', sources=[str(Path(__file__).with_name('forward.cu'))],
                extra_include_paths=[str(source / 'hopper'), str(cutlass / 'include')],
                extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '--expt-extended-lambda',
                                   '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'],
                extra_ldflags=['-lcuda'], build_directory=str(output), verbose=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(build(args.source.resolve(), args.output.resolve()).__file__)
