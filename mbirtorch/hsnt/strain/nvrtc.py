"""Compiles CUDA C++ at run time and launches the kernels on PyTorch tensors.

The compiler is the NVRTC library that PyTorch brings with it, so nothing needs to be installed. compiled() returns a Kernels object for a
source text and keeps it, so that each source is compiled once per process. Kernels run on PyTorch's current stream, in order with PyTorch's
own operations, so a launch needs no synchronization with them.

    K = compiled(SOURCE, ('scale',), WIDTH=4)
    K.launch('scale', (blocks, 1, 1), (256, 1, 1), x, 2.0, len(x))

A tensor is passed as a pointer to its data, so it must be contiguous and of the type that the kernel expects."""
import ctypes
import glob
import os

import torch

OPTIONS = ('-std=c++17',)            # the options of every compilation, after the GPU's architecture
FAST_MATH = '-use_fast_math'         # less accurate divisions, roots, exponentials and logarithms, and no subnormal numbers
SOURCE_NAME = b'kernels.cu'          # the name of the source in the compiler's messages

_made = {}


def available():
    """Returns True when this process has a CUDA GPU and the run-time compiler."""
    return torch.cuda.is_available() and _library_path() is not None


def _library_path():
    """Returns the path of PyTorch's NVRTC library, or None."""
    here = os.path.join(os.path.dirname(torch.__file__), '..', 'nvidia', '*', 'lib', 'libnvrtc.so*')
    found = sorted(p for p in glob.glob(here) if 'alt' not in os.path.basename(p))
    return found[0] if found else None


def compiled(source, names, fast_math=False, **defines):
    """Returns the Kernels of source (CUDA C++ text) with the functions names, compiled for the current GPU. The functions must be declared
    extern "C" __global__. defines are macros for the compiler. The same arguments give the same object without a new compilation."""
    key = (source, tuple(names), bool(fast_math), tuple(sorted(defines.items())), torch.cuda.current_device())
    if key not in _made:
        _made[key] = Kernels(source, names, fast_math, defines)
    return _made[key]


class Kernels:
    """Compiled CUDA C++ functions. Make it with compiled()."""

    def __init__(self, source, names, fast_math=False, defines=None):
        torch.cuda.init()
        torch.zeros(1, device='cuda')                      # PyTorch makes the GPU's context at its first allocation
        path = _library_path()
        if path is None:
            raise RuntimeError('nvrtc: PyTorch has no libnvrtc next to it, so CUDA C++ cannot be compiled')
        rtc = ctypes.CDLL(path)
        self.cuda = ctypes.CDLL('libcuda.so.1')
        major, minor = torch.cuda.get_device_capability()
        options = [f'--gpu-architecture=sm_{major}{minor}', *OPTIONS] + ([FAST_MATH] if fast_math else [])
        options += [f'-D{k}={v}' for k, v in (defines or {}).items()]
        options = [o.encode() for o in options]
        program = ctypes.c_void_p()
        self._check(rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), SOURCE_NAME, 0, None, None))
        failed = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
        size = ctypes.c_size_t()
        if failed:
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        self._check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        code = ctypes.create_string_buffer(size.value)
        self._check(rtc.nvrtcGetCUBIN(program, code))
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
        self.module, self.functions = ctypes.c_void_p(), {}
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(self.module), code))
        for name in names:
            self.functions[name] = ctypes.c_void_p()
            self._check(self.cuda.cuModuleGetFunction(ctypes.byref(self.functions[name]), self.module, name.encode()))

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError(f'nvrtc: a CUDA call failed with code {code}')

    def launch(self, name, grid, block, *args):
        """Runs the function name on a grid of blocks (three numbers) of threads (three numbers per block). A tensor is passed as the pointer
        to its data, None as a null pointer, an integer as an int and a float as a float. An argument made with ctypes is passed as it is."""
        if min(grid) < 1:
            return
        values = []
        for x in args:
            if isinstance(x, torch.Tensor):
                if not x.is_contiguous():
                    raise ValueError(f'nvrtc: {name} got a tensor that is not contiguous')
                values.append(ctypes.c_void_p(x.data_ptr()))
            elif x is None:
                values.append(ctypes.c_void_p(None))
            elif isinstance(x, (bool, int)):
                values.append(ctypes.c_int(int(x)))
            elif isinstance(x, float):
                values.append(ctypes.c_float(x))
            else:
                values.append(x)
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in values])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self.cuda.cuLaunchKernel(self.functions[name], *grid, *block, 0, stream, pointers, None))
