import ctypes
import re

import numpy as np

_PTR = ctypes.c_void_p
_ENTRY = [ctypes.POINTER(ctypes.c_int64)]
_MESSAGE = 1024


def contiguous(array):
    """``array`` in C order, copied only if needed. Unlike
    ``np.ascontiguousarray``, a 0-d array stays 0-d."""
    return array if array.flags.c_contiguous else array.copy(order="C")


class OperationError(RuntimeError):
    """An operation returned a nonzero status. ``code`` is the fortad code."""

    def __init__(self, message, code=5):
        super().__init__(message)
        self.code = code


class InvalidInput(OperationError, ValueError):
    """Code 1: the inputs violate the operation's preconditions."""


class NotConverged(OperationError):
    """Code 2: an iteration did not reach its tolerance."""


class Singular(OperationError):
    """Code 3: a matrix or linearisation is singular."""


class DerivativeUnavailable(OperationError):
    """Code 4: the value exists but the derivative is undefined there."""


_HEADERS = ("fortad.op.v1", "fortad.op.v2")

# The fortad status codes of every operation's C entry points.
OK, INVALID_INPUT, NOT_CONVERGED, SINGULAR, DERIVATIVE_UNAVAILABLE, INTERNAL = range(6)
_ERRORS = {INVALID_INPUT: InvalidInput, NOT_CONVERGED: NotConverged,
           SINGULAR: Singular, DERIVATIVE_UNAVAILABLE: DerivativeUnavailable}


def error_for(code, message):
    """The exception for a nonzero status ``code``."""
    return _ERRORS.get(code, OperationError)(message, code)


def load(path):
    """The shared library at ``path``."""
    return Library(path)


class Library:
    def __init__(self, path):
        self.path = str(path)
        self._dll = ctypes.CDLL(self.path)

    def op(self, name):
        """The operation ``name``, described by its ``<name>_describe``."""
        return Operation(self._dll, name)


class _Arg:
    def __init__(self, role, name, dims):
        self.role = role
        self.name = name
        # Fortran extents, first axis first.
        self.dims = [d.strip() for d in _split(dims)] if dims else []


def _split(dims):
    parts, depth, start = [], 0, 0
    for k, c in enumerate(dims):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(dims[start:k])
            start = k + 1
    parts.append(dims[start:])
    return parts


_EXTENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED = re.compile(r"^[A-Za-z0-9_+\-*/() ]+$")


class Operation:
    """One operation: call it for the value, or use ``jvp`` and ``vjp``."""

    def __init__(self, dll, name):
        self.name = name
        self._dll = dll
        describe = getattr(dll, name + "_describe")
        describe.restype = ctypes.c_int
        describe.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                             ctypes.POINTER(ctypes.c_size_t)]
        required = ctypes.c_size_t()
        describe(None, 0, ctypes.byref(required))
        buffer = ctypes.create_string_buffer(required.value)
        if describe(buffer, required.value, ctypes.byref(required)) != 0:
            raise OperationError(f"{name}_describe failed")
        self.description = buffer.value.decode()
        self._parse(self.description)
        self._value = self._entry(dll, "value", 2)
        self._jvp = self._entry(dll, "jvp", 4)
        self._vjp = self._entry(dll, "vjp", 3)

    def _parse(self, text):
        lines = text.strip().splitlines()
        if not lines or lines[0] not in _HEADERS or lines[-1] != "end":
            raise OperationError(f"{self.name}: not a fortad.op.v1 or v2 description")
        # v2 entry points take a CUDA stream before the message buffer.
        self._streamed = lines[0] == "fortad.op.v2"
        self.device = "cpu"
        self.version = "0"
        self.status = None
        self.ints, self.inputs, self.outputs = [], [], []
        self.fixed = set()
        self.fixed_outputs = set()
        fixed = set()
        for line in lines[1:-1]:
            words = line.split(None, 3)
            if words[0] == "version":
                self.version = words[1]
            elif words[0] == "int":
                self.ints.append(words[1])
            elif words[0] == "status":
                self.status = words[1]
            elif words[0] == "fixed":
                fixed.add(words[1])
            elif words[0] == "device":
                self.device = words[1]
            elif words[0] in ("in", "out"):
                arg = _Arg(words[0], words[1], words[3] if len(words) > 3 else "")
                (self.inputs if words[0] == "in" else self.outputs).append(arg)
        self.fixed = fixed & {a.name for a in self.inputs}
        self.fixed_outputs = fixed & {a.name for a in self.outputs}
        unknown = fixed - self.fixed - self.fixed_outputs
        if unknown:
            raise OperationError(f"{self.name}: fixed {sorted(unknown)} is neither "
                                 "an input nor an output")
        if self.device not in ("cpu", "cuda") or (self.device == "cuda") != self._streamed:
            raise OperationError(f"{self.name}: device {self.device} with {lines[0]}")

    def _entry(self, dll, kind, n_pointer_lists):
        function = getattr(dll, f"{self.name}_{kind}")
        function.restype = ctypes.c_int
        stream = [_PTR] if self._streamed else []
        function.argtypes = (_ENTRY + [ctypes.POINTER(_PTR)]*n_pointer_lists + stream +
                             [ctypes.c_char_p, ctypes.c_size_t])
        return function

    def __repr__(self):
        args = ", ".join(a.name for a in self.inputs)
        outs = ", ".join(a.name for a in self.outputs)
        return (f"<fortad operation {self.name}({args}) -> ({outs}), version {self.version}"
                f"{', cuda' if self.device == 'cuda' else ''}>")

    # Shapes ---------------------------------------------------------------

    def bind(self, inputs, ints=None):
        """Integer arguments, from ``ints`` and the extents of ``inputs``."""
        return self.bind_shapes([np.shape(x) for x in inputs], ints)

    def bind_shapes(self, shapes, ints=None):
        """Integer arguments, from ``ints`` and the input shapes ``shapes``."""
        values = dict(ints or {})
        unknown = set(values) - set(self.ints)
        if unknown:
            raise TypeError(f"{self.name}: no integer argument {sorted(unknown)}")
        if len(shapes) != len(self.inputs):
            raise TypeError(f"{self.name} takes {len(self.inputs)} inputs, "
                            f"got {len(shapes)}")
        shapes = [tuple(s) for s in shapes]
        for arg, given in zip(self.inputs, shapes):
            shape = given[::-1]
            if len(shape) != len(arg.dims):
                raise ValueError(f"{self.name}: input {arg.name} has rank "
                                 f"{len(arg.dims)}, got shape {given}")
            for extent, size in zip(arg.dims, shape):
                if _EXTENT.match(extent) and extent in self.ints:
                    if values.setdefault(extent, size) != size:
                        raise ValueError(f"{self.name}: {extent} is {values[extent]} "
                                         f"but {arg.name} has extent {size}")
        missing = [n for n in self.ints if n not in values]
        if missing:
            raise TypeError(f"{self.name}: pass {missing} as keywords")
        for arg, given in zip(self.inputs, shapes):
            want = self.shape(arg, values)
            if given != want:
                raise ValueError(f"{self.name}: input {arg.name} needs shape {want}, "
                                 f"got {given}")
        return values

    def shape(self, arg, ints):
        """Python shape of ``arg``: the Fortran extents, reversed."""
        extents = []
        for extent in arg.dims:
            if not _ALLOWED.match(extent):
                raise OperationError(f"{self.name}: cannot evaluate extent {extent!r}")
            extents.append(int(eval(extent, {"__builtins__": {}}, dict(ints))))
        return tuple(extents[::-1])

    def output_shapes(self, ints):
        return [self.shape(arg, ints) for arg in self.outputs]

    # Calls ----------------------------------------------------------------

    def _call(self, function, ints, *groups, on_error="raise", results=()):
        """Call an entry point. With ``on_error="nan"`` a failure fills
        ``results`` with NaN instead of raising."""
        if self.device != "cpu":
            raise TypeError(f"{self.name} runs on {self.device}; call it with device "
                            "arrays through fortad.warp or fortad.torch")
        status, message = self._raw(function, ints,
                                    [[a.ctypes.data for a in g] for g in groups], None)
        if status != 0:
            if on_error == "nan":
                for array in results:
                    array[...] = np.nan
                return
            raise error_for(status, message or f"{self.name}: status {status}")

    def _raw(self, function, ints, groups, stream):
        int_array = (ctypes.c_int64*max(1, len(self.ints)))(*[ints[n] for n in self.ints])
        lists = [(_PTR*max(1, len(g)))(*g) for g in groups]
        message = ctypes.create_string_buffer(_MESSAGE)
        extra = [stream] if self._streamed else []
        status = function(int_array, *lists, *extra, message, _MESSAGE)
        return status, message.value.decode()

    def launch(self, kind, ints, *pointers, stream=None):
        """Call the entry point ``kind`` ("value", "jvp" or "vjp") with raw
        addresses: one list of pointers per argument group, in the order of
        the C entry point, and, for a CUDA operation, the ``cudaStream_t``
        ``stream`` as an integer (None: the default stream). A CUDA call
        only queues the work on the stream. Returns the status and message."""
        function = {"value": self._value, "jvp": self._jvp, "vjp": self._vjp}[kind]
        return self._raw(function, ints, pointers, stream)

    @staticmethod
    def _array(value, name):
        array = np.asarray(value)
        if array.dtype != np.float64:
            raise TypeError(f"{name} must be float64, got {array.dtype}")
        if not array.flags.c_contiguous:
            # A copy here would be hidden; the caller decides.
            raise ValueError(f"{name} must be C-contiguous; make a contiguous copy")
        return array

    def _outputs(self, ints):
        return [np.empty(s) for s in self.output_shapes(ints)]

    def value(self, inputs, ints=None, out=None, on_error="raise"):
        """Outputs, as a list, for ``inputs`` in declaration order. With
        ``out``, the outputs are written into those arrays."""
        inputs = [self._array(v, a.name) for v, a in zip(inputs, self.inputs)]
        ints = self.bind(inputs, ints)
        if out is None:
            outputs = self._outputs(ints)
        else:
            outputs = [self._array(o, a.name) for o, a in zip(out, self.outputs)]
            for o, s, a in zip(outputs, self.output_shapes(ints), self.outputs):
                if o.shape != s or not o.flags.writeable:
                    raise ValueError(f"{self.name}: output {a.name} needs a writable "
                                     f"array of shape {s}")
        self._call(self._value, ints, inputs, outputs, on_error=on_error, results=outputs)
        return outputs

    def __call__(self, *inputs, on_error="raise", **ints):
        outputs = self.value(inputs, ints, on_error=on_error)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def jvp(self, inputs, tangents, ints=None, on_error="raise"):
        """``(outputs, output_tangents)`` for input ``tangents``. The tangent
        of a fixed input is None or zero."""
        inputs = [self._array(v, a.name) for v, a in zip(inputs, self.inputs)]
        ints = self.bind(inputs, ints)
        tangents = list(tangents)
        for k, (x, a) in enumerate(zip(inputs, self.inputs)):
            if a.name not in self.fixed:
                continue
            if tangents[k] is not None and np.any(np.asarray(tangents[k]) != 0):
                raise DerivativeUnavailable(f"{self.name}: {a.name} is a fixed input "
                                            "and has no derivative",
                                            DERIVATIVE_UNAVAILABLE)
            tangents[k] = np.zeros_like(x)
        tangents = [self._array(t, a.name + " tangent") for t, a in zip(tangents, self.inputs)]
        for t, x, a in zip(tangents, inputs, self.inputs):
            if t.shape != x.shape:
                raise ValueError(f"{self.name}: tangent of {a.name} has shape {t.shape}")
        outputs = self._outputs(ints)
        output_tangents = self._outputs(ints)
        self._call(self._jvp, ints, inputs, tangents, outputs, output_tangents,
                   on_error=on_error, results=[*outputs, *output_tangents])
        # The operation need not write the tangent of a fixed output.
        for t, a in zip(output_tangents, self.outputs):
            if a.name in self.fixed_outputs:
                t[...] = 0
        return outputs, output_tangents

    def vjp(self, inputs, cotangents, ints=None, on_error="raise"):
        """Input cotangents, summed over outputs, for output ``cotangents``,
        and None for a fixed input."""
        inputs = [self._array(v, a.name) for v, a in zip(inputs, self.inputs)]
        ints = self.bind(inputs, ints)
        cotangents = [self._array(c, a.name + " cotangent")
                      for c, a in zip(cotangents, self.outputs)]
        if len(cotangents) != len(self.outputs):
            raise TypeError(f"{self.name}: one cotangent per output")
        for k, (c, s, a) in enumerate(zip(cotangents, self.output_shapes(ints),
                                          self.outputs)):
            if c.shape != s:
                raise ValueError(f"{self.name}: cotangent of {a.name} needs shape {s}")
            if a.name in self.fixed_outputs:
                if np.any(c != 0):
                    raise DerivativeUnavailable(f"{self.name}: {a.name} is a fixed output "
                                                "and has no derivative",
                                                DERIVATIVE_UNAVAILABLE)
                cotangents[k] = np.zeros_like(c)
        adjoints = [np.empty_like(x) for x in inputs]
        self._call(self._vjp, ints, inputs, cotangents, adjoints,
                   on_error=on_error, results=adjoints)
        return [None if a.name in self.fixed else x for x, a in zip(adjoints, self.inputs)]

    def differentiable(self):
        """One flag per input: False for a fixed input."""
        return [a.name not in self.fixed for a in self.inputs]

    def differentiable_outputs(self):
        """One flag per output: False for a fixed output, such as an error
        estimate."""
        return [a.name not in self.fixed_outputs for a in self.outputs]
