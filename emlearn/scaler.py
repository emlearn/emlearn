"""
Feature scaling transformers
============================

Convert fitted scikit-learn linear feature scalers into self-contained C99 code.
"""

import os.path
import subprocess
import tempfile

import numpy

from . import cgen, common

SUPPORTED_TRANSFORMERS = (
    'StandardScaler',
    'MinMaxScaler',
    'RobustScaler',
)


def _format_float32(value) -> str:
    """Format a finite float32 value as an exact round-trippable C99 float literal."""
    with numpy.errstate(over='ignore', under='ignore'):
        val = numpy.float32(value)
    if not numpy.isfinite(val):
        raise ValueError(f'Non-finite float32 parameter: {value!r}')
    if val == 0.0:
        val = numpy.float32(0.0)
    return f'{float(val):.8e}f'


def _validate_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, numpy.bool_)):
        raise ValueError(f"Expected boolean for '{name}', got {value!r}")
    return bool(value)


def _validate_vector(values, n_features: int, name: str) -> numpy.ndarray:
    arr = numpy.asarray(values, dtype=numpy.float64)
    if arr.ndim != 1 or arr.shape[0] != n_features:
        raise ValueError(
            f"Expected '{name}' to have shape ({n_features},), got {arr.shape}"
        )
    if not numpy.all(numpy.isfinite(arr)):
        raise ValueError(f"Parameter '{name}' must contain only finite values")
    return arr


def _to_float32_checked(arr: numpy.ndarray, name: str) -> numpy.ndarray:
    with numpy.errstate(over='ignore', under='ignore'):
        out = arr.astype(numpy.float32)
    if not numpy.all(numpy.isfinite(out)):
        raise ValueError(f"Parameter '{name}' overflows float32")
    return out


def _invert_scale_checked(scale_arr: numpy.ndarray, name: str) -> numpy.ndarray:
    if numpy.any(scale_arr == 0.0):
        raise ValueError(f"Parameter '{name}' must not contain zeros")
    with numpy.errstate(over='ignore', under='ignore'):
        inv = 1.0 / scale_arr
        inv32 = inv.astype(numpy.float32)
    if not numpy.all(numpy.isfinite(inv)):
        raise ValueError(f"Inverse of '{name}' is not finite")
    if not numpy.all(numpy.isfinite(inv32)) or numpy.any(inv32 == 0.0):
        raise ValueError(f"Inverse of '{name}' overflows or underflows float32")
    return inv32


def _extract_params(estimator, kind: str):
    """Extract validated affine parameters from a fitted sklearn scaler."""
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(estimator)

    n_features = getattr(estimator, 'n_features_in_', None)
    if (
        not isinstance(n_features, (int, numpy.integer))
        or isinstance(n_features, bool)
        or n_features < 1
    ):
        raise ValueError(f'Expected positive integer n_features_in_, got {n_features!r}')
    n_features = int(n_features)

    center = None
    scale = None
    bias = 0.0
    clip_range = None

    if kind == 'StandardScaler':
        with_mean = _validate_bool(estimator.with_mean, 'with_mean')
        with_std = _validate_bool(estimator.with_std, 'with_std')
        if with_mean:
            center = _to_float32_checked(
                _validate_vector(estimator.mean_, n_features, 'mean_'),
                'mean_',
            )
        if with_std:
            scale = _invert_scale_checked(
                _validate_vector(estimator.scale_, n_features, 'scale_'),
                'scale_',
            )
    elif kind == 'RobustScaler':
        with_centering = _validate_bool(estimator.with_centering, 'with_centering')
        with_scaling = _validate_bool(estimator.with_scaling, 'with_scaling')
        if with_centering:
            center = _to_float32_checked(
                _validate_vector(estimator.center_, n_features, 'center_'),
                'center_',
            )
        if with_scaling:
            scale = _invert_scale_checked(
                _validate_vector(estimator.scale_, n_features, 'scale_'),
                'scale_',
            )
    elif kind == 'MinMaxScaler':
        clip = _validate_bool(estimator.clip, 'clip')
        feature_range = estimator.feature_range
        if not isinstance(feature_range, (tuple, list, numpy.ndarray)) or len(feature_range) != 2:
            raise ValueError(f'Expected 2-element feature_range, got {feature_range!r}')
        low, high = float(feature_range[0]), float(feature_range[1])
        if not (numpy.isfinite(low) and numpy.isfinite(high)) or low >= high:
            raise ValueError(f'Invalid feature_range: {feature_range!r}')
        with numpy.errstate(over='ignore', under='ignore'):
            low32 = float(numpy.float32(low))
            high32 = float(numpy.float32(high))
        if not (numpy.isfinite(low32) and numpy.isfinite(high32)) or low32 >= high32:
            raise ValueError(f'feature_range is not representable in float32: {feature_range!r}')

        center = _to_float32_checked(
            _validate_vector(estimator.data_min_, n_features, 'data_min_'),
            'data_min_',
        )
        data_max = _to_float32_checked(
            _validate_vector(estimator.data_max_, n_features, 'data_max_'),
            'data_max_',
        )
        scale_arr = _validate_vector(estimator.scale_, n_features, 'scale_')
        scale = _to_float32_checked(scale_arr, 'scale_')
        if numpy.any((scale_arr != 0.0) & (scale == 0.0)):
            raise ValueError("Parameter 'scale_' underflows float32")
        # Validate min_ as well so corrupted fitted state is rejected.
        _validate_vector(estimator.min_, n_features, 'min_')

        bias = low32
        with numpy.errstate(over='ignore', under='ignore'):
            span = data_max - center
            upper_out = span * scale + numpy.float32(bias)
        if not numpy.all(numpy.isfinite(span)):
            raise ValueError('Feature span (data_max_ - data_min_) overflows float32')
        if not numpy.all(numpy.isfinite(upper_out)):
            raise ValueError('Scaled upper bound overflows float32')
        if clip:
            clip_range = (low32, high32)
    else:
        raise ValueError(f"Unsupported scaler type: '{kind}'")

    return n_features, center, scale, bias, clip_range


def _format_float32_array(name: str, values: numpy.ndarray) -> str:
    elements = ', '.join(_format_float32(v) for v in values)
    return f'static const float {name}[{len(values)}] = {{ {elements} }};'


def generate_c(
    n_features: int,
    name: str,
    center: numpy.ndarray = None,
    scale: numpy.ndarray = None,
    bias: float = 0.0,
    clip_range=None,
) -> str:
    """Generate a self-contained C99 header implementing a per-feature affine scaler."""
    cgen.assert_valid_identifier(name)
    if n_features < 1:
        raise ValueError(f'n_features must be >= 1, got {n_features}')

    guard = f'EML_SCALER_{name.upper()}_H'
    declarations = []
    body_lines = ['        float v = features[i];']

    if center is not None:
        if len(center) != n_features:
            raise ValueError(f'center length {len(center)} does not match n_features {n_features}')
        center_name = f'{name}_center'
        declarations.append(_format_float32_array(center_name, center))
        body_lines.append(f'        v = v - {center_name}[i];')
    if scale is not None:
        if len(scale) != n_features:
            raise ValueError(f'scale length {len(scale)} does not match n_features {n_features}')
        scale_name = f'{name}_scale'
        declarations.append(_format_float32_array(scale_name, scale))
        body_lines.append(f'        v = v * {scale_name}[i];')
    if bias != 0.0:
        body_lines.append(f'        v = v + {_format_float32(bias)};')
    if clip_range is not None:
        clip_min = _format_float32(clip_range[0])
        clip_max = _format_float32(clip_range[1])
        body_lines.append(f'        if (v < {clip_min}) {{')
        body_lines.append(f'            v = {clip_min};')
        body_lines.append(f'        }} else if (v > {clip_max}) {{')
        body_lines.append(f'            v = {clip_max};')
        body_lines.append('        }')
    body_lines.append('        out[i] = v;')

    decls_block = '\n\n'.join(declarations)
    if decls_block:
        decls_block += '\n\n'
    body_block = '\n'.join(body_lines)

    return f"""// !!! This file is generated by emlearn !!!

#ifndef {guard}
#define {guard}

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

{decls_block}static inline int
{name}_transform(const float *features, int32_t features_length,
                 float *out, int32_t out_length)
{{
    if (!features || !out) {{
        return -1;
    }}
    if (features_length != {n_features} || out_length != {n_features}) {{
        return -2;
    }}

    for (int32_t i = 0; i < {n_features}; i++) {{
{body_block}
    }}

    return 0;
}}

#ifdef __cplusplus
}}
#endif

#endif // {guard}
"""


class Wrapper:
    """Python wrapper around a converted C99 feature scaler."""

    def __init__(self, estimator, method=None, dtype=None, kind=None):
        if method is None:
            method = 'inline'
        if method != 'inline':
            raise ValueError(f"Unsupported inference method '{method}'. Supported: 'inline'")

        if dtype is None:
            dtype = 'float'
        if dtype != 'float':
            raise ValueError(f"Unsupported dtype '{dtype}'. Supported: 'float'")

        if kind is None:
            kind = type(estimator).__name__

        self.method = method
        self.dtype = dtype
        self.kind = kind
        (
            self.n_features,
            self._center,
            self._scale,
            self._bias,
            self._clip_range,
        ) = _extract_params(estimator, kind)

        self._temp_dir = None
        self._bin_path = None

    def save(self, name=None, file=None) -> str:
        """Generate C99 header code for the feature scaler."""
        if name is None:
            if file is None:
                raise ValueError('Either name or file must be provided')
            name = os.path.splitext(os.path.basename(file))[0]

        code = generate_c(
            n_features=self.n_features,
            name=name,
            center=self._center,
            scale=self._scale,
            bias=self._bias,
            clip_range=self._clip_range,
        )
        if file:
            with open(file, 'w') as f:
                f.write(code)
        return code

    def _build_transformer(self):
        if self._bin_path is not None:
            return

        name = 'myscaler'
        self._temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        out_dir = self._temp_dir.name
        header_path = os.path.join(out_dir, f'{name}.h')
        src_path = os.path.join(out_dir, f'{name}.c')

        self.save(name=name, file=header_path)

        driver = f"""
#include <stdio.h>
#include "{name}.h"

#define N_FEATURES {self.n_features}
static float features[N_FEATURES];
static float out[N_FEATURES];

int main(void) {{
    while (1) {{
        for (int32_t i = 0; i < N_FEATURES; i++) {{
            int ret = fscanf(stdin, " %f", &features[i]);
            if (i == 0 && ret == EOF) {{
                return 0;
            }}
            if (ret != 1) {{
                return 1;
            }}
            if (i < N_FEATURES - 1) {{
                int sep = fgetc(stdin);
                if (sep != ',') {{
                    return 2;
                }}
            }}
        }}
        if ({name}_transform(features, N_FEATURES, out, N_FEATURES) != 0) {{
            return 3;
        }}
        for (int32_t i = 0; i < N_FEATURES; i++) {{
            if (i > 0) {{
                putchar(',');
            }}
            printf("%.9g", (double)out[i]);
        }}
        putchar('\\n');
    }}
}}
"""
        with open(src_path, 'w') as f:
            f.write(driver)

        self._bin_path = common.compile_executable(
            src_path, out_dir=out_dir, name=name, include_dirs=[out_dir]
        )

    def transform(self, X) -> numpy.ndarray:
        """Transform feature rows using the compiled generated C code."""
        X = common.check_array(X)
        if X.shape[1] != self.n_features:
            raise ValueError(
                f'Expected {self.n_features} features, got {X.shape[1]}'
            )

        self._build_transformer()

        stdin = '\n'.join(
            ','.join(f'{float(v):.9g}' for v in row)
            for row in X
        )
        stdout = subprocess.check_output(
            [self._bin_path],
            input=stdin,
            encoding='utf8',
            universal_newlines=True,
        )

        rows = []
        for line in stdout.splitlines():
            if line:
                rows.append([float(tok) for tok in line.split(',')])

        out = numpy.asarray(rows, dtype=numpy.float32)
        assert out.shape == (len(X), self.n_features), (out.shape, X.shape)
        return out
