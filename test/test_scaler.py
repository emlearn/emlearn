import os
import subprocess
import tempfile

import numpy
import numpy.testing
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

import emlearn
from emlearn.common import compile_executable


def make_mixed_scale_dataset(n_samples=30, seed=42):
    """Deterministic multi-feature dataset with mixed scales, sign, zero, and constant column."""
    rng = numpy.random.default_rng(seed)
    X = numpy.column_stack([
        rng.normal(0.0, 1.0, size=n_samples),
        rng.normal(-50.0, 10.0, size=n_samples),
        rng.normal(1000.0, 250.0, size=n_samples),
        rng.normal(0.0, 1e-4, size=n_samples),
        numpy.full(n_samples, 5.0),  # constant feature
        numpy.zeros(n_samples),       # zero constant feature
    ])
    X[0, 0] = 0.0
    return X


SCALER_CASES = {
    'StandardScaler-default': lambda: StandardScaler(),
    'StandardScaler-no-mean': lambda: StandardScaler(with_mean=False),
    'StandardScaler-no-std': lambda: StandardScaler(with_std=False),
    'StandardScaler-identity': lambda: StandardScaler(with_mean=False, with_std=False),
    'MinMaxScaler-default': lambda: MinMaxScaler(),
    'MinMaxScaler-neg1-1': lambda: MinMaxScaler(feature_range=(-1, 1)),
    'MinMaxScaler-custom-range': lambda: MinMaxScaler(feature_range=(2.5, 7.5)),
    'MinMaxScaler-clip': lambda: MinMaxScaler(clip=True),
    'MinMaxScaler-neg1-1-clip': lambda: MinMaxScaler(feature_range=(-1, 1), clip=True),
    'RobustScaler-default': lambda: RobustScaler(),
    'RobustScaler-no-center': lambda: RobustScaler(with_centering=False),
    'RobustScaler-no-scale': lambda: RobustScaler(with_scaling=False),
    'RobustScaler-identity': lambda: RobustScaler(with_centering=False, with_scaling=False),
    'RobustScaler-custom-quantiles': lambda: RobustScaler(quantile_range=(10.0, 90.0)),
    'RobustScaler-unit-variance': lambda: RobustScaler(unit_variance=True),
}


@pytest.mark.parametrize('case_name', SCALER_CASES.keys())
def test_scaler_matches_sklearn(case_name):
    X_train = make_mixed_scale_dataset(n_samples=30, seed=42)
    # Include values outside the training range to check unclipped and clipped behavior.
    X_test = numpy.vstack([
        X_train[:10],
        numpy.array([
            [-10.0, -200.0, -500.0, -1e-3, 5.0, 0.0],
            [10.0, 100.0, 3000.0, 1e-3, 6.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]),
    ])

    scaler = SCALER_CASES[case_name]().fit(X_train)
    cscaler = emlearn.convert(scaler, method='inline')

    expected = scaler.transform(X_test)
    actual = cscaler.transform(X_test)

    assert actual.shape == expected.shape
    assert actual.dtype == numpy.float32
    # float32 arithmetic vs sklearn float64 reference (single-precision eps ~ 1.2e-7)
    numpy.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('factory', [StandardScaler, MinMaxScaler, RobustScaler])
def test_scaler_single_feature(factory):
    X_train = numpy.array([[-10.0], [-2.5], [0.0], [3.0], [15.0]])
    X_test = numpy.array([[-20.0], [0.0], [4.5], [25.0]])

    scaler = factory().fit(X_train)
    cscaler = emlearn.convert(scaler)

    expected = scaler.transform(X_test)
    actual = cscaler.transform(X_test)
    assert actual.shape == expected.shape
    numpy.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('factory', [StandardScaler, MinMaxScaler, RobustScaler])
def test_scaler_float32_input_and_large_offset(factory):
    # Centered around 1e5 so x * inv_scale + offset suffers catastrophic cancellation, while
    # exact-in-float32 centers let (x - center) * scale match float64 to float32 precision.
    offsets = numpy.array([[-4.0, -2.0, -1.0], [-2.0, -1.0, -0.5], [0.0, 0.0, 0.0], [2.0, 1.0, 0.5], [4.0, 2.0, 1.0]])
    X = (numpy.float32(1e5) + offsets.astype(numpy.float32)).astype(numpy.float64)

    scaler = factory().fit(X)
    expected = scaler.transform(X)
    cscaler = emlearn.convert(scaler)

    actual = cscaler.transform(X.astype(numpy.float32))
    assert actual.dtype == numpy.float32
    numpy.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_scaler_very_small_scale_precision():
    # Regression guard against fixed-decimal "%.6f" formatting rounding small scales to 0.0f.
    X = numpy.array([
        [0.0, 0.0],
        [1e7, 1e-7],
        [2e7, 2e-7],
        [3e7, 3e-7],
    ])
    for factory in (StandardScaler, MinMaxScaler, RobustScaler):
        scaler = factory().fit(X)
        cscaler = emlearn.convert(scaler)
        expected = scaler.transform(X)
        actual = cscaler.transform(X)
        numpy.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_scaler_minmax_clip_and_unclipped_behavior():
    X_train = numpy.array([[0.0, 10.0], [10.0, 20.0]])
    X_out = numpy.array([[-5.0, 5.0], [15.0, 30.0]])

    unclipped = emlearn.convert(MinMaxScaler(feature_range=(-1.0, 1.0), clip=False).fit(X_train))
    clipped = emlearn.convert(MinMaxScaler(feature_range=(-1.0, 1.0), clip=True).fit(X_train))

    numpy.testing.assert_allclose(unclipped.transform(X_out), [[-2.0, -2.0], [2.0, 3.0]], atol=1e-6)
    numpy.testing.assert_allclose(clipped.transform(X_out), [[-1.0, -1.0], [1.0, 1.0]], atol=1e-6)


def test_scaler_save_file_and_identifier_validation():
    X = numpy.array([[1.0, 2.0], [3.0, 6.0]])
    cscaler = emlearn.convert(StandardScaler().fit(X))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'my_scaler.h')
        code = cscaler.save(file=path)
        assert os.path.exists(path)
        with open(path, 'r') as f:
            assert f.read() == code
        assert '#ifndef EML_SCALER_MY_SCALER_H' in code
        assert 'my_scaler_transform(' in code
        assert 'my_scaler_center[2]' in code
        assert 'my_scaler_scale[2]' in code

    with pytest.raises(ValueError):
        cscaler.save()
    with pytest.raises(ValueError):
        cscaler.save(name='bad-name')
    with pytest.raises(ValueError):
        cscaler.save(name='for')


def test_scaler_identity_emits_no_parameter_arrays():
    X = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    code = emlearn.convert(StandardScaler(with_mean=False, with_std=False).fit(X)).save(name='id_scaler')
    assert 'id_scaler_center' not in code
    assert 'id_scaler_scale' not in code
    assert 'id_scaler_transform(' in code


def test_scaler_generated_c_api_safety_and_nonfinite():
    X_train = numpy.array([[0.0, 10.0], [10.0, 20.0]])
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0), clip=True).fit(X_train)
    code = emlearn.convert(scaler).save(name='test_mm')

    driver = r"""
    #include <math.h>
    #include <stdio.h>
    #include "test_mm.h"

    int main(void) {
        float x[2] = { -5.0f, 30.0f };
        float out[2] = { 0.0f, 0.0f };

        if (test_mm_transform(NULL, 2, out, 2) != -1) return 1;
        if (test_mm_transform(x, 2, NULL, 2) != -1) return 2;
        if (test_mm_transform(x, 1, out, 2) != -2) return 3;
        if (test_mm_transform(x, 3, out, 2) != -2) return 4;
        if (test_mm_transform(x, 2, out, 1) != -2) return 5;
        if (test_mm_transform(x, 2, out, 3) != -2) return 6;

        // Normal transform
        if (test_mm_transform(x, 2, out, 2) != 0) return 7;
        if (fabsf(out[0] - (-1.0f)) > 1e-6f) return 8;
        if (fabsf(out[1] - 1.0f) > 1e-6f) return 9;

        // In-place transform (out == features)
        float inplace[2] = { 5.0f, 15.0f };
        if (test_mm_transform(inplace, 2, inplace, 2) != 0) return 10;
        if (fabsf(inplace[0]) > 1e-6f || fabsf(inplace[1]) > 1e-6f) return 11;

        // Non-finite handling: NaN preserved, +/-inf clipped to feature_range
        float nonfin[2] = { NAN, INFINITY };
        if (test_mm_transform(nonfin, 2, out, 2) != 0) return 12;
        if (!isnan(out[0])) return 13;
        if (fabsf(out[1] - 1.0f) > 1e-6f) return 14;

        float neginf[2] = { -INFINITY, 15.0f };
        if (test_mm_transform(neginf, 2, out, 2) != 0) return 15;
        if (fabsf(out[0] - (-1.0f)) > 1e-6f) return 16;

        return 0;
    }
    """

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, 'test_mm.h'), 'w') as f:
            f.write(code)
        src_path = os.path.join(tmpdir, 'driver.c')
        with open(src_path, 'w') as f:
            f.write(driver)
        bin_path = compile_executable(src_path, out_dir=tmpdir, name='driver', include_dirs=[tmpdir])
        result = subprocess.run([bin_path], check=False)
        assert result.returncode == 0, f'C safety check failed with code {result.returncode}'


def test_scaler_unfitted_and_unsupported_options():
    X = numpy.array([[1.0, 2.0], [3.0, 4.0]])

    for factory in (StandardScaler, MinMaxScaler, RobustScaler):
        with pytest.raises(NotFittedError):
            emlearn.convert(factory())

    fitted = StandardScaler().fit(X)
    with pytest.raises(ValueError):
        emlearn.convert(fitted, method='loadable')
    with pytest.raises(ValueError):
        emlearn.convert(fitted, dtype='int16')
    with pytest.raises(ValueError):
        emlearn.convert(fitted, dtype='double')


def test_scaler_invalid_transform_inputs():
    X = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    cscaler = emlearn.convert(StandardScaler().fit(X))

    with pytest.raises(ValueError):
        cscaler.transform(numpy.array([[1.0, 2.0, 3.0]]))
    with pytest.raises(ValueError):
        cscaler.transform(numpy.empty((0, 2)))
    with pytest.raises(ValueError):
        cscaler.transform(numpy.array([[1.0, numpy.nan]]))
    with pytest.raises(ValueError):
        cscaler.transform(numpy.array([[1.0, numpy.inf]]))


def test_scaler_invalid_fitted_parameters():
    X = numpy.array([[1.0, 2.0], [3.0, 4.0]])

    # Zero scale in StandardScaler / RobustScaler
    for factory in (StandardScaler, RobustScaler):
        s = factory().fit(X)
        s.scale_ = numpy.array([1.0, 0.0])
        with pytest.raises(ValueError, match='must not contain zeros'):
            emlearn.convert(s)

    # Non-finite fitted parameters
    s_nan = StandardScaler().fit(X)
    s_nan.mean_ = numpy.array([numpy.nan, 0.0])
    with pytest.raises(ValueError, match='finite'):
        emlearn.convert(s_nan)

    s_inf = MinMaxScaler().fit(X)
    s_inf.data_min_ = numpy.array([numpy.inf, 0.0])
    with pytest.raises(ValueError, match='finite'):
        emlearn.convert(s_inf)

    # Float32 overflow / underflow when inverting scale_
    s_tiny = StandardScaler().fit(X)
    s_tiny.scale_ = numpy.array([1e-40, 1.0])
    with pytest.raises(ValueError, match='float32'):
        emlearn.convert(s_tiny)

    s_huge = StandardScaler().fit(X)
    s_huge.scale_ = numpy.array([1e50, 1.0])
    with pytest.raises(ValueError, match='float32'):
        emlearn.convert(s_huge)

    # Float32 overflow in center and MinMaxScaler scale_ underflow
    s_big_mean = StandardScaler().fit(X)
    s_big_mean.mean_ = numpy.array([1e40, 0.0])
    with pytest.raises(ValueError, match='overflows float32'):
        emlearn.convert(s_big_mean)

    mm_tiny_scale = MinMaxScaler().fit(X)
    mm_tiny_scale.scale_ = numpy.array([1e-50, 1.0])
    with pytest.raises(ValueError, match='underflows float32'):
        emlearn.convert(mm_tiny_scale)

    # Intermediate float32 span overflow (data_min_ and data_max_ are individually finite)
    mm_span_overflow = MinMaxScaler().fit(numpy.array([[-3e38], [3e38]]))
    with pytest.raises(ValueError, match='overflows float32'):
        emlearn.convert(mm_span_overflow)

    # Mismatched parameter length
    s_mismatch = RobustScaler().fit(X)
    s_mismatch.center_ = numpy.array([1.0])
    with pytest.raises(ValueError, match='shape'):
        emlearn.convert(s_mismatch)

    # Zero n_features_in_
    s_empty = StandardScaler().fit(X)
    s_empty.n_features_in_ = 0
    with pytest.raises(ValueError, match='n_features_in_'):
        emlearn.convert(s_empty)

    # Invalid MinMaxScaler feature_range / clip
    mm_bad_range = MinMaxScaler().fit(X)
    mm_bad_range.feature_range = (2.0, 1.0)
    with pytest.raises(ValueError, match='feature_range'):
        emlearn.convert(mm_bad_range)

    mm_bad_clip = MinMaxScaler().fit(X)
    mm_bad_clip.clip = 'yes'
    with pytest.raises(ValueError, match='boolean'):
        emlearn.convert(mm_bad_clip)

    # Non-bool flags
    s_bad_flag = StandardScaler().fit(X)
    s_bad_flag.with_mean = 1
    with pytest.raises(ValueError, match='boolean'):
        emlearn.convert(s_bad_flag)
