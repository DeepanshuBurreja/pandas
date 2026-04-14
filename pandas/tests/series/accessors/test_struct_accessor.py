import re

import pytest

from pandas import (
    ArrowDtype,
    DataFrame,
    Index,
    Series,
)
import pandas._testing as tm

pa = pytest.importorskip("pyarrow")
pc = pytest.importorskip("pyarrow.compute")


def test_struct_accessor_dtypes():
    ser = Series(
        [],
        dtype=ArrowDtype(
            pa.struct(
                [
                    ("int_col", pa.int64()),
                    ("string_col", pa.string()),
                    (
                        "struct_col",
                        pa.struct(
                            [
                                ("int_col", pa.int64()),
                                ("float_col", pa.float64()),
                            ]
                        ),
                    ),
                ]
            )
        ),
    )
    actual = ser.struct.dtypes
    expected = Series(
        [
            ArrowDtype(pa.int64()),
            ArrowDtype(pa.string()),
            ArrowDtype(
                pa.struct(
                    [
                        ("int_col", pa.int64()),
                        ("float_col", pa.float64()),
                    ]
                )
            ),
        ],
        index=Index(["int_col", "string_col", "struct_col"]),
    )
    tm.assert_series_equal(actual, expected)


def test_struct_accessor_field():
    index = Index([-100, 42, 123])
    ser = Series(
        [
            {"rice": 1.0, "maize": -1, "wheat": "a"},
            {"rice": 2.0, "maize": 0, "wheat": "b"},
            {"rice": 3.0, "maize": 1, "wheat": "c"},
        ],
        dtype=ArrowDtype(
            pa.struct(
                [
                    ("rice", pa.float64()),
                    ("maize", pa.int64()),
                    ("wheat", pa.string()),
                ]
            )
        ),
        index=index,
    )
    by_name = ser.struct.field("maize")
    by_name_expected = Series(
        [-1, 0, 1],
        dtype=ArrowDtype(pa.int64()),
        index=index,
        name="maize",
    )
    tm.assert_series_equal(by_name, by_name_expected)

    by_index = ser.struct.field(2)
    by_index_expected = Series(
        ["a", "b", "c"],
        dtype=ArrowDtype(pa.string()),
        index=index,
        name="wheat",
    )
    tm.assert_series_equal(by_index, by_index_expected)


def test_struct_accessor_field_with_invalid_name_or_index():
    ser = Series([], dtype=ArrowDtype(pa.struct([("field", pa.int64())])))

    with pytest.raises(ValueError, match="name_or_index must be an int, str,"):
        ser.struct.field(1.1)


def test_struct_accessor_explode():
    index = Index([-100, 42, 123])
    ser = Series(
        [
            {"painted": 1, "snapping": {"sea": "green"}},
            {"painted": 2, "snapping": {"sea": "leatherback"}},
            {"painted": 3, "snapping": {"sea": "hawksbill"}},
        ],
        dtype=ArrowDtype(
            pa.struct(
                [
                    ("painted", pa.int64()),
                    ("snapping", pa.struct([("sea", pa.string())])),
                ]
            )
        ),
        index=index,
    )
    actual = ser.struct.explode()
    expected = DataFrame(
        {
            "painted": Series([1, 2, 3], index=index, dtype=ArrowDtype(pa.int64())),
            "snapping": Series(
                [{"sea": "green"}, {"sea": "leatherback"}, {"sea": "hawksbill"}],
                index=index,
                dtype=ArrowDtype(pa.struct([("sea", pa.string())])),
            ),
        },
    )
    tm.assert_frame_equal(actual, expected)


def test_struct_accessor_explode_recursive():
    index = Index([-100, 42, 123])
    ser = Series(
        [
            {"version": 1, "project": "pandas", "bar": {"a": [1, 2, 3], "b": 10}},
            {"version": 2, "project": "pandas", "bar": {"a": [1, 2], "b": 20}},
            {"version": 1, "project": "numpy", "bar": {"a": [1], "b": 30}},
        ],
        dtype=ArrowDtype(
            pa.struct(
                [
                    ("version", pa.int64()),
                    ("project", pa.string()),
                    ("bar", pa.struct([("a", pa.list_(pa.int64())), ("b", pa.int64())])),
                ]
            )
        ),
        index=index,
    )

    actual = ser.struct.explode(recursive=True)
    expected = DataFrame(
        {
            "version": Series([1, 2, 1], index=index, dtype=ArrowDtype(pa.int64())),
            "project": Series(
                ["pandas", "pandas", "numpy"], index=index, dtype=ArrowDtype(pa.string())
            ),
            "bar_a": Series(
                [[1, 2, 3], [1, 2], [1]],
                index=index,
                dtype=ArrowDtype(pa.list_(pa.int64())),
            ),
            "bar_b": Series([10, 20, 30], index=index, dtype=ArrowDtype(pa.int64())),
        },
    )
    tm.assert_frame_equal(actual, expected)


def test_struct_accessor_explode_recursive_separator():
    index = Index([-100, 42])
    ser = Series(
        [
            {"bar": {"a": 1, "b": "x"}},
            {"bar": {"a": 2, "b": "y"}},
        ],
        dtype=ArrowDtype(
            pa.struct(
                [("bar", pa.struct([("a", pa.int64()), ("b", pa.string())]))]
            )
        ),
        index=index,
    )

    actual_default = ser.struct.explode(recursive=True)
    expected_default = DataFrame(
        {
            "bar_a": Series([1, 2], index=index, dtype=ArrowDtype(pa.int64())),
            "bar_b": Series(["x", "y"], index=index, dtype=ArrowDtype(pa.string())),
        },
    )
    tm.assert_frame_equal(actual_default, expected_default)

    actual_dot = ser.struct.explode(recursive=True, separator=".")
    expected_dot = DataFrame(
        {
            "bar.a": Series([1, 2], index=index, dtype=ArrowDtype(pa.int64())),
            "bar.b": Series(["x", "y"], index=index, dtype=ArrowDtype(pa.string())),
        },
    )
    tm.assert_frame_equal(actual_dot, expected_dot)

    actual_slash = ser.struct.explode(recursive=True, separator="/")
    expected_slash = DataFrame(
        {
            "bar/a": Series([1, 2], index=index, dtype=ArrowDtype(pa.int64())),
            "bar/b": Series(["x", "y"], index=index, dtype=ArrowDtype(pa.string())),
        },
    )
    tm.assert_frame_equal(actual_slash, expected_slash)


def test_struct_accessor_explode_recursive_separator_raises():
    ser = Series([{"a": 1}], dtype=ArrowDtype(pa.struct([("a", pa.int64())])))

    with pytest.raises(
        TypeError, match="'separator' must be a string when recursive=True, got NoneType"
    ):
        ser.struct.explode(recursive=True, separator=None)


def test_struct_accessor_explode_recursive_bytes_field_names():
    arrow_type = pa.struct(
        [
            (b"bytes_field", pa.int64()),
            ("nested", pa.struct([(b"bytes_nested", pa.string())])),
        ]
    )
    index = Index([-100, 42])
    nested_data = pa.StructArray.from_arrays(
        [pa.array(["x", "y"])],
        fields=[pa.field(b"bytes_nested", pa.string())],
    )
    data = pa.StructArray.from_arrays(
        [pa.array([1, 2]), nested_data],
        fields=[
            pa.field(b"bytes_field", pa.int64()),
            pa.field("nested", pa.struct([(b"bytes_nested", pa.string())])),
        ],
    )
    ser = Series(data, dtype=ArrowDtype(arrow_type), index=index)

    actual = ser.struct.explode(recursive=True)
    expected = DataFrame(
        {
            "bytes_field": Series([1, 2], index=index, dtype=ArrowDtype(pa.int64())),
            "nested_bytes_nested": Series(
                ["x", "y"], index=index, dtype=ArrowDtype(pa.string())
            ),
        }
    )
    tm.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("recursive", [False, True])
def test_struct_accessor_explode_empty_struct(recursive):
    arrow_type = pa.struct([])
    ser = Series(pa.array([], type=arrow_type), dtype=ArrowDtype(arrow_type))

    actual = ser.struct.explode(recursive=recursive)
    expected = DataFrame(index=ser.index)
    tm.assert_frame_equal(actual, expected)


def test_struct_accessor_explode_recursive_empty_series_nested_struct():
    arrow_type = pa.struct([("a", pa.int64()), ("b", pa.struct([("c", pa.string())]))])
    ser = Series(pa.array([], type=arrow_type), dtype=ArrowDtype(arrow_type))

    actual = ser.struct.explode(recursive=True)
    expected = DataFrame(
        {
            "a": Series([], index=ser.index, dtype=ArrowDtype(pa.int64())),
            "b_c": Series([], index=ser.index, dtype=ArrowDtype(pa.string())),
        },
        index=ser.index,
    )
    tm.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "invalid",
    [
        pytest.param(Series([1, 2, 3], dtype="int64"), id="int64"),
        pytest.param(
            Series(["a", "b", "c"], dtype="string[pyarrow]"), id="string-pyarrow"
        ),
    ],
)
def test_struct_accessor_api_for_invalid(invalid):
    with pytest.raises(
        AttributeError,
        match=re.escape(
            "Can only use the '.struct' accessor with 'struct[pyarrow]' dtype, "
            f"not {invalid.dtype}."
        ),
    ):
        invalid.struct


@pytest.mark.parametrize(
    ["indices", "name"],
    [
        (0, "int_col"),
        ([1, 2], "str_col"),
        (pc.field("int_col"), "int_col"),
        ("int_col", "int_col"),
        (b"string_col", b"string_col"),
        ([b"string_col"], "string_col"),
    ],
)
def test_struct_accessor_field_expanded(indices, name):
    arrow_type = pa.struct(
        [
            ("int_col", pa.int64()),
            (
                "struct_col",
                pa.struct(
                    [
                        ("int_col", pa.int64()),
                        ("float_col", pa.float64()),
                        ("str_col", pa.string()),
                    ]
                ),
            ),
            (b"string_col", pa.string()),
        ]
    )

    data = pa.array([], type=arrow_type)
    ser = Series(data, dtype=ArrowDtype(arrow_type))
    expected = pc.struct_field(data, indices)
    result = ser.struct.field(indices)
    tm.assert_equal(result.array._pa_array.combine_chunks(), expected)
    assert result.name == name
