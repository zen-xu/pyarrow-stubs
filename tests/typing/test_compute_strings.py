import pyarrow as pa
import pyarrow.compute as pc

from pyarrow import lib
from typing_extensions import assert_type


def test_character_predicates():
    words = pa.array(["A", "b", None])
    word = words[0]
    col = pc.field("word")
    assert_type(pc.ascii_is_alnum(words), pa.BooleanArray)
    assert_type(pc.ascii_is_alpha(word), pa.BooleanScalar)
    assert_type(pc.ascii_is_decimal(words), pa.BooleanArray)
    assert_type(pc.ascii_is_lower(col), pc.Expression)
    assert_type(pc.ascii_is_printable(words), pa.BooleanArray)
    assert_type(pc.ascii_is_space(word), pa.BooleanScalar)
    assert_type(pc.ascii_is_upper(col), pc.Expression)
    assert_type(pc.ascii_is_title(words), pa.BooleanArray)
    assert_type(pc.utf8_is_alnum(word), pa.BooleanScalar)
    assert_type(pc.utf8_is_alpha(words), pa.BooleanArray)
    assert_type(pc.utf8_is_decimal(col), pc.Expression)
    assert_type(pc.utf8_is_digit(words), pa.BooleanArray)
    assert_type(pc.utf8_is_lower(word), pa.BooleanScalar)
    assert_type(pc.utf8_is_numeric(words), pa.BooleanArray)
    assert_type(pc.utf8_is_printable(col), pc.Expression)
    assert_type(pc.utf8_is_space(words), pa.BooleanArray)
    assert_type(pc.utf8_is_upper(word), pa.BooleanScalar)
    assert_type(pc.utf8_is_title(col), pc.Expression)
    assert_type(pc.string_is_ascii(words), pa.BooleanArray)
    pc.ascii_is_alpha(pa.array([1]))  # E: no-matching-overload


def test_case_padding_and_trimming():
    words = pa.array([" abc", "def-"])
    word = words[0]
    col = pc.field("word")
    assert_type(pc.ascii_capitalize(word), pa.StringScalar)
    assert_type(pc.ascii_lower(words), pa.StringArray)
    assert_type(pc.ascii_reverse(col), pc.Expression)
    assert_type(pc.ascii_swapcase(words), pa.StringArray)
    assert_type(pc.ascii_title(word), pa.StringScalar)
    assert_type(pc.ascii_upper(words), pa.StringArray)
    assert_type(pc.utf8_capitalize(col), pc.Expression)
    assert_type(pc.utf8_lower(word), pa.StringScalar)
    assert_type(pc.utf8_reverse(words), pa.StringArray)
    assert_type(pc.utf8_swapcase(col), pc.Expression)
    assert_type(pc.utf8_title(words), pa.StringArray)
    assert_type(pc.utf8_upper(word), pa.StringScalar)
    assert_type(pc.ascii_center(words, 8, "-"), pa.StringArray)
    assert_type(pc.ascii_lpad(word, 3), pa.StringScalar)
    assert_type(pc.ascii_rpad(col, 3), pc.Expression)
    assert_type(pc.utf8_center(words, 8, lean_left_on_odd_padding=False), pa.StringArray)
    assert_type(pc.utf8_lpad(col, 5), pc.Expression)
    assert_type(pc.utf8_rpad(word, 5), pa.StringScalar)
    assert_type(pc.utf8_zero_fill(words, 5, "0"), pa.StringArray)
    assert_type(pc.utf8_zero_fill(word, 5), pa.StringScalar)
    assert_type(pc.utf8_zfill(col, 5), pc.Expression)
    assert_type(pc.ascii_ltrim(words, " "), pa.StringArray)
    assert_type(pc.ascii_rtrim(word, "-"), pa.StringScalar)
    assert_type(pc.ascii_trim(col, "-"), pc.Expression)
    assert_type(pc.utf8_ltrim(word, " "), pa.StringScalar)
    assert_type(pc.utf8_rtrim(col, "-"), pc.Expression)
    assert_type(pc.utf8_trim(words, "-"), pa.StringArray)
    assert_type(pc.ascii_ltrim_whitespace(col), pc.Expression)
    assert_type(pc.ascii_rtrim_whitespace(words), pa.StringArray)
    assert_type(pc.ascii_trim_whitespace(word), pa.StringScalar)
    assert_type(pc.utf8_ltrim_whitespace(words), pa.StringArray)
    assert_type(pc.utf8_rtrim_whitespace(word), pa.StringScalar)
    assert_type(pc.utf8_trim_whitespace(col), pc.Expression)
    pc.utf8_center(words, "wide")  # E: no-matching-overload


def test_binary_and_string_slicing():
    data = pa.array([b"abc", b"def"])
    large = pa.array(["abc"], type=pa.large_string())
    words = pa.array(["abc", "def"])
    assert_type(pc.binary_length(data), pa.Int32Array)
    assert_type(pc.binary_length(data[0]), pa.Int32Scalar)
    assert_type(pc.binary_length(large), pa.Int64Array)
    assert_type(pc.binary_length(large[0]), pa.Int64Scalar)
    assert_type(pc.utf8_length(words), pa.Int32Array)
    assert_type(pc.utf8_length(words[0]), pa.Int32Scalar)
    assert_type(pc.utf8_length(large), pa.Int64Array)
    assert_type(pc.utf8_length(large[0]), pa.Int64Scalar)
    assert_type(pc.binary_repeat(data, 3), pa.BinaryArray)
    assert_type(pc.binary_repeat(words[0], 2), pa.StringScalar)
    assert_type(pc.binary_reverse(data), pa.BinaryArray)
    assert_type(pc.binary_replace_slice(data, 1, 2, b"x"), pa.BinaryArray)
    assert_type(pc.binary_slice(data[0], 1, step=2), pa.BinaryScalar)
    assert_type(pc.utf8_slice_codeunits(large, 0, 2), pa.LargeStringArray)
    assert_type(pc.utf8_replace_slice(words[0], 1, 2, "x"), pa.StringScalar)
    assert_type(pc.replace_substring(words, "a", "b", max_replacements=2), pa.StringArray)
    assert_type(pc.replace_substring_regex(pc.field("x"), "[ab]", "-"), pc.Expression)
    pc.binary_reverse(words)  # E: no-matching-overload


def test_search_split_and_join():
    words = pa.array(["a:b", "c:d"])
    word = words[0]
    col = pc.field("text")
    assert_type(pc.count_substring(words, ":"), pa.Int32Array)
    assert_type(pc.count_substring_regex(word, "[ab]"), pa.Int32Scalar)
    assert_type(pc.find_substring(col, "a"), pc.Expression)
    assert_type(pc.find_substring_regex(words, "[a-z]"), pa.Int32Array)
    assert_type(pc.ends_with(word, "B", ignore_case=True), pa.BooleanScalar)
    assert_type(pc.starts_with(words, "a"), pa.BooleanArray)
    assert_type(pc.match_like(col, "a%"), pc.Expression)
    assert_type(pc.match_substring(words, ":"), pa.BooleanArray)
    assert_type(pc.match_substring_regex(word, "[ab]"), pa.BooleanScalar)
    assert_type(pc.extract_regex(words, "(?P<key>.+):"), pa.StructArray)
    assert_type(pc.extract_regex(word, "(?P<key>.+):"), pa.StructScalar)
    assert_type(pc.ascii_split_whitespace(word), pa.ListScalar[lib.StringType])
    assert_type(
        pc.utf8_split_whitespace(words, max_splits=1), pa.ListArray[pa.ListScalar[lib.StringType]]
    )
    parts = pc.split_pattern(words, ":", reverse=True)
    assert_type(parts, pa.ListArray[pa.ListScalar[lib.StringType]])
    assert_type(pc.split_pattern_regex(word, "[:;]"), pa.ListScalar[lib.StringType])
    assert_type(pc.binary_join(parts, "-"), pc.StringScalar | pc.StringArray)
    assert_type(
        pc.binary_join_element_wise(word, word, word, null_handling="skip"), pa.StringScalar
    )
    assert_type(pc.binary_join_element_wise(words, words, words), pa.StringArray)
    pc.match_like(words, 3)  # E: no-matching-overload
    pc.binary_join_element_wise(words, words, null_handling="drop")  # E: no-matching-overload
