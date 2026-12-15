import pyarrow as pa
import pyarrow.compute as pc

from typing_extensions import assert_type


def test_cast_options():
    options = pc.CastOptions(pa.int32(), allow_int_overflow=True, allow_time_truncate=False)
    assert_type(options.allow_int_overflow, bool)
    assert_type(options.allow_time_truncate, bool)
    assert_type(options.allow_time_overflow, bool)
    assert_type(options.allow_decimal_truncate, bool)
    assert_type(options.allow_float_truncate, bool)
    assert_type(options.allow_invalid_utf8, bool)
    options.allow_float_truncate = True
    assert_type(options.is_safe(), bool)
    assert_type(pc.CastOptions.safe(pa.float32()), pc.CastOptions)
    assert_type(pc.CastOptions.unsafe(), pc.CastOptions)
    assert_type(options.serialize(), pa.Buffer)
    assert_type(pc.FunctionOptions.deserialize(options.serialize()), pc.FunctionOptions)
    options.allow_invalid_utf8 = "yes"  # E: invalid-assignment
    pc.CastOptions("int32")  # E: invalid-argument-type
    pc.FunctionOptions.deserialize(b"raw")  # E: invalid-argument-type


def test_aggregate_and_ranking_options():
    options: list[pc.FunctionOptions] = [
        pc.ArraySortOptions("descending", null_placement="at_start"),
        pc.CountOptions(mode="all"),
        pc.CumulativeOptions(pa.scalar(2), skip_nulls=True),
        pc.CumulativeSumOptions(start=pa.scalar(0)),
        pc.ElementWiseAggregateOptions(skip_nulls=False),
        pc.IndexOptions(pa.scalar("needle")),
        pc.ModeOptions(n=3, min_count=2),
        pc.PairwiseOptions(period=2),
        pc.PartitionNthOptions(2, null_placement="at_start"),
        pc.PivotWiderOptions(["a", "b"], unexpected_key_behavior="raise"),
        pc.QuantileOptions(),
        pc.QuantileOptions([0.1, 0.9], interpolation="nearest"),
        pc.RandomOptions(initializer="system"),
        pc.RankOptions([("key", "descending")], null_placement=None, tiebreaker="dense"),
        pc.RankQuantileOptions("ascending", null_placement=None),
        pc.RoundBinaryOptions("half_to_odd"),
        pc.RoundOptions(2, "half_up"),
        pc.RoundToMultipleOptions(0.25, "towards_zero"),
        pc.ScalarAggregateOptions(min_count=2, skip_nulls=False),
        pc.SelectKOptions(3, [("key", "ascending")]),
        pc.SkewOptions(skip_nulls=False, biased=False),
        pc.SortOptions(),
        pc.SortOptions([("key", "ascending")], null_placement=None),
        pc.TDigestOptions([0.25, 0.75], delta=200, buffer_size=1000),
        pc.VarianceOptions(ddof=1, min_count=2),
        pc.WinsorizeOptions(0.1, 0.9),
    ]
    assert_type([opt.serialize() for opt in options], list[pa.Buffer])
    pc.QuantileOptions(0.5, interpolation="average")  # E: invalid-argument-type
    pc.RankOptions(tiebreaker="last")  # E: invalid-argument-type
    pc.RandomOptions(initializer="random")  # E: invalid-argument-type
    pc.SortOptions([("key", "asc")])  # E: invalid-argument-type
    pc.RoundOptions(round_mode="even")  # E: invalid-argument-type
    pc.ScalarAggregateOptions(False)  # E: too-many-positional-arguments


def test_temporal_and_string_options():
    options: list[pc.FunctionOptions] = [
        pc.AssumeTimezoneOptions("Europe/Paris", ambiguous="earliest", nonexistent="latest"),
        pc.DayOfWeekOptions(count_from_zero=False, week_start=7),
        pc.ExtractRegexOptions("(?P<key>[a-z]+)"),
        pc.ExtractRegexSpanOptions("(?P<key>[a-z]+)"),
        pc.JoinOptions("skip"),
        pc.JoinOptions("replace", null_replacement="n/a"),
        pc.MatchSubstringOptions("key", ignore_case=True),
        pc.PadOptions(8, "-", lean_left_on_odd_padding=False),
        pc.ReplaceSliceOptions(1, 3, "-"),
        pc.ReplaceSubstringOptions("a", "b", max_replacements=3),
        pc.RoundTemporalOptions(5, "minute", calendar_based_origin=True),
        pc.SliceOptions(2, step=3),
        pc.SplitOptions(max_splits=2, reverse=True),
        pc.SplitPatternOptions("::", max_splits=3),
        pc.StrftimeOptions("%Y", locale="C"),
        pc.StrptimeOptions("%Y", "ms", error_is_null=True),
        pc.TrimOptions(" \t"),
        pc.Utf8NormalizeOptions("NFKC"),
        pc.WeekOptions(week_starts_monday=False, first_week_is_fully_in_year=True),
        pc.ZeroFillOptions(8, "0"),
    ]
    assert_type([opt.serialize() for opt in options], list[pa.Buffer])
    pc.AssumeTimezoneOptions("UTC", ambiguous="skip")  # E: invalid-argument-type
    pc.JoinOptions("skip", null_replacement="?")  # E: invalid-argument-type
    pc.RoundTemporalOptions(unit="decade")  # E: invalid-argument-type
    pc.StrptimeOptions("%Y", "hour")  # E: invalid-argument-type
    pc.Utf8NormalizeOptions("nfc")  # E: invalid-argument-type


def test_nested_and_selection_options():
    options: list[pc.FunctionOptions] = [
        pc.DictionaryEncodeOptions("encode"),
        pc.FilterOptions("emit_null"),
        pc.InversePermutationOptions(max_index=10, output_type=pa.int32()),
        pc.ListFlattenOptions(recursive=True),
        pc.ListSliceOptions(0, 3, return_fixed_size_list=True),
        pc.MakeStructOptions(["key"], field_nullability=[False]),
        pc.MapLookupOptions(pa.scalar("key"), "last"),
        pc.NullOptions(nan_is_null=True),
        pc.RunEndEncodeOptions(pa.int16()),
        pc.ScatterOptions(max_index=10),
        pc.SearchSortedOptions(side="right"),
        pc.SetLookupOptions(pa.chunked_array([[1], [2]]), skip_nulls=True),
        pc.StructFieldOptions(["outer", "inner"]),
        pc.StructFieldOptions(pc.field("outer", "inner")),
        pc.TakeOptions(boundscheck=False),
    ]
    assert_type([opt.serialize() for opt in options], list[pa.Buffer])
    pc.SearchSortedOptions(side="middle")  # E: invalid-argument-type
    pc.MapLookupOptions(pa.scalar("key"), "any")  # E: invalid-argument-type
    pc.FilterOptions("keep")  # E: invalid-argument-type
    pc.MakeStructOptions(["key"], field_nullability=False)  # E: invalid-argument-type
    pc.SetLookupOptions([1, 2])  # E: invalid-argument-type
