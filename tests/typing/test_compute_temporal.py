import datetime as dt

from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc

from pyarrow import lib
from typing_extensions import assert_type


def test_temporal_rounding_and_conversions():
    ts = pa.array([dt.datetime(2024, 5, 1, 12, 30)])
    ts_scalar = ts[0]
    col = pc.field("ts")
    assert_type(
        pc.ceil_temporal(ts, 15, "minute", week_starts_monday=True),
        pa.TimestampArray[Literal["us"]],
    )
    assert_type(pc.floor_temporal(ts_scalar, 1, "day"), pa.TimestampScalar[Literal["us"]])
    assert_type(pc.round_temporal(col, 1, "hour"), pc.Expression)
    assert_type(pc.cast(ts, pa.int64()), pa.Array[pa.Scalar[lib.Int64Type]])
    assert_type(pc.cast(ts_scalar, pa.int64()), pa.Scalar[lib.Int64Type])
    assert_type(
        pc.cast(pa.chunked_array([ts]), pa.int64()), pa.ChunkedArray[pa.Scalar[lib.Int64Type]]
    )
    assert_type(pc.strftime(ts, "%Y-%m-%d"), pa.StringArray)
    assert_type(pc.strftime(ts_scalar, "%H:%M"), pa.StringScalar)
    assert_type(pc.strftime(col, "%Y"), pc.Expression)
    assert_type(pc.strptime(pa.array(["2024-05-01"]), "%Y-%m-%d", "s"), pa.TimestampArray)
    assert_type(pc.strptime(pa.scalar("2024-05-01"), "%Y-%m-%d", "us"), pa.TimestampScalar)
    assert_type(pc.strptime(col, "%Y-%m-%d", "ns", error_is_null=True), pc.Expression)
    pc.ceil_temporal(ts, 1, "century")  # E: no-matching-overload
    pc.strptime(pa.array(["2024"]), "%Y", "day")  # E: no-matching-overload


def test_temporal_component_extraction():
    ts = pa.array([dt.datetime(2024, 5, 1, 12, 30)])
    ts_scalar = ts[0]
    dates = pa.array([dt.date(2024, 5, 1)])
    times = pa.array([dt.time(12, 30)])
    col = pc.field("ts")
    assert_type(pc.day(ts), pa.Int64Array)
    assert_type(pc.day(ts_scalar), pa.Int64Scalar)
    assert_type(pc.day(col), pc.Expression)
    assert_type(pc.day_of_week(dates, count_from_zero=False, week_start=1), pa.Int64Array)
    assert_type(pc.day_of_week(ts_scalar), pa.Int64Scalar)
    assert_type(pc.day_of_year(ts), pa.Int64Array)
    assert_type(pc.hour(times), pa.Int64Array)
    assert_type(pc.hour(ts_scalar), pa.Int64Scalar)
    assert_type(pc.hour(col), pc.Expression)
    assert_type(pc.is_dst(ts), pa.BooleanArray)
    assert_type(pc.is_dst(ts_scalar), pa.BooleanScalar)
    assert_type(pc.iso_week(ts), pa.Int64Array)
    assert_type(pc.iso_year(ts_scalar), pa.Int64Scalar)
    assert_type(pc.is_leap_year(dates), pa.BooleanArray)
    assert_type(pc.is_leap_year(dates[0]), pa.BooleanScalar)
    assert_type(pc.microsecond(ts), pa.Int64Array)
    assert_type(pc.millisecond(ts), pa.Int64Array)
    assert_type(pc.minute(ts), pa.Int64Array)
    assert_type(pc.month(dates), pa.Int64Array)
    assert_type(pc.nanosecond(times), pa.Int64Array)
    assert_type(pc.quarter(dates), pa.Int64Array)
    assert_type(pc.second(times), pa.Int64Array)
    assert_type(pc.subsecond(ts), pa.DoubleArray)
    assert_type(pc.subsecond(ts_scalar), pa.DoubleScalar)
    assert_type(pc.subsecond(col), pc.Expression)
    assert_type(pc.us_week(ts), pa.Int64Array)
    assert_type(pc.us_year(ts), pa.Int64Array)
    assert_type(pc.year(ts), pa.Int64Array)
    assert_type(pc.week(ts, week_starts_monday=False), pa.Int64Array)
    assert_type(pc.week(ts_scalar), pa.Int64Scalar)
    assert_type(pc.year_month_day(dates), pa.StructArray)
    assert_type(pc.year_month_day(dates[0]), pa.StructScalar)
    assert_type(pc.year_month_day(col), pc.Expression)
    pc.day(pa.array([1]))  # E: no-matching-overload
    pc.is_dst(dates)  # E: no-matching-overload


def test_temporal_differences_and_timezones():
    start = pa.array([dt.datetime(2024, 5, 1)])
    end = pa.array([dt.datetime(2024, 5, 2)])
    col_a = pc.field("start")
    col_b = pc.field("end")
    assert_type(pc.days_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.days_between(col_a, col_b), pc.Expression)
    assert_type(pc.hours_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.minutes_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.seconds_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.milliseconds_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.microseconds_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.nanoseconds_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(
        pc.weeks_between(start, end, count_from_zero=False), pa.Int64Scalar | pa.Int64Array
    )
    assert_type(pc.quarters_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(pc.years_between(start, end), pa.Int64Scalar | pa.Int64Array)
    assert_type(
        pc.month_day_nano_interval_between(start, end),
        pa.MonthDayNanoIntervalScalar | pa.MonthDayNanoIntervalArray,
    )
    assert_type(pc.month_day_nano_interval_between(col_a, col_b), pc.Expression)
    assert_type(pc.day_time_interval_between(col_a, col_b), pc.Expression)
    assert_type(pc.month_interval_between(col_a, col_b), pc.Expression)
    assert_type(
        pc.assume_timezone(start, "UTC", ambiguous="earliest", nonexistent="latest"),
        pa.TimestampArray,
    )
    assert_type(pc.assume_timezone(start[0], "UTC"), pa.TimestampScalar)
    assert_type(pc.assume_timezone(col_a, "UTC"), pc.Expression)
    assert_type(pc.local_timestamp(start), pa.TimestampArray)
    assert_type(pc.local_timestamp(start[0]), pa.TimestampScalar)
    assert_type(pc.local_timestamp(col_a), pc.Expression)
    pc.assume_timezone(start, "UTC", ambiguous="skip")  # E: no-matching-overload
    pc.assume_timezone(start, "UTC", nonexistent="skip")  # E: no-matching-overload
