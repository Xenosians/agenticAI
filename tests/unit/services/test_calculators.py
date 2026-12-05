"""Trusted calculators, slice 1 (owner decision 4 Dec 2026, 12:52; provisional reading 5 Dec 2026).

"Trusted calculators: code turns units, dates, sums and comparisons into exact values from your words and the tool
readings, and the answer states the figures it used. The model only decides what to compute."

Live baseline (5 Dec 08:12-08:17): "What is 15% of 64 GB?" took 141.8 s (132 s of broad routing) and "How many days
are there from 5 December 2026 to 20 January 2027?" took 135.7 s and answered 87 days (it is 46). A request that is
entirely a calculation the code fully understands is answered by code, exactly; anything else returns None and goes
the normal way, unchanged.
"""
from datetime import date

import pytest

from services.calculators import exact_calculation

TODAY = date(2026, 12, 5)


def answer(text):
    result = exact_calculation(text, today=TODAY)
    return None if result is None else result.answer


@pytest.mark.parametrize("request_text,expected", [
    ("What is 2+2?", "2 + 2 = 4"),
    ("calculate 12 * (3 + 4)", "12 × (3 + 4) = 84"),
    ("what's 10 / 4", "10 ÷ 4 = 2.5"),
    ("What is 10 / 3?", "10 ÷ 3 ≈ 3.333333"),
    ("2^10", "2^10 = 1,024"),
    ("what is -5 + 3", "-5 + 3 = -2"),
    ("What is 1024 x 3?", "1,024 × 3 = 3,072"),
    ("how much is 7 minus 9 times 2", "7 - 9 × 2 = -11"),
    ("What is 0.1 + 0.2?", "0.1 + 0.2 = 0.3"),
])
def test_arithmetic_is_exact_and_shows_the_expression(request_text, expected):
    assert answer(request_text) == expected


@pytest.mark.parametrize("request_text,expected", [
    ("What is 15% of 64 GB?", "15% of 64 GB = 9.6 GB (64 × 15 ÷ 100)"),
    ("what is 15 percent of 64GB", "15% of 64 GB = 9.6 GB (64 × 15 ÷ 100)"),
    ("20% of 2 hours", "20% of 2 hours = 0.4 hours (2 × 20 ÷ 100)"),
    ("What is 12.5% of 80?", "12.5% of 80 = 10 (80 × 12.5 ÷ 100)"),
])
def test_a_percentage_of_a_quantity(request_text, expected):
    assert answer(request_text) == expected


@pytest.mark.parametrize("request_text,expected", [
    ("What is 371.5 GiB as a percentage of 512 GiB?", "371.5 GiB is ≈ 72.558594% of 512 GiB (371.5 ÷ 512 × 100)"),
    ("what percentage of 512 GiB is 128 GiB", "128 GiB is 25% of 512 GiB (128 ÷ 512 × 100)"),
    ("30 is what percent of 120?", "30 is 25% of 120 (30 ÷ 120 × 100)"),
    ("What is 1 TiB as a percentage of 2048 GiB?", "1 TiB is 50% of 2,048 GiB (1,024 GiB ÷ 2,048 GiB × 100)"),
])
def test_one_quantity_as_a_percentage_of_another(request_text, expected):
    assert answer(request_text) == expected


@pytest.mark.parametrize("request_text,expected", [
    ("Convert 3072 MiB to GiB.", "3,072 MiB = 3 GiB (1 GiB = 1,024 MiB)"),
    ("how many MB is 2 GB", "2 GB = 2,000 MB (1 GB = 1,000 MB)"),
    ("1.5 TB in GiB", "1.5 TB ≈ 1,396.983862 GiB (1 TB = 10^12 bytes, 1 GiB = 2^30 bytes)"),
    ("convert 90 minutes to hours", "90 minutes = 1.5 hours (1 hour = 60 minutes)"),
    ("How many seconds are in 3 days?", "3 days = 259,200 seconds (1 day = 86,400 seconds)"),
    ("512 GiB minus 371.5 GiB", "512 GiB - 371.5 GiB = 140.5 GiB"),
    ("4 GB + 512 MB", "4 GB + 512 MB = 4.512 GB (1 GB = 1,000 MB)"),
    ("2 hours + 30 minutes", "2 hours + 30 minutes = 2.5 hours (1 hour = 60 minutes)"),
])
def test_units_convert_with_the_factor_stated(request_text, expected):
    assert answer(request_text) == expected


@pytest.mark.parametrize("request_text,expected", [
    ("How many days are there from 5 December 2026 to 20 January 2027?",
     "From 5 December 2026 to 20 January 2027 is 46 days."),
    ("days between 2026-12-05 and 2027-01-20", "From 5 December 2026 to 20 January 2027 is 46 days."),
    ("How many days from January 20, 2027 to Dec 5th 2026?",
     "From 20 January 2027 to 5 December 2026 is -46 days (the second date is earlier)."),
    ("How many days until 31 December 2026?", "From today (5 December 2026) to 31 December 2026 is 26 days."),
    ("What date is 90 days after 5 December 2026?", "90 days after 5 December 2026 is Friday 5 March 2027."),
    ("what date is 10 days before 2027-01-03", "10 days before 3 January 2027 is Thursday 24 December 2026."),
    ("What date is 30 days from today?", "30 days after today (5 December 2026) is Monday 4 January 2027."),
    ("What day of the week is 1 January 2027?", "1 January 2027 is a Friday."),
    ("How many weeks from 5 December 2026 to 20 January 2027?",
     "From 5 December 2026 to 20 January 2027 is 6 weeks and 4 days (46 days)."),
])
def test_dates_are_counted_by_the_calendar(request_text, expected):
    assert answer(request_text) == expected


@pytest.mark.parametrize("request_text", [
    "What is the status of SUP-27?",                      # not a calculation
    "Create 2 VMs with 4 GB of memory",                   # a request, not a sum
    "what is 5",                                          # nothing to compute
    "what is 1.1.1.1",                                    # an address
    "what is 192.168.1.0/24?",                            # a network
    "what is 5/12/2026",                                  # an ambiguous date, not 5 ÷ 12 ÷ 2026
    "what is 2026-12-05",                                 # a date, not 2026 - 12 - 5
    "How many days until 05/12/2026?",                    # day/month order unknown
    "What is 1,5 + 2?",                                   # a decimal comma
    "What is 1,024 x 3?",                                 # a comma: thousands or decimals depends on the locale
    "What is 1.024 x 3?",                                 # 1.024 is 1024 in Indonesian notation
    "101-102",                                            # a range or a key, not obviously a subtraction
    "10/12",                                              # a date or a fraction
    "convert 100 Mb to MB",                               # megabits: bit rates are not handled
    "what is 10 Gb + 2 Gb",                               # gigabits
    "what is 64gb + 2gb",                                 # gigabytes or gigabits: not stated
    "how many days until 20 January",                     # no year
    "convert 3 months to days",                           # months have no fixed length
    "A disk has 512 GiB and 371.5 GiB is used. How much is free?",  # a word problem (slice 2)
    "What is 15% of the disk?",                            # a value Janus would have to read
    "What is 4 GB + 8 GB RAM",                             # an unknown word
    "what is 64 GB + 2",                                   # a size plus a bare number
    "what is 2 GB * 3 GB",                                 # square bytes
    "convert 5 GB to hours",                               # different kinds of unit
    "9" * 40 + " + 1",                                     # an oversized number
    "what is 2^100000",                                    # an unbounded power
    "",
])
def test_anything_not_fully_understood_goes_the_normal_way(request_text):
    assert exact_calculation(request_text, today=TODAY) is None


def test_division_by_zero_is_stated_not_guessed():
    assert answer("What is 5 / 0?") == "5 ÷ 0 has no value: it divides by zero."


def test_the_result_records_the_kind_and_needs_no_model():
    result = exact_calculation("What is 15% of 64 GB?", today=TODAY)
    assert result.kind == "percentage_of"
    assert result.value == "9.6 GB"


def test_long_input_is_not_parsed():
    assert exact_calculation("what is " + " + ".join(["1"] * 200), today=TODAY) is None
