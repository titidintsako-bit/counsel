from counsel.quote import QuoteError, canonical_citation, slice_offsets, verify_quote

SOURCE = (
    "35. Arrested, detained and accused persons.—(1) Every accused person has the right "
    "to a fair trial, which includes the right— (a) to be informed of the charge with "
    "sufficient detail to answer it; (b) to have adequate time and facilities to prepare "
    "a defence; (c) to a public trial before an ordinary court;"
)


def test_verbatim_quote_is_accepted():
    check = verify_quote(SOURCE, "to be informed of the charge with sufficient detail to answer it;")
    assert check.ok and check.exact and check.reason == "verbatim"


def test_whitespace_difference_is_accepted_but_not_exact():
    check = verify_quote(SOURCE, "to be informed of the charge\nwith sufficient detail to answer it;")
    assert check.ok and not check.exact
    assert check.reason == "whitespace_only"


def test_fabricated_quote_is_rejected():
    fake = "to be informed promptly of the charge in a language the accused understands"
    check = verify_quote(SOURCE, fake)
    assert not check.ok
    assert check.reason == "mismatch"


def test_near_miss_is_still_a_mismatch():
    # The single most dangerous failure mode: a plausible but altered statute.
    altered = "to be informed of the charge with sufficient detail to answer to it;"
    assert not verify_quote(SOURCE, altered).ok


def test_slice_offsets_round_trip():
    start = SOURCE.index("to a public trial")
    end = SOURCE.index(";", start) + 1
    assert slice_offsets(SOURCE, start, end) == "to a public trial before an ordinary court;"


def test_invalid_span_raises():
    try:
        slice_offsets(SOURCE, 10, 5)
    except QuoteError:
        return
    raise AssertionError("expected QuoteError")


def test_canonical_citation():
    assert canonical_citation("Constitution of the Republic of South Africa, 1996",
                              "35", "1(a)") == \
        "Constitution of the Republic of South Africa, 1996, s 35(1(a))"
