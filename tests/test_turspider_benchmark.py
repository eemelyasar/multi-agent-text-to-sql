from turkish_benchmark.runner import turspider_match


def result(rows):

    return {
        "success": True,
        "truncated": False,
        "rows": rows,
    }


def test_exact_result():

    assert turspider_match(
        result([[1], [2]]),
        result([[1], [2]]),
    )


def test_order_matters():

    assert not turspider_match(
        result([[2], [1]]),
        result([[1], [2]]),
    )


def test_duplicates_matter():

    assert not turspider_match(
        result([[1], [1]]),
        result([[1]]),
    )


def test_null_values():

    assert turspider_match(
        result([[None]]),
        result([[None]]),
    )


def test_empty_results():

    assert turspider_match(
        result([]),
        result([]),
    )


def test_failed_query():

    assert not turspider_match(
        {"success": False},
        result([]),
    )


def test_truncated_result():

    assert not turspider_match(
        {
            "success": True,
            "truncated": True,
            "rows": [[1]],
        },
        result([[1]]),
    )


def test_numeric_difference():

    assert not turspider_match(
        result([[1.00001]]),
        result([[1.00002]]),
    )
