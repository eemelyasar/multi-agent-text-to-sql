import math
import sqlglot


def normalize_sql(sql):

    try:

        return sqlglot.parse_one(
            sql,
            read="sqlite",
        ).sql(
            dialect="sqlite",
            normalize=True,
        )

    except Exception:

        return None


def exact_match(candidate_sql, reference_sql):

    candidate = normalize_sql(candidate_sql)
    reference = normalize_sql(reference_sql)

    return (
        candidate is not None
        and reference is not None
        and candidate == reference
    )


def values_equal(left, right):

    if left is None or right is None:

        return left is None and right is None

    if isinstance(left, bool) or isinstance(right, bool):

        return type(left) is type(right) and left == right

    if isinstance(left, int) and isinstance(right, int):

        return left == right

    if isinstance(left, (int, float)) and isinstance(
        right, (int, float)
    ):

        return math.isclose(
            left,
            right,
            rel_tol=1e-9,
            abs_tol=1e-6,
        )

    return (
        type(left) is type(right)
        and left == right
    )


def rows_equal(left, right):

    return (
        len(left) == len(right)
        and all(
            values_equal(a, b)
            for a, b in zip(left, right)
        )
    )


def valid_result(result):

    if not result.get("success"):

        return False

    if result.get("truncated"):

        return False

    columns = result.get("columns")
    rows = result.get("rows")

    if not isinstance(columns, list):

        return False

    if not isinstance(rows, list):

        return False

    return all(
        isinstance(row, (list, tuple))
        and len(row) == len(columns)
        for row in rows
    )


def compare_results(
    candidate,
    reference,
    ordered=False,
):

    if not valid_result(candidate):

        return False

    if not valid_result(reference):

        return False

    if len(candidate["columns"]) != len(
        reference["columns"]
    ):

        return False

    left = candidate["rows"]
    right = reference["rows"]

    if len(left) != len(right):

        return False

    if ordered:

        return all(
            rows_equal(a, b)
            for a, b in zip(left, right)
        )

    # Fast exact comparison preserving duplicate rows.

    from collections import Counter

    try:

        if Counter(map(tuple, left)) == Counter(
            map(tuple, right)
        ):

            return True

    except TypeError:

        pass

    # Tolerance-aware comparison for small local results.

    if len(left) > 2000:

        raise ValueError(
            "Large non-exact result requires "
            "dataset-specific comparison."
        )

    adjacency = [
        [
            j
            for j, other in enumerate(right)
            if rows_equal(row, other)
        ]
        for row in left
    ]

    matches = {}

    def assign(i, visited):

        for j in adjacency[i]:

            if j in visited:

                continue

            visited.add(j)

            if j not in matches or assign(
                matches[j], visited
            ):

                matches[j] = i

                return True

        return False

    return all(
        assign(i, set())
        for i in sorted(
            range(len(left)),
            key=lambda i: len(adjacency[i]),
        )
    )
