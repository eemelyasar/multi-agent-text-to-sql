from evaluation.comparator import valid_result


def bird_execution_match(candidate, reference):

    """
    Replicates the official BIRD Mini-Dev
    set-based row comparison.

    Execution is performed separately by
    our read-only SQLite executor.
    """

    if not valid_result(candidate):

        return False

    if not valid_result(reference):

        return False

    return set(
        map(tuple, candidate["rows"])
    ) == set(
        map(tuple, reference["rows"])
    )
