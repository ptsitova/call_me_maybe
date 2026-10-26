class CustomParseError(Exception):
    """
    One error type for every input/output/parsing failure.

    The pipeline deliberately converts ALL structural problems —
    missing files, malformed JSON, schema violations, unwritable
    output — into this single exception, so main() needs exactly two
    handlers: one per-prompt (skip and continue) and one top-level
    (clean message, exit 1). No traceback ever reaches the user.
    """

    pass
