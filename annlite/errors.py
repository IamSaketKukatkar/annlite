"""Exception types. The CLI turns each one into a one-line message and an exit code."""


class AnnliteError(Exception):
    """Base class for every error this package raises on purpose."""


class UsageError(AnnliteError):
    """The caller asked for something that makes no sense (bad parameter, wrong shape)."""


class DataError(AnnliteError):
    """An input file (vectors, ids, ground truth) is missing or malformed."""


class CorruptIndexError(AnnliteError):
    """An index file failed a checksum or a structural check."""
