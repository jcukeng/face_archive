"""Error taxonomy.

Fail-fast on configuration/dependency errors; recoverable per-file errors are
recorded in the database and do not abort the pipeline.
"""


class FaceArchiveError(Exception):
    """Base class for all package errors."""


class ConfigError(FaceArchiveError):
    """Invalid or inconsistent configuration (fail-fast)."""


class DependencyError(FaceArchiveError):
    """Missing optional/required third-party dependency (fail-fast)."""


class EngineError(FaceArchiveError):
    """Face detection/embedding backend failure."""


class DatabaseError(FaceArchiveError):
    """Persistence layer failure."""


class IndexError(FaceArchiveError):
    """ANN index failure."""


class RecoverableFileError(FaceArchiveError):
    """Per-file processing error; logged and stored, pipeline continues."""