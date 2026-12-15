class Missing(KeyError):
    """Unknown collection or vector."""


class Conflict(ValueError):
    """Duplicate identifier."""


class Corruption(RuntimeError):
    """Invalid durable data."""
