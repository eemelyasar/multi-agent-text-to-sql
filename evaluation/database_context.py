from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from backend.config import settings
from backend.db import get_database_path


DATABASE_LOCK = RLock()


@contextmanager
def use_database(database_path):

    path = Path(database_path).resolve()

    if not path.is_file():

        raise FileNotFoundError(path)

    with DATABASE_LOCK:

        original = settings.database_path

        object.__setattr__(
            settings,
            "database_path",
            path,
        )

        try:

            if get_database_path().resolve() != path:

                raise RuntimeError(
                    "Database context switch failed."
                )

            yield path

        finally:

            object.__setattr__(
                settings,
                "database_path",
                original,
            )
