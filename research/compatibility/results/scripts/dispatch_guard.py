"""Launch the same native queue with blocking advisory locking on shared storage."""

import os, fcntl, contextlib
import episodes as e


@contextlib.contextmanager
def wait_for_claim(path):
    with open(path, "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            e.guard(e.A)
            yield stream
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


if __name__ == "__main__":
    e.lockfile = wait_for_claim
    e.main()
