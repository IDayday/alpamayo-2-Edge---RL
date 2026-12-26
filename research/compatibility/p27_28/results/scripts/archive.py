"""Independent gzip members with bounded uncompressed JSONL payloads."""

import gzip, json
from pathlib import Path


class Jsonl:
    def __init__(self, directory, label):
        self.directory = Path(directory)
        self.label = label
        self.part = 0
        self.size = 0
        self.file = None

    def __enter__(self):
        return self

    def write(self, row):
        data = (
            json.dumps(row, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n"
        ).encode()
        if self.file is None or (self.size and self.size + len(data) > 2 * 1024**2):
            if self.file:
                self.file.close()
            self.part += 1
            self.file = gzip.open(
                self.directory / f"{self.label}-{self.part:03d}.jsonl.gz", "wb", compresslevel=5
            )
            self.size = 0
        self.file.write(data)
        self.size += len(data)

    def __exit__(self, *args):
        if self.file:
            self.file.close()
