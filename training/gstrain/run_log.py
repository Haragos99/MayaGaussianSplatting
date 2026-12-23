import json
import os
import time
from pathlib import Path


def replace_file(source: Path, target: Path, attempts: int = 50, delay: float = 0.02) -> None:
    """os.replace that tolerates a reader holding `target` open.

    On Windows the rename fails with PermissionError while another process
    (the Maya panel polling status.json / latest.jpg) has the file open, so
    retry for up to about a second.
    """
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


class RunLog:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._progress = open(self.directory / "progress.jsonl", "a", encoding="utf-8")

    def log(self, record: dict) -> None:
        self._progress.write(json.dumps(record) + "\n")
        self._progress.flush()
        os.fsync(self._progress.fileno())

    def status(self, state: str, **fields) -> None:
        payload = {"state": state, "time": time.time(), **fields}
        path = self.directory / "status.json"
        # Write-then-rename so a reader never sees a half-written file.
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            replace_file(temporary, path)
        except PermissionError:
            if state != "running":
                raise
            # A missed progress update is harmless; the next one follows shortly.

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.directory / name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def close(self) -> None:
        self._progress.close()

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, *_) -> None:
        self.close()
