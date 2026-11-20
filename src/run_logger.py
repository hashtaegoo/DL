"""실행마다 독립적인 UTF-8 JSONL 로그를 저장한다."""
import json
from datetime import datetime, timezone
from pathlib import Path
import uuid


class RunLogger:
    def __init__(self, log_dir):
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        self.directory = Path(log_dir) / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.file = (self.directory / "metrics.jsonl").open("x", encoding="utf-8")

    def write_metadata(self, metadata):
        with (self.directory / "run.json").open("x", encoding="utf-8") as file:
            json.dump({"run_id": self.run_id, **metadata}, file,
                      ensure_ascii=False, indent=2, default=str, allow_nan=False)

    def log(self, event, **values):
        record = {"time_utc": datetime.now(timezone.utc).isoformat(),
                  "run_id": self.run_id, "event": event, **values}
        self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.file.flush()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if error is not None:
                self.log("interrupted" if kind is KeyboardInterrupt else "error",
                         error_type=kind.__name__, message=str(error))
        finally:
            self.file.close()
