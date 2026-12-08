"""Persistent FIFO for desktop calculations and repeat runs."""

from uuid import uuid4

from .research_workspace import WorkspaceBusy, _json, _write_json


class RunQueue:
    def __init__(self, workspace):
        self.workspace = workspace
        self.path = workspace.root / "run-queue.json"

    def entries(self):
        try:
            return _json(self.path)["requests"]
        except FileNotFoundError:
            return []

    def enqueue(self, kind, *, options=None, label=None, previous=None):
        if previous is None:
            options = self.workspace._prepare(kind, options)
        with self.workspace._writer(".queue-state-lock"):
            record = {"id": uuid4().hex, "kind": kind, "options": options, "label": label, "previous": previous}
            _write_json(self.path, {"requests": [*self.entries(), record]})
        return record

    def _remove(self, identifier):
        with self.workspace._writer(".queue-state-lock"):
            _write_json(self.path, {"requests": [item for item in self.entries() if item["id"] != identifier]})

    def cancel_waiting(self, identifier):
        # The owner may already have read the first request. Later requests can be edited while it runs.
        with self.workspace._writer(".queue-state-lock"):
            requests = self.entries()
            if not requests:
                return
            remaining = [item for item in requests if item["id"] != identifier]
            if requests[0]["id"] == identifier:
                with self.workspace._writer(".queue-owner-lock"):
                    _write_json(self.path, {"requests": remaining})
            else:
                _write_json(self.path, {"requests": remaining})

    def advance(self, execute):
        with self.workspace._writer(".queue-owner-lock"):
            requests = self.entries()
            if not requests:
                return None
            request = requests[0]
            identity = request["id"]
            old = next((r for r in self.workspace.records() if r["id"] == identity), None)
            if old:
                if old["status"] == "running":
                    self.workspace.recover_interrupted()
                self._remove(identity)
                return self.workspace.get(identity)
            try:
                if request["previous"]:
                    record = self.workspace.resume(request["previous"], execute=execute, new_identifier=identity)
                else:
                    record = self.workspace.run(request["kind"], request["options"], label=request["label"],
                                                execute=execute, identifier=identity)
            except WorkspaceBusy:
                raise
            except Exception:
                self._remove(identity)
                raise
            self._remove(identity)
            return record
