"""Serve a local DNATerra analysis page and run analyses sequentially."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

# Support invoking the file directly from any working directory.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "src.profiles.analysis_report"

from .report import HERE, ReportInput, build_report


LOGGER = logging.getLogger(__name__)
RUN_ROUTE = re.compile(r"/api/runs/([a-f0-9]{32})(?:/files/(.+))?")


def write_status(root: Path, status: str, **data) -> None:
    staging = root / ".status.json.tmp"
    payload = {"id": root.name, "status": status, **data}
    staging.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    staging.replace(root / "status.json")


class ReportServer(ThreadingHTTPServer):
    """Hold the output directory and a worker for queued reports."""

    def __init__(self, port: int, output: Path, threads: int):
        super().__init__(("127.0.0.1", port), ReportHandler)
        self.output = output
        self.threads = threads
        self.worker = ThreadPoolExecutor(max_workers=1)

    def submit(self, request: ReportInput) -> str:
        root = self.output / uuid4().hex
        root.mkdir(mode=0o700)
        write_status(root, "queued")
        self.worker.submit(self.process, request, root)
        return root.name

    def process(self, request: ReportInput, root: Path) -> None:
        try:
            report = build_report(
                request, root, self.threads, lambda stage: write_status(root, "running", stage=stage)
            )
            for category in ("figures", "downloads"):
                for artifact in report[category]:
                    path = quote(artifact.pop("path"))
                    artifact["url"] = f"/api/runs/{root.name}/files/{path}"
            write_status(root, "complete", **report)
        except Exception as error:
            LOGGER.exception("Analysis failed: %s", root)
            write_status(root, "failed", error=str(error) or type(error).__name__)

    def server_close(self) -> None:
        super().server_close()
        self.worker.shutdown()


class ReportHandler(BaseHTTPRequestHandler):
    def respond(self, status: int, content: bytes, media_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status: int, data) -> None:
        self.respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def local_host(self) -> bool:
        port = self.server.server_port
        host = self.headers.get("Host", "")
        return host in {"localhost", "127.0.0.1", f"localhost:{port}", f"127.0.0.1:{port}"} or bool(
            re.fullmatch(r"(localhost|127\.0\.0\.1):[0-9]{1,5}", host)
        )

    def do_POST(self):
        if not self.local_host() or urlsplit(self.path).path != "/api/runs":
            self.send_json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32 * 1024 or self.headers.get_content_type() != "application/json":
                raise ValueError("Send an application/json request with the file paths.")
            request = ReportInput.from_json(json.loads(self.rfile.read(length)))
            run_id = self.server.submit(request)
        except (ValueError, OSError) as error:
            self.send_json(400, {"error": str(error)})
            return
        self.send_json(202, {"id": run_id, "status": "queued"})

    def do_GET(self):
        path = urlsplit(self.path).path
        if self.local_host():
            if path == "/":
                self.respond(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            if path == "/style.css":
                self.respond(200, (HERE / "style.css").read_bytes(), "text/css; charset=utf-8")
                return
            match = RUN_ROUTE.fullmatch(path)
            if match and self._serve_run(*match.groups()):
                return
        self.send_json(404, {"error": "Not found."})

    def _serve_run(self, run_id, file):
        root = self.server.output / run_id
        try:
            record = json.loads((root / "status.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        if file is None:
            self.send_json(200, record)
            return True
        listed = {item["url"] for category in ("figures", "downloads") for item in record.get(category, [])}
        if f"/api/runs/{run_id}/files/{file}" not in listed:
            return False
        target = (root / unquote(file)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return False
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(target.stat().st_size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with target.open("rb") as stream:
            shutil.copyfileobj(stream, self.wfile)
        return True


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")),
                     help="CPU budget used by the alignment pipeline")
    cli.add_argument("--output", type=Path, default=HERE / "output",
                     help="Directory for reports, tables, and logs")
    args = cli.parse_args()
    if args.threads < 1 or not 1 <= args.port <= 65535:
        cli.error("Use a positive thread count and a port between 1 and 65535.")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with ReportServer(args.port, output, args.threads) as server:
        print(f"DNATerra report: http://127.0.0.1:{args.port}\nResults: {output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
