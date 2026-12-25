"""Read-only export and localhost-only HTTP server for the 3D knowledge graph viewer."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Sequence

from graph_viewer.export_graph import export as _export_readonly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIR = PROJECT_ROOT / "graph_viewer"
DEFAULT_HTML_PATH = VIEWER_DIR / "index.html"
DEFAULT_DB_PATH = Path("data/corpus.db")
DEFAULT_OUTPUT_PATH = Path("graph.json")
ALLOWED_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class ExportSummary:
    """Counts and paths returned after exporting a SQLite knowledge graph."""

    db_path: Path
    output_path: Path
    nodes: int
    links: int
    skipped_edges: int


def export_graph_json(
    db_path: str | Path = DEFAULT_DB_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> ExportSummary:
    """Export nodes and edges from SQLite (strictly read-only) into JSON."""
    src = Path(db_path).resolve()
    dst = Path(output_path).resolve()
    nodes, links, skipped = _export_readonly(src, dst)
    return ExportSummary(
        db_path=src,
        output_path=dst,
        nodes=nodes,
        links=links,
        skipped_edges=skipped,
    )


class _LocalhostHTTPServer(ThreadingHTTPServer):
    """Multi-threaded localhost HTTP server that cleans up worker threads on exit."""

    daemon_threads = True
    allow_reuse_address = True


class _LocalhostIPv6HTTPServer(_LocalhostHTTPServer):
    address_family = socket.AF_INET6


def _validate_local_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-localhost host {host!r}; allowed hosts are {sorted(ALLOWED_LOCAL_HOSTS)}"
        )
    return cleaned


def _make_viewer_handler(
    html_path: Path,
    json_path: Path,
    *,
    quiet: bool = False,
) -> type[BaseHTTPRequestHandler]:
    resolved_html = html_path.resolve()
    resolved_json = json_path.resolve()

    class ViewerRequestHandler(BaseHTTPRequestHandler):
        """Serve only the viewer HTML and exported graph.json over localhost."""

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            payload: bytes,
            *,
            send_body: bool,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if send_body and payload:
                self.wfile.write(payload)

        def _handle(self, *, send_body: bool) -> None:
            route = urllib.parse.urlsplit(self.path).path
            if route in ("/", "/index.html"):
                if not resolved_html.is_file():
                    self._send_bytes(
                        HTTPStatus.NOT_FOUND,
                        "text/plain; charset=utf-8",
                        b"Viewer HTML not found.\n",
                        send_body=send_body,
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    resolved_html.read_bytes(),
                    send_body=send_body,
                )
                return

            if route == "/graph.json":
                if not resolved_json.is_file():
                    self._send_bytes(
                        HTTPStatus.NOT_FOUND,
                        "text/plain; charset=utf-8",
                        b"graph.json not found.\n",
                        send_body=send_body,
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "application/json; charset=utf-8",
                    resolved_json.read_bytes(),
                    send_body=send_body,
                )
                return

            if route == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "text/plain; charset=utf-8",
                b"Not found\n",
                send_body=send_body,
            )

        def do_GET(self) -> None:  # noqa: N802
            self._handle(send_body=True)

        def do_HEAD(self) -> None:  # noqa: N802
            self._handle(send_body=False)

        def log_message(self, format: str, *args: object) -> None:
            if not quiet:
                super().log_message(format, *args)

    return ViewerRequestHandler


def start_viewer_server(
    json_path: str | Path,
    *,
    html_path: str | Path = DEFAULT_HTML_PATH,
    host: str = "127.0.0.1",
    port: int = 0,
    quiet: bool = False,
) -> tuple[ThreadingHTTPServer, str]:
    """Bind a localhost-only server serving the viewer HTML and exported graph.json."""
    safe_host = _validate_local_host(host)
    html = Path(html_path).resolve()
    if not html.is_file():
        raise FileNotFoundError(f"Viewer HTML not found: {html}")

    handler = _make_viewer_handler(html, Path(json_path).resolve(), quiet=quiet)
    server_cls = _LocalhostIPv6HTTPServer if safe_host == "::1" else _LocalhostHTTPServer
    server = server_cls((safe_host, port), handler)
    actual_port = server.server_address[1]
    url_host = "[::1]" if safe_host == "::1" else safe_host
    return server, f"http://{url_host}:{actual_port}/"


def export_and_serve(
    db_path: str | Path = DEFAULT_DB_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    html_path: str | Path = DEFAULT_HTML_PATH,
    host: str = "127.0.0.1",
    port: int = 0,
    open_browser: bool = True,
    browser_opener: Callable[[str], object] = webbrowser.open,
    quiet: bool = False,
    serve_seconds: float | None = None,
) -> ExportSummary:
    """Export the SQLite graph read-only, serve it on localhost, and open the viewer."""
    summary = export_graph_json(db_path=db_path, output_path=output_path)
    print(
        f"Exported {summary.nodes} nodes and {summary.links} links "
        f"(skipped {summary.skipped_edges} dangling edges) -> {summary.output_path}"
    )

    server, url = start_viewer_server(
        summary.output_path,
        html_path=html_path,
        host=host,
        port=port,
        quiet=quiet,
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"Serving knowledge graph viewer at {url} (Ctrl+C to stop)")

    try:
        if open_browser:
            browser_opener(url)
        deadline = (
            time.monotonic() + serve_seconds if serve_seconds is not None else None
        )
        while server_thread.is_alive():
            if deadline is not None and time.monotonic() >= deadline:
                break
            wait = 0.25 if deadline is None else min(0.25, max(0.01, deadline - time.monotonic()))
            server_thread.join(wait)
    except KeyboardInterrupt:
        print("\nStopping viewer server...")
    finally:
        server.shutdown()
        server.server_close()

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the integrated graph viewer command."""
    parser = argparse.ArgumentParser(
        description=(
            "Export a JARVIS SQLite knowledge graph (read-only) to JSON "
            "and open the 3D viewer via a localhost-only server."
        )
    )
    parser.add_argument(
        "database",
        nargs="?",
        help=f"Path to SQLite database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--db",
        dest="db_flag",
        help=f"Path to SQLite database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Output JSON file path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Localhost bind address (127.0.0.1, localhost, or ::1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Localhost TCP port (0 picks an available port)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Export and start the localhost server without opening a browser tab",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress HTTP request log lines",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to export the graph read-only and open the localhost viewer."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    db_path = Path(args.db_flag or args.database or DEFAULT_DB_PATH)
    try:
        export_and_serve(
            db_path=db_path,
            output_path=args.output,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            quiet=args.quiet,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
