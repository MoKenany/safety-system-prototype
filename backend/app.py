from __future__ import annotations

import sys
import importlib.util
import os
import socket
import subprocess
from pathlib import Path


HOST = "127.0.0.1"
PORT = 8000
BACKEND_DIR = Path(__file__).resolve().parent


def listening_process_ids(port: int) -> set[int]:
    if os.name == "nt":
        result = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True,
            text=True,
            check=False,
        )
        process_ids = set()
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3] == "LISTENING":
                address, process_id = parts[1], parts[4]
                if address.rsplit(":", 1)[-1] == str(port):
                    process_ids.add(int(process_id))
        return process_ids

    return set()


def stop_port_processes(port: int) -> None:
    for process_id in listening_process_ids(port):
        if os.name == "nt":
            print(f"Stopping process tree {process_id} on port {port}...")
            subprocess.run(
                ["taskkill", "/PID", str(process_id), "/T", "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
        else:
            os.kill(process_id, 15)


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return probe.connect_ex((host, port)) != 0


def load_fastapi_app():
    package_directory = BACKEND_DIR / "app"
    package_spec = importlib.util.spec_from_file_location(
        "app",
        package_directory / "__init__.py",
        submodule_search_locations=[str(package_directory)],
    )
    if package_spec is None or package_spec.loader is None:
        raise RuntimeError("Unable to load the backend app package")

    package = importlib.util.module_from_spec(package_spec)
    sys.modules["app"] = package
    package_spec.loader.exec_module(package)

    from app.main import app

    return app


def main() -> None:
    stop_port_processes(PORT)
    if not port_is_free(HOST, PORT):
        raise RuntimeError(f"Port {PORT} is still in use")

    print(f"Starting Final Backend on http://{HOST}:{PORT}")
    import uvicorn

    uvicorn.run(load_fastapi_app(), host=HOST, port=PORT)


if __name__ == "__main__":
    main()
