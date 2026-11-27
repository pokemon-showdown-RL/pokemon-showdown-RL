"""Bootstrap a pinned local Pokémon Showdown instance.

Runs on Linux/WSL2 (the upstream Node binary is Linux x64). Only expose the
server to a trusted localhost; the upstream configuration disables security.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import NODE_VERSION, SHOWDOWN_COMMIT, SHOWDOWN_PORT


@dataclass
class ShowdownServer:
    process: subprocess.Popen
    log_handle: object
    timings: dict[str, float]

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=8)
        self.log_handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def start_showdown(work: Path, port: int = SHOWDOWN_PORT) -> ShowdownServer:
    timings: dict[str, float] = {}
    t = time.time()
    work.mkdir(parents=True, exist_ok=True)
    node_dir = work / f"node-{NODE_VERSION}-linux-x64"
    existing_node = shutil.which("node")
    if existing_node and not os.environ.get("POKEMON_FORCE_NODE"):
        node_bin = Path(existing_node).parent
    else:
        archive = work / "node.tar.xz"
        if not node_dir.exists():
            urllib.request.urlretrieve(
                f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-linux-x64.tar.xz", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(work)
        node_bin = node_dir / "bin"
    env = dict(os.environ, PATH=f"{node_bin}:{os.environ.get('PATH', '')}")
    timings["node_seconds"] = time.time() - t

    t = time.time()
    ps = work / f"pokemon-showdown-{SHOWDOWN_COMMIT}"
    if not (ps / "package.json").exists():
        archive = work / "showdown.tar.gz"
        try:
            urllib.request.urlretrieve(
                f"https://github.com/smogon/pokemon-showdown/archive/{SHOWDOWN_COMMIT}.tar.gz", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(work)
        except OSError as exc:
            print("Showdown archive download failed, falling back to git:", exc, flush=True)
            subprocess.run(["git", "clone", "-q", "https://github.com/smogon/pokemon-showdown.git", str(ps)], check=True)
            subprocess.run(["git", "checkout", "-q", SHOWDOWN_COMMIT], cwd=ps, check=True)
    timings["showdown_download_seconds"] = time.time() - t

    t = time.time()
    subprocess.run(["npm", "install", "--omit=dev", "--no-audit", "--no-fund", "--loglevel=error"],
                   cwd=ps, env=env, check=True)
    timings["npm_install_seconds"] = time.time() - t
    t = time.time()
    subprocess.run(["node", "build"], cwd=ps, env=env, check=True, stdout=subprocess.DEVNULL)
    shutil.copy(ps / "config" / "config-example.js", ps / "config" / "config.js")
    timings["build_seconds"] = time.time() - t

    t = time.time()
    log_file = work / "showdown.log"
    log_handle = log_file.open("w", encoding="utf-8")
    process = subprocess.Popen(["node", "pokemon-showdown", "start", "--no-security", str(port)],
                               cwd=ps, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                if process.poll() is not None:
                    raise RuntimeError("Showdown exited: " + log_file.read_text(encoding="utf-8")[-2000:])
                time.sleep(0.5)
        else:
            raise RuntimeError("Showdown did not open its port in 120s")
    except Exception:
        process.terminate()
        process.wait(timeout=8)
        log_handle.close()
        raise
    timings["server_start_seconds"] = time.time() - t
    return ShowdownServer(process, log_handle, timings)
