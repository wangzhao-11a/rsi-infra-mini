"""推理服务的启动、绑核、就绪检查和停止。"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from time import perf_counter

import psutil

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 本机请求不走系统代理


class ServiceError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pin(pid: int | None, cpus: list[int]) -> bool:
    """把进程绑到指定的逻辑核。核号超出本机范围时不绑，返回 False。"""
    if not cpus or max(cpus) >= (os.cpu_count() or 1):
        return False
    psutil.Process(pid).cpu_affinity(cpus)
    return True


class Service:
    def __init__(self, cmd: list[str], cwd: Path, log_path: Path, ready_timeout: float, clock: dict,
                 env: dict[str, str] | None = None, cpus: list[int] | None = None):
        self.cmd, self.cwd, self.log_path = cmd, cwd, log_path
        self.ready_timeout, self.clock = ready_timeout, clock
        self.env, self.cpus = env or {}, cpus or []
        self.port = 0
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "Service":
        t0 = perf_counter()
        self.port = free_port()
        cmd = [c.format(python=sys.executable, port=self.port) for c in self.cmd]
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(cmd, cwd=self.cwd, stdout=self._log, stderr=subprocess.STDOUT,
                                     env={**os.environ, **self.env})
        pin(self.proc.pid, self.cpus)
        while not self._ready():
            if self.proc.poll() is not None:
                self._fail("服务进程提前退出")
            if perf_counter() - t0 > self.ready_timeout:
                self._fail("服务就绪超时")
            time.sleep(0.02)
        self.clock["服务启动"] += perf_counter() - t0
        return self

    def _ready(self) -> bool:
        # 先用短超时探端口。端口没开时直接发 HTTP 请求，在 Windows 上每次要白等约一秒。
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=0.1).close()
            with _OPENER.open(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def __exit__(self, *exc) -> None:
        self.stop()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._log.close()

    def _fail(self, why: str) -> None:
        self.stop()
        tail = self.log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
        raise ServiceError(f"{why}；日志 {self.log_path}：" + " | ".join(tail))
