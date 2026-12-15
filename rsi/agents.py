"""Agent 一侧的三种接法。裁判只要求一件事：在工作区里改文件，然后返回一张假设卡。

每一轮开始前，裁判把任务书写到 context["brief"] 指向的文件里：规则、负载、最佳版的实测数字、
已经试过什么。Agent 说了什么不影响判定，裁判只看它留下的文件差异和实测结果。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .service import pin


class AgentError(RuntimeError):
    pass


def parse_card(text: str) -> dict:
    """从 Agent 的回复里取最后一个带 id 的 JSON 对象当假设卡；取不到返回空字典。"""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text))):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and "id" in obj:
            return {k: str(obj[k]) for k in ("id", "hypothesis", "expected") if k in obj}
    return {}


def apply_edits(workspace: Path, edits, label: str = "") -> None:
    """按（文件, 原片段, 新片段）改文件，保留原来的换行符。原片段找不到就报错。"""
    for rel, old, new in edits:
        path = workspace / rel
        raw = path.read_bytes().decode("utf-8")
        eol = "\r\n" if "\r\n" in raw else "\n"
        text = raw.replace("\r\n", "\n")
        if old not in text:
            raise AgentError(f"{label}：在 {rel} 里找不到要替换的片段")
        path.write_bytes(text.replace(old, new, 1).replace("\n", eol).encode("utf-8"))


def run_pinned(cmd, cpus: list[int], timeout: float, input: str | None = None, capture: bool = False,
               **kw) -> subprocess.CompletedProcess:
    """起 Agent 进程，并把它绑到 cpus 上（留空不绑）。

    多 Agent 模式下 Agent 在想的时候设备也在测量；不另外绑核的话，Agent 进程会继承控制器的绑核，
    和压测客户端挤在同一组核上。子进程继承这里的绑核。超时就结束整个进程，抛 TimeoutExpired。
    """
    pipe = subprocess.PIPE
    if capture:
        kw.update(text=True, encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdin=pipe if input is not None else None,
                         stdout=pipe if capture else None, stderr=pipe if capture else None, **kw)
    try:
        pin(p.pid, cpus)
    except Exception:
        pass        # 进程已经结束，或者没有权限：不影响结果，只影响噪声
    try:
        out, err = p.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


class ScriptedAgent:
    """按预先写好的顺序提交候选，用来确定性地演示裁判的每条分支。"""

    def __init__(self, plan: list[dict]):
        self.plan, self.i = list(plan), 0

    def skip(self, n: int) -> None:
        self.i = n

    def propose(self, workspace: Path, context: dict) -> dict | None:
        if self.i >= len(self.plan):
            return None
        cand = self.plan[self.i]
        self.i += 1
        apply_edits(workspace, cand["edits"], cand["id"])
        return {k: cand[k] for k in ("id", "hypothesis", "expected")}


class ScriptedFleetAgent:
    """多 Agent 演示用：每个方向一份预先写好的候选清单，几个 Agent 共用；think_s 模拟 Agent 想的时间。

    同一个方向可以有几个 Agent，谁先来谁拿下一个候选。上一个候选和最佳版冲突时，上下文里带着 redo，
    这里就把同一个候选在新的最佳版上重做一遍；原片段已经不在了，就和真的 Agent 一样报错。
    """

    def __init__(self, plans: dict[str, list[dict]], think_s: float = 0.0):
        self.plans = {k: list(v) for k, v in plans.items()}
        self.catalog = {c["id"]: c for v in plans.values() for c in v}
        self.think_s, self.lock = think_s, threading.Lock()

    def propose(self, workspace: Path, context: dict) -> dict | None:
        redo = context.get("redo")
        with self.lock:
            if redo and redo["id"] in self.catalog:
                cand = self.catalog[redo["id"]]
            elif self.plans.get(context["direction"]):
                cand = self.plans[context["direction"]].pop(0)
            else:
                return None
        time.sleep(self.think_s)
        apply_edits(workspace, cand["edits"], cand["id"])
        return {k: cand[k] for k in ("id", "hypothesis", "expected")}


class CommandAgent:
    """把任意外部命令当 Agent 用，例如 codex exec。

    命令在工作区目录里运行并直接改文件。环境变量 RSI_BRIEF 指向任务书，RSI_CONTEXT 指向同样内容的
    JSON；Agent 可以把假设卡写到 RSI_CARD 指向的路径。命令没有留下任何改动时，闭环结束。
    """

    def __init__(self, cmd: str, run_dir: Path, timeout: float = 1800.0):
        self.cmd, self.run_dir, self.timeout, self.n = cmd, run_dir, timeout, 0
        self.cpus: list[int] = []

    def skip(self, n: int) -> None:
        self.n = n

    def propose(self, workspace: Path, context: dict) -> dict | None:
        self.n += 1
        ctx_path = self.run_dir / f"agent-{self.n:02d}-context.json"
        card_path = self.run_dir / f"agent-{self.n:02d}-card.json"
        ctx_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
        env = {**os.environ, "RSI_BRIEF": context["brief"], "RSI_CONTEXT": str(ctx_path), "RSI_CARD": str(card_path)}
        try:
            r = run_pinned(self.cmd, self.cpus, self.timeout, shell=True, cwd=workspace, env=env)
        except subprocess.TimeoutExpired:
            raise AgentError(f"Agent 命令超过 {self.timeout:.0f} 秒没有结束") from None
        if r.returncode:
            raise AgentError(f"Agent 命令退出码 {r.returncode}")
        card = {"id": f"agent-{self.n:02d}", "hypothesis": "", "expected": ""}
        if card_path.exists():
            card.update(json.loads(card_path.read_text(encoding="utf-8")))
        return card


class ClaudeAgent:
    """用本机的 claude 命令行当 Agent，无交互模式，任务书从标准输入给它。

    权限有三层：--restricted 去掉所有能运行命令的工具，并把文件工具限制在工作区目录之内，
    所以裁判的代码和配置它连读都读不到；--tools 只留读写文件和搜索；--permission-prompts none
    让任何需要人确认的操作直接被拒绝。工作区里它仍然能改授权范围之外的文件，这一层由裁判按差异核对。
    """

    TOOLS = "Read,Edit,Write,Glob,Grep"

    def __init__(self, run_dir: Path, model: str = "sonnet", budget_usd: float = 1.0, timeout: float = 900.0):
        self.exe = shutil.which("claude")
        if not self.exe:
            raise AgentError("找不到 claude 命令")
        self.run_dir, self.model, self.budget_usd, self.timeout, self.n = run_dir, model, budget_usd, timeout, 0
        self.cpus: list[int] = []

    def skip(self, n: int) -> None:
        self.n = n

    def propose(self, workspace: Path, context: dict) -> dict | None:
        self.n += 1
        brief = Path(context["brief"]).read_text(encoding="utf-8")
        cmd = [self.exe, "-p", "--restricted", "--strict-mcp-config", "--tools", self.TOOLS,
               "--permission-mode", "acceptEdits", "--permission-prompts", "none",
               "--model", self.model, "--output-format", "json", "--no-session-persistence",
               "--max-budget-usd", str(self.budget_usd)]
        try:
            r = run_pinned(cmd, self.cpus, self.timeout, input=brief, capture=True, cwd=workspace)
        except subprocess.TimeoutExpired:
            raise AgentError(f"claude 超过 {self.timeout:.0f} 秒没有结束") from None
        (self.run_dir / f"agent-{self.n:02d}-output.json").write_text(r.stdout or r.stderr or "", encoding="utf-8")
        try:
            out = json.loads(r.stdout)
        except ValueError:
            raise AgentError(f"claude 退出码 {r.returncode}，输出不是 JSON：{(r.stderr or r.stdout or '')[-200:]}") from None
        if out.get("is_error"):
            raise AgentError(f"claude 报错（{out.get('subtype')}）：{str(out.get('result'))[:200]}")
        reply = out.get("result") or ""
        (self.run_dir / f"agent-{self.n:02d}-reply.md").write_text(reply, encoding="utf-8")
        card = {"id": f"agent-{self.n:02d}", "hypothesis": "", "expected": "", **parse_card(reply)}
        card["agent"] = {"model": self.model, "cost_usd": out.get("total_cost_usd"), "turns": out.get("num_turns"),
                         "denials": len(out.get("permission_denials") or [])}
        return card
