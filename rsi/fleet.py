"""多 Agent 并行：每个 Agent 负责一个优化方向，在自己的 worktree 里想、改、提交；测量只有一条队列。

想是并行的，测是串行的。同一台机器上同时压测两个版本会互相干扰，所以设备只有一个使用者：
主线程按「先把排队的候选都快筛一遍，再挑最有希望的做完整比较」的顺序验收。

最佳版变了，排队的候选要挪到新最佳版之上（git cherry-pick），重新快筛，因为合在一起之后可能不再正确。
挪不过去（和新最佳版冲突）就退回给提出它的 Agent，在新最佳版上重做。

名额分配是确定的规则，不交给模型：每个开着的方向至少一个 Agent，多出来的 Agent 给
每 Agent 小时换来提速最多的方向；一个方向连续 direction_patience 个候选没有成为最佳版就关闭，
它的 Agent 调去别的方向。
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from . import brief, repo
from .agents import AgentError
from .config import Direction as DirectionSpec
from .controller import Controller, safe_id

IDLE = "设备空闲（等 Agent）"
TIME_UP = "时间预算用尽"


@dataclass(eq=False)
class Direction:
    name: str
    focus: str
    allowed: list[str]
    proposals: int = 0
    accepted: int = 0
    gain: float = 0.0       # 已采纳改动的主负载端到端 -log(比值) 之和
    stale: int = 0          # 连续没有成为最佳版的候选数；合并冲突不算
    agent_s: float = 0.0
    device_s: float = 0.0
    slots: int = 0
    closed: str = ""        # 关闭原因；空表示还开着

    def score(self) -> float:
        """每个 Agent 小时换来的提速。分母加 6 分钟，刚开始的方向不至于除以零。"""
        return self.gain / (self.agent_s / 3600 + 0.1)


@dataclass(eq=False)
class Slot:
    """一个 Agent 的位置：它的工作区、当前方向、这一串改动的起点。"""
    name: str
    agent: object
    ws: Path
    direction: Direction | None = None
    base: str = ""          # 这一串改动建在哪个最佳版上
    edit_start: str = ""    # 下一个候选从哪里改起：base，或者 base 加上证据不足的候选
    stacked: list[str] = field(default_factory=list)
    redo: dict | None = None
    done_dirs: set[str] = field(default_factory=set)   # 这个 Agent 说过没有更多改动的方向
    k: int = 0
    fails: int = 0


@dataclass(eq=False)
class Item:
    n: int
    slot: Slot
    direction: Direction
    card: dict
    base: str
    tip: str
    changed: list[str]
    submitted: float
    commit: str = ""        # 挪到最佳版之上之后实际验收的提交
    onto: str = ""          # commit 建在哪个最佳版上
    screen: dict | None = None
    ratio: float = 1.0      # 快筛时相对当时最佳版的端到端比值，越小越有希望
    screened_at: float = 0.0
    first_pick: float = 0.0
    rescreens: int = 0
    result: dict | None = None
    done: threading.Event = field(default_factory=threading.Event)


def pick(queue: list[Item], now: float, aging_s: float) -> Item:
    """没快筛过的先筛，按提交先后；都筛过了，等得超过 aging_s 的最老的先做，否则挑最有希望的。"""
    fresh = [i for i in queue if i.screen is None]
    if fresh:
        return min(fresh, key=lambda i: i.submitted)
    old = [i for i in queue if now - i.screened_at >= aging_s]
    if old:
        return min(old, key=lambda i: i.screened_at)
    return min(queue, key=lambda i: i.ratio)


class Fleet:
    def __init__(self, ctl: Controller, agents: list, root: Path, rotate: bool = False, max_calls: int = 0):
        """rotate：每个候选换下一个开着的方向，用来让 1 个 Agent 依次拿各个方向的任务书；
        max_calls：调用 Agent 的总次数上限，0 表示不限。"""
        self.ctl, self.cfg, self.root = ctl, ctl.cfg, root
        self.rotate, self.max_calls, self.calls = rotate, max_calls, 0
        cfg = self.cfg
        dirs = cfg.directions or [DirectionSpec(name="全局")]
        self.directions = [Direction(d.name, d.focus, d.allowed_paths or list(cfg.allowed_paths)) for d in dirs]
        self.slots = [Slot(f"A{i + 1}", a, root / cfg.workspace / "agents" / f"A{i + 1}") for i, a in enumerate(agents)]
        self.cv = threading.Condition()
        self.queue: list[Item] = []
        self.active: Item | None = None
        self.running = 0
        self.proposing = 0
        self.submitted = 0
        self.stopping = ""
        self.dropped = 0
        self.conflicts = 0
        self.moves: list[str] = []
        self.waits: list[float] = []

    # ---------- 准备 ----------

    def prepare(self) -> None:
        """每个 Agent 一个工作区，从基线开出；Agent 进程绑到测量不用的核上。"""
        cfg = self.cfg
        cpus = cfg.agent_cpus or [c for c in range(os.cpu_count() or 1)
                                  if c not in cfg.service_cpus and c not in cfg.client_cpus]
        for a in {id(s.agent): s.agent for s in self.slots}.values():
            if hasattr(a, "cpus"):
                a.cpus = cpus
        for s in self.slots:
            repo.add_worktree(self.ctl.repo, s.ws, self.ctl.baseline)
            s.base = s.edit_start = self.ctl.baseline
        names = "、".join(d.name for d in self.directions)
        self.ctl.log(f"{len(self.slots)} 个 Agent，{len(self.directions)} 个方向：{names}")

    # ---------- 名额 ----------

    def _assign(self, slot: Slot) -> Direction | None:
        """在锁里调用。决定这个 Agent 下一个候选做哪个方向；返回 None 表示它该停了。"""
        cfg = self.cfg
        if self.stopping:
            return None
        if cfg.max_candidates and self.submitted + self.proposing >= cfg.max_candidates:
            return None
        if self.max_calls and self.calls >= self.max_calls:
            return None
        cur = slot.direction
        open_ = [d for d in self.directions if not d.closed and d.name not in slot.done_dirs]
        target = cur
        if not open_:
            target = None
        elif self.rotate and not (cur in open_ and slot.redo):
            # 轮换：按配置里的顺序，换到 cur 之后下一个开着的方向
            i = self.directions.index(cur) if cur is not None else -1
            order = self.directions[i + 1:] + self.directions[:i + 1]
            target = next(d for d in order if d in open_)
        elif cur not in open_:
            # 原来的方向关了或者做完了：先去没人管的方向，都有人管就去分数最高的
            empty = [d for d in open_ if d.slots == 0]
            target = empty[0] if empty else max(open_, key=lambda d: (d.score(), -d.slots))
        elif cur.slots > 1 and not slot.redo:
            # 和别人挤在一个方向上：有没人管的方向就过去，否则去分数更高的方向
            others = [d for d in open_ if d is not cur]
            empty = [d for d in others if d.slots == 0]
            top = max(others, key=lambda d: (d.score(), -d.slots), default=None)
            if empty:
                target = empty[0]
            elif top is not None and top.score() > cur.score():
                target = top
        if target is not cur:
            if cur is not None:
                cur.slots -= 1
            if target is not None:
                target.slots += 1
                if cur is not None and not self.rotate:
                    msg = f"{slot.name} 从「{cur.name}」调到「{target.name}」"
                    self.moves.append(msg)
                    self.ctl.log(msg)
            slot.direction = target
            if not self.rotate:     # 轮换时还是同一个 Agent 接着干，证据不足的候选照样叠着
                slot.stacked, slot.redo = [], None
                slot.base = slot.edit_start = self.ctl.best
        return target

    def _close(self, d: Direction, why: str) -> None:
        if not d.closed:
            d.closed = why
            self.ctl.log(f"方向「{d.name}」关闭：{why}")

    def _view(self, slot: Slot) -> dict:
        d = slot.direction
        pending = self.queue + ([self.active] if self.active else [])
        return {"slot": slot.name, "direction": d.name, "focus": d.focus, "allowed": d.allowed,
                "rotation": [x.name for x in self.directions if not x.closed] if self.rotate else None,
                "stacked": list(slot.stacked), "redo": slot.redo,
                "others": [(s.name, s.direction.name) for s in self.slots if s is not slot and s.direction],
                "inflight": [{"slot": i.slot.name, "direction": i.direction.name, "id": i.card["id"],
                              "hypothesis": i.card.get("hypothesis", ""), "changed": i.changed} for i in pending]}

    def _next_n(self) -> int:
        self.ctl.n += 1
        return self.ctl.n

    # ---------- Agent 线程 ----------

    def _agent_loop(self, slot: Slot) -> None:
        ctl, cfg = self.ctl, self.cfg
        try:
            while True:
                with self.cv:
                    d = self._assign(slot)
                    if d is None:
                        return
                    slot.k += 1
                    self.proposing += 1
                    self.calls += 1
                    view = self._view(slot)
                    text = brief.render(ctl, slot.k, view)
                    base, edit_start, redo = slot.base, slot.edit_start, slot.redo
                    ctx = {"round": slot.k, "slot": slot.name, "direction": d.name, "redo": redo,
                           "baseline": ctl.baseline, "best": ctl.best, "edit_start": edit_start,
                           "allowed_paths": d.allowed, "targets": cfg.targets, "run_dir": str(ctl.run_dir),
                           "best_metrics_seconds": ctl.best_metrics}
                path = ctl.run_dir / "briefs" / f"{slot.name}-{slot.k:02d}.md"
                path.write_text(text, encoding="utf-8")
                ctx["brief"] = str(path)
                repo.checkout(slot.ws, edit_start)
                t0 = perf_counter()
                try:
                    card, err = slot.agent.propose(slot.ws, ctx), ""
                except AgentError as ex:
                    card, err = None, str(ex)
                dt = perf_counter() - t0
                commit = repo.commit_all(slot.ws, f"{slot.name}-{slot.k:02d}") if card else None
                changed = repo.changed_paths(slot.ws, base, commit) if commit else []

                with self.cv:
                    self.proposing -= 1
                    d.agent_s += dt
                    slot.redo = None
                    if card and card.get("agent"):      # 没有留下改动的那次调用也要记账
                        ctl.agent_calls.append({"round": self.ctl.n + 1 if commit else None, **card["agent"]})
                    if self.stopping:
                        return          # 停下之后交上来的候选不再验收
                    if err:
                        n = self._next_n()
                        d.stale += 1
                        ctl.stale += 1
                        slot.fails += 1
                        ctl._record({"n": n, "id": f"agent-error-{n:02d}", "hypothesis": "", "expected": "",
                                     "changed": [], "verdict": "rejected", "stage": "Agent", "reason": err,
                                     "slot": slot.name, "direction": d.name})
                        if slot.fails >= 2:
                            ctl.log(f"{slot.name} 连续两次没能给出候选，停下")
                            return
                        continue
                    slot.fails = 0
                    if commit is None:
                        slot.done_dirs.add(d.name)
                        if d.slots <= 1:
                            self._close(d, "Agent 认为没有更多值得做的改动")
                        continue
                    n = self._next_n()
                    card["id"] = safe_id(card.get("id"), n)
                    item = Item(n, slot, d, card, base, commit, changed, perf_counter())
                    d.proposals += 1
                    self.submitted += 1
                    self.queue.append(item)
                    self.cv.notify_all()
                item.done.wait()

                with self.cv:
                    e = item.result
                    if e is None:
                        return          # 停下时还在排队，没有验收
                    if e["stage"] == "合并":
                        slot.redo = {"id": card["id"], "hypothesis": card.get("hypothesis", ""), "reason": e["reason"]}
                        slot.base = slot.edit_start = ctl.best
                        slot.stacked = []
                    elif e["verdict"] == "insufficient":
                        slot.base, slot.edit_start = item.onto, item.commit
                        slot.stacked.append(card["id"])
                    else:
                        slot.base = slot.edit_start = ctl.best
                        slot.stacked = []
        finally:
            with self.cv:
                self.running -= 1
                if slot.direction is not None:
                    slot.direction.slots -= 1
                    slot.direction = None
                self.cv.notify_all()

    # ---------- 设备线程（主线程） ----------

    def _check_stop(self) -> None:
        cfg, ctl = self.cfg, self.ctl
        if self.stopping:
            return
        if perf_counter() - ctl.t0 >= cfg.time_budget_s:
            self.stopping = TIME_UP
        elif cfg.patience and ctl.stale >= cfg.patience:
            self.stopping = f"连续 {ctl.stale} 个候选没有成为最佳版"
        elif cfg.max_candidates and self.submitted >= cfg.max_candidates:
            self.stopping = f"已到候选上限 {cfg.max_candidates} 个"

    def _process(self, item: Item) -> dict | None:
        """不持锁：这里在测量。最佳版只有本线程会改，读它是安全的。快筛通过返回 None，回队列等完整比较。"""
        ctl = self.ctl
        card = {**item.card, "slot": item.slot.name, "direction": item.direction.name}
        if item.screen is None:
            onto = ctl.best
            commit, status = repo.rebase(ctl.repo, item.base, item.tip, onto)
            if status != "ok":
                e = {"n": item.n, **card, "commit": item.tip[:12], "changed": item.changed, "verdict": "rejected",
                     "stage": "合并" if status == "conflict" else "去重"}
                e["reason"] = (f"建在 {item.base[:12]} 上，和后来成为最佳版的改动冲突" if status == "conflict"
                               else "改动已经全部包含在最佳版里")
                return e
            item.commit, item.onto = commit, onto
            e = ctl.screen(item.n, card, onto, commit, allowed=item.direction.allowed)
            if "verdict" in e:
                return e
            item.screen, item.screened_at = e, perf_counter()
            item.ratio = e["screen"]["e2e"] / ctl.best_metrics[self.cfg.primary.name]["e2e"]
            return None
        return ctl.confirm(item.screen, item.commit)

    def _finish(self, item: Item, e: dict) -> None:
        """在锁里调用。"""
        ctl, d = self.ctl, item.direction
        e.update(base=item.base[:12], rescreens=item.rescreens, queued_s=round(item.first_pick - item.submitted, 1))
        if e["verdict"] == "improve":
            ctl.best = item.commit
            ctl.best_metrics.update(e.pop("_metrics"))
            d.accepted += 1
            d.gain += -math.log(e["primary"]["e2e"]["ratio"])
            d.stale = ctl.stale = 0
            for q in self.queue:        # 排队的候选建在旧最佳版上，挪过来之后要重新快筛
                if q.screen is not None:
                    q.screen, q.rescreens = None, q.rescreens + 1
        elif e["stage"] == "合并":
            self.conflicts += 1
        else:
            d.stale += 1
            ctl.stale += 1
        ctl.edit_start = ctl.best
        ctl._record(e)
        if self.cfg.direction_patience and d.stale >= self.cfg.direction_patience:
            self._close(d, f"连续 {d.stale} 个候选没有成为最佳版")
        item.result = e
        item.done.set()

    def loop(self) -> None:
        ctl, cfg = self.ctl, self.cfg
        (ctl.run_dir / "briefs").mkdir(exist_ok=True)
        threads = [threading.Thread(target=self._agent_loop, args=(s,), name=s.name, daemon=True) for s in self.slots]
        self.running = len(threads)
        t_loop = perf_counter()
        for t in threads:
            t.start()
        while True:
            with self.cv:
                t_idle = perf_counter()
                while not self.queue and self.running and self.stopping != TIME_UP:
                    self._check_stop()
                    self.cv.wait(0.5)
                ctl.clock[IDLE] += perf_counter() - t_idle
                self._check_stop()
                if self.stopping == TIME_UP and self.queue:
                    self.dropped += len(self.queue)
                    for q in self.queue:
                        q.done.set()
                    self.queue.clear()
                if not self.queue:
                    if not self.running or self.stopping == TIME_UP:
                        break           # 时间到了不等还在想的 Agent，它们交上来的候选也不会再验收
                    continue
                item = pick(self.queue, perf_counter(), cfg.aging_s)
                self.queue.remove(item)
                self.active = item
                if not item.first_pick:
                    item.first_pick = perf_counter()
                    self.waits.append(item.first_pick - item.submitted)
            t0 = perf_counter()
            e = self._process(item)
            with self.cv:
                item.direction.device_s += perf_counter() - t0
                self.active = None
                if e is None:
                    self.queue.append(item)
                else:
                    self._finish(item, e)
                self._check_stop()
                self.cv.notify_all()
        for t in threads:
            t.join(timeout=5)
        self.wall = perf_counter() - t_loop
        ctl.loop_s = self.wall
        if self.dropped:
            ctl.log(f"停下时还有 {self.dropped} 个候选在排队，没有验收")
        ctl.stop_reason = self.stopping or (
            "所有方向都已关闭" if all(d.closed for d in self.directions) else "所有 Agent 都已停下")
        ctl.log(f"{ctl.stop_reason}，闭环结束")
        ctl.fleet = self.summary()

    def summary(self) -> dict:
        busy = sum(d.device_s for d in self.directions)
        return {
            "agents": len(self.slots), "rotate": self.rotate, "calls": self.calls,
            "wall_s": self.wall, "device_s": busy,
            "agent_s": sum(d.agent_s for d in self.directions),
            "mean_wait_s": sum(self.waits) / len(self.waits) if self.waits else 0.0,
            "rescreens": sum(e.get("rescreens", 0) for e in self.ctl.entries),
            "conflicts": self.conflicts, "dropped": self.dropped, "moves": self.moves,
            "directions": [{"name": d.name, "proposals": d.proposals, "accepted": d.accepted,
                            "speedup": math.exp(d.gain), "agent_s": d.agent_s, "device_s": d.device_s,
                            "closed": d.closed} for d in self.directions],
        }

    def run(self) -> Path:
        ctl = self.ctl
        ctl.setup()
        self.prepare()
        ctl.calibrate()
        ctl.reference()
        ctl.save_state()
        self.loop()
        ctl.ablate()
        return ctl.finalize()
