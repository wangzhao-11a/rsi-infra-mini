"""多 Agent 模式：队列顺序、挪到最佳版之上、冲突退回重做、名额调动、任务书。不起服务。"""
import time
from types import SimpleNamespace

import pytest

from rsi import brief, repo
from rsi.agents import ScriptedFleetAgent
from rsi.config import Config
from rsi.controller import Controller
from rsi.fleet import Fleet, Item, pick


def _item(n, submitted, screen=None, ratio=1.0, screened_at=0.0):
    it = Item(n, None, None, {"id": f"c{n}"}, "b", "t", [], submitted)
    it.screen, it.ratio, it.screened_at = screen, ratio, screened_at
    return it


def test_pick_screens_everything_first_then_the_most_promising():
    a, b = _item(1, 1.0, screen={}, ratio=0.6, screened_at=10), _item(2, 2.0, screen={}, ratio=0.5, screened_at=11)
    c = _item(3, 3.0)
    assert pick([a, b, c], 12, 300) is c                  # 还没快筛的先筛
    assert pick([a, b], 12, 300) is b                     # 都筛过了，挑最快的
    assert pick([a, b], 400, 300) is a                    # 等太久的优先，防止一直排不上


def _engine(tmp_path, text="x = 1\n\n\n\ny = 1\n"):
    r = tmp_path / "engine"
    r.mkdir()
    (r / "a.py").write_text(text, encoding="utf-8")
    repo.git(r, "init", "-q", "-b", "main")
    return r, repo.commit_all(r, "baseline")


def _edit(r, start, old, new, msg):
    repo.checkout(r, start)
    p = r / "a.py"
    p.write_text(p.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    return repo.commit_all(r, msg)


def test_rebase_ok_conflict_and_empty(tmp_path):
    r, base = _engine(tmp_path)
    foo = _edit(r, base, "x = 1\n", "x = 1\nfoo = 1\n", "foo")
    bar = _edit(r, base, "x = 1\n", "x = 1\nbar = 2\n", "bar")       # 和 foo 加在同一处
    far = _edit(r, base, "y = 1\n", "y = 2\n", "far")                 # 离得远
    same = _edit(r, base, "x = 1\n", "x = 1\nfoo = 1\n", "foo-again")

    new, status = repo.rebase(r, base, far, foo)
    assert status == "ok" and repo.git(r, "show", f"{new}:a.py") == "x = 1\nfoo = 1\n\n\n\ny = 2"
    assert repo.rebase(r, base, bar, foo) == (None, "conflict")
    assert repo.rebase(r, base, same, foo) == (None, "empty")
    assert repo.rebase(r, foo, foo, foo) == (foo, "ok")              # 本来就建在最佳版上
    assert repo.git(r, "status", "--porcelain") == ""                # 冲突之后工作区是干净的


class FakeCtl(Controller):
    """不起服务的控制器：快筛和完整比较按候选名查表。"""

    RATIO = {"foo": 0.5, "bar": 0.6, "slow": 1.0, "baz": 0.9}

    def setup(self):
        (self.root / self.cfg.workspace).mkdir()
        self.baseline = repo.init_workspace(self.root / self.cfg.engine_template, self.repo)
        self.best = self.edit_start = self.baseline
        self.best_metrics = {"W0": {"ttft": 1.0, "tpot": 1.0, "e2e": 1.0}}

    def screen(self, n, card, parent, commit, allowed=None):
        time.sleep(0.05)
        return {"n": n, **card, "commit": commit[:12], "changed": repo.changed_paths(self.repo, parent, commit),
                "screen": {"e2e": self.RATIO.get(card["id"], 0.9), "limit": 9.0}}

    def confirm(self, e, commit):
        time.sleep(0.3)
        r = self.RATIO.get(e["id"], 0.9)
        if r >= 0.95:
            e.update(verdict="insufficient", stage="主负载", reason="假的",
                     primary={"e2e": {"ratio": r, "lo": r - 0.1, "hi": r + 0.1}})
            return e
        e.update(verdict="improve", stage="主负载", reason="假的",
                 primary={"e2e": {"ratio": r, "lo": r, "hi": r}}, _metrics={"W0": {"ttft": 1, "tpot": 1, "e2e": r}})
        return e


def _fleet(tmp_path, plans, n_agents, rotate=False, max_calls=0, **over):
    tpl = tmp_path / "tpl"
    tpl.mkdir()
    (tpl / "a.py").write_text("x = 1\n\n\n\ny = 1\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = Config(engine_template="tpl", service_cmd=["x"], allowed_paths=["a.py"], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4}],
        directions=[{"name": k} for k in plans], **over)
    ctl = FakeCtl(cfg, None, tmp_path, run_dir)
    ctl.setup()
    fleet = Fleet(ctl, [ScriptedFleetAgent(plans)] * n_agents, tmp_path, rotate=rotate, max_calls=max_calls)
    fleet.prepare()
    fleet.loop()
    return ctl, fleet


def _cand(cid, old, new):
    return {"id": cid, "hypothesis": cid, "expected": "", "edits": [("a.py", old, new)]}


def test_conflict_goes_back_to_the_agent_and_is_redone(tmp_path):
    plans = {"甲": [_cand("foo", "x = 1\n", "x = 1\nfoo = 1\n")],
             "乙": [_cand("bar", "x = 1\n", "x = 1\nbar = 2\n")]}
    ctl, fleet = _fleet(tmp_path, plans, 2)
    got = [(e["id"], e["verdict"], e["stage"]) for e in ctl.entries]
    # 两个都建在基线上；foo 快筛更快，先做完整比较、成为最佳版；bar 挪不过去，退回重做后通过
    assert got == [("foo", "improve", "主负载"), ("bar", "rejected", "合并"), ("bar", "improve", "主负载")]
    assert repo.git(ctl.repo, "show", f"{ctl.best}:a.py") == "x = 1\nbar = 2\nfoo = 1\n\n\n\ny = 1"
    assert fleet.conflicts == 1 and ctl.stop_reason == "所有方向都已关闭"
    assert all(d.closed and d.slots == 0 for d in fleet.directions)
    redo_brief = (ctl.run_dir / "briefs" / f"{ctl.entries[1]['slot']}-02.md").read_text(encoding="utf-8")
    assert "你上一个候选 bar" in redo_brief and "冲突" in redo_brief


def test_insufficient_candidate_is_stacked_and_rides_along(tmp_path):
    plans = {"乙": [_cand("slow", "y = 1\n", "y = 1\nslow = 1\n"), _cand("baz", "slow = 1\n", "slow = 1\nbaz = 1\n")]}
    ctl, fleet = _fleet(tmp_path, plans, 1, direction_patience=0)
    assert [(e["id"], e["verdict"]) for e in ctl.entries] == [("slow", "insufficient"), ("baz", "improve")]
    assert "slow = 1\nbaz = 1" in repo.git(ctl.repo, "show", f"{ctl.best}:a.py")   # 证据不足的那个跟着进了最佳版


def test_freed_agent_moves_to_another_direction(tmp_path):
    # 甲只有一个候选，做完之后 Agent 调去乙；乙的两个候选互不依赖，谁先拿到都能改
    plans = {"甲": [_cand("foo", "x = 1\n", "x = 1\nfoo = 1\n")],
             "乙": [_cand("slow", "y = 1\n", "y = 1\nslow = 1\n"), _cand("baz", "\n\n\ny", "\n\n\n# baz\ny")]}
    ctl, fleet = _fleet(tmp_path, plans, 2, direction_patience=0)
    assert sorted(e["id"] for e in ctl.entries) == ["baz", "foo", "slow"]
    assert any("调到「乙」" in m for m in fleet.moves) and ctl.stop_reason == "所有方向都已关闭"
    assert sum(d.slots for d in fleet.directions) == 0


def test_brief_for_one_agent_in_a_fleet():
    cfg = Config(service_cmd=["x"], allowed_paths=["runtime/"], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4}])
    m = {"ttft": 0.01, "tpot": 0.001, "e2e": 0.02}
    entries = [{"n": 1, "id": "foo", "hypothesis": "h", "verdict": "rejected", "stage": "合并", "reason": "冲突",
                "direction": "乙", "slot": "A2"}]
    ctl = SimpleNamespace(cfg=cfg, best_metrics={"W0": m}, entries=entries, stacked=[])
    view = {"slot": "A1", "direction": "甲", "focus": "层", "allowed": ["runtime/layers/"], "stacked": ["s1"],
            "redo": None, "others": [("A2", "乙")],
            "inflight": [{"slot": "A2", "direction": "乙", "id": "bar", "hypothesis": "hb", "changed": ["runtime/x.py"]}]}
    text = brief.render(ctl, 3, view)
    assert "你是 A1，负责「甲」：层。" in text and "A2（乙）" in text and "`runtime/layers/`" in text
    assert "这是你的第 3 个候选" in text and "（s1）" in text
    assert "| A2 | 乙 | bar | hb | runtime/x.py |" in text and "| 1 | 乙 | foo |" in text and "「合并」" in text


def test_direction_paths_must_stay_inside_the_global_scope():
    base = dict(service_cmd=["x"], allowed_paths=["runtime/"], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4}])
    Config(**base, directions=[{"name": "甲", "allowed_paths": ["runtime/ops/"]}])
    with pytest.raises(ValueError, match="超出了全局范围"):
        Config(**base, directions=[{"name": "甲", "allowed_paths": ["server.py"]}])
    with pytest.raises(ValueError, match="不能重复"):
        Config(**base, directions=[{"name": "甲"}, {"name": "甲"}])


def test_agent_process_is_pinned_and_gets_its_input():
    import sys
    from rsi.agents import run_pinned
    code = "import sys, psutil; print(sys.stdin.read().upper(), psutil.Process().cpu_affinity())"
    r = run_pinned([sys.executable, "-c", code], [0, 1], 30, input="brief", capture=True)
    assert r.returncode == 0 and r.stdout.strip() == "BRIEF [0, 1]"


def _ins(cid, anchor):
    return _cand(cid, anchor, f"{anchor}{cid} = 1\n")


def test_one_agent_rotates_through_the_directions_until_the_call_cap(tmp_path):
    plans = {"甲": [_ins("a1", "x = 1\n"), _ins("a2", "x = 1\n")], "乙": [_ins("b1", "y = 1\n")],
             "丙": [_ins("c1", "x = 1\n"), _ins("c2", "y = 1\n")]}
    ctl, fleet = _fleet(tmp_path, plans, 1, rotate=True)
    # 甲 乙 丙 甲，乙 没有更多了（这次调用没有留下改动），丙；之后甲也没有了，丙也没有了
    assert [e["id"] for e in ctl.entries] == ["a1", "b1", "c1", "a2", "c2"]
    assert [e["direction"] for e in ctl.entries] == ["甲", "乙", "丙", "甲", "丙"]
    assert fleet.calls == 8 and not fleet.moves and ctl.stop_reason == "所有方向都已关闭"
    first = (ctl.run_dir / "briefs" / "A1-02.md").read_text(encoding="utf-8")
    assert "你轮流负责这几个方向，每个候选换一个：甲、乙、丙。" in first and "这一轮是「乙」" in first

    (tmp_path / "capped").mkdir()
    ctl, fleet = _fleet(tmp_path / "capped", plans, 1, rotate=True, max_calls=3)
    assert [e["id"] for e in ctl.entries] == ["a1", "b1", "c1"] and fleet.calls == 3


class _ListAgent:
    """单 Agent：按顺序给出候选，"none" 表示这次调用不改。记下每次收到的任务书。"""

    def __init__(self, plan):
        self.plan, self.briefs = list(plan), []

    def propose(self, workspace, context):
        from pathlib import Path
        from rsi.agents import apply_edits
        self.briefs.append((Path(context["brief"]).name, Path(context["brief"]).read_text(encoding="utf-8")))
        c = self.plan.pop(0)
        if c == "none":
            return {"id": "nothing", "hypothesis": "", "expected": ""}
        apply_edits(workspace, c["edits"], c["id"])
        return {k: v for k, v in c.items() if k != "edits"}


def _single(tmp_path, plan, **over):
    tpl = tmp_path / "tpl"
    tpl.mkdir()
    (tpl / "a.py").write_text("x = 1\n\n\n\ny = 1\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = Config(engine_template="tpl", service_cmd=["x"], allowed_paths=["a.py"], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4}], **over)
    agent = _ListAgent(plan)
    ctl = FakeCtl(cfg, agent, tmp_path, run_dir)
    ctl.setup()
    ctl.loop()
    return ctl, agent


def test_keep_going_uses_up_the_calls(tmp_path):
    plan = [_cand("foo", "x = 1\n", "x = 1\nfoo = 1\n"), "none", "none",
            _cand("bar", "y = 1\n", "y = 1\nbar = 2\n"), "none", "none"]
    ctl, agent = _single(tmp_path, plan, max_calls=5, keep_going=True)
    assert ctl.calls == 5 and ctl.stop_reason == "已用满 5 次 Agent 调用"
    assert [e["id"] for e in ctl.entries] == ["foo", "bar"] and all(e["verdict"] == "improve" for e in ctl.entries)
    names = [b[0] for b in agent.briefs]
    assert names == ["agent-01-brief.md", "agent-02-brief.md", "agent-02-brief-retry1.md",
                     "agent-02-brief-retry2.md", "agent-03-brief.md"]
    assert "没有留下改动" not in agent.briefs[1][1]
    assert "包括这一次还剩 3 次" in agent.briefs[2][1] and "包括这一次还剩 2 次" in agent.briefs[3][1]
    assert "没有留下改动" not in agent.briefs[4][1]       # 成功提交过一个候选，提示就不再出现


def test_without_keep_going_one_empty_call_ends_the_loop(tmp_path):
    plan = [_cand("foo", "x = 1\n", "x = 1\nfoo = 1\n"), "none", "none"]
    ctl, agent = _single(tmp_path, plan, max_calls=5)
    assert ctl.calls == 2 and ctl.stop_reason == "Agent 没有留下改动" and len(agent.briefs) == 2


def test_nohint_config_differs_only_in_direction_focus():
    from rsi.config import load
    a, b = load("task.toml"), load("task.nohint.toml")
    assert [d.name for d in a.directions] == [d.name for d in b.directions]
    assert all(x.focus != y.focus for x, y in zip(a.directions, b.directions))
    strip = lambda c: c.model_dump(exclude={"directions"})
    assert strip(a) == strip(b)
