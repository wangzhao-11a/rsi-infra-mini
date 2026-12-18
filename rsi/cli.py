"""命令行入口：python -m rsi run"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from .agents import ClaudeAgent, CommandAgent, ScriptedAgent, ScriptedFleetAgent
from .config import load
from .controller import Controller
from .demo_candidates import DEMO_PLAN, FLEET_PLAN
from .fleet import Fleet
from .h2h import run as h2h_run
from .judgebench import JudgeBench

RUN_OPTS = ("agent", "agent_model", "agent_cmd", "max_candidates", "patience", "time_budget", "max_calls", "keep_going")


def main() -> None:
    ap = argparse.ArgumentParser(prog="rsi", description="RSI-Infra-Mini：推理引擎自动优化闭环的最小实现")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="建基线、A/A 标定、跑闭环、消融、出报告")
    run.add_argument("--config", default="task.toml", help="任务配置，默认 task.toml")
    run.add_argument("--agent", choices=["scripted", "claude"], help="scripted：内置的七个演示候选（默认）；claude：本机的 claude 命令行")
    run.add_argument("--agent-model", help="--agent claude 用的模型，默认 sonnet")
    run.add_argument("--agent-cmd", help="用任意外部命令当 Agent，优先于 --agent")
    run.add_argument("--max-candidates", type=int, help="候选个数上限，覆盖配置里的值")
    run.add_argument("--patience", type=int, help="连续这么多个候选没有成为最佳版就停，覆盖配置里的值")
    run.add_argument("--time-budget", type=float, help="时间预算（秒），覆盖配置里的值")
    run.add_argument("--max-calls", type=int, help="调用 Agent 的总次数上限，没有留下改动的那次也算，覆盖配置里的值")
    run.add_argument("--keep-going", action="store_true", default=None,
                     help="Agent 没有留下改动时不结束，接着调用，直到用满 --max-calls")
    run.add_argument("--resume", metavar="RUN_DIR", help="接着跑一次中断或停下的运行，给出它在 runs/ 下的目录")
    aa = sub.add_parser("aa", help="只做 A/A 标定，用来体检测量环境")
    aa.add_argument("--config", default="task.toml", help="任务配置，默认 task.toml")
    fl = sub.add_parser("fleet", help="多 Agent：每个方向一个 Agent 并行地想，测量排一条队")
    fl.add_argument("--config", default="task.toml", help="任务配置，默认 task.toml；方向在 [[directions]] 里")
    fl.add_argument("--agent", choices=["scripted", "claude"], default="scripted",
                    help="scripted：演示候选按方向分给各 Agent（默认，不调用模型）；claude：每个 Agent 一个 claude 命令行，花额度")
    fl.add_argument("--agent-model", default="sonnet", help="--agent claude 用的模型，默认 sonnet")
    fl.add_argument("--agents", type=int, help="Agent 个数，覆盖配置里的值")
    fl.add_argument("--rotate", action="store_true",
                    help="每个候选换下一个方向；配合 --agents 1，就是 1 个 Agent 依次拿各个方向的任务书")
    fl.add_argument("--max-calls", type=int, default=0, help="调用 Agent 的总次数上限，默认不限")
    fl.add_argument("--think", type=float, default=6.0, help="脚本 Agent 每个候选假装想多少秒，默认 6")
    fl.add_argument("--max-candidates", type=int, help="候选个数上限，覆盖配置里的值")
    fl.add_argument("--time-budget", type=float, help="时间预算（秒），覆盖配置里的值")
    hh = sub.add_parser("h2h", help="头对头：几次运行各自的最佳版放在一起测，不调用 Agent")
    hh.add_argument("runs", nargs="+",
                    help="运行在 runs/ 下的目录；写成 目录@N 时取候选 N 成为最佳版时的源码，而不是最后的最佳版")
    hh.add_argument("--labels", nargs="+", help="每次运行在报告里的名字；# 前面相同的算一组，例如 单Agent#1")
    hh.add_argument("--rounds", type=int, default=6, help="每个负载测几轮，默认 6")
    jb = sub.add_parser("judgebench", help="裁判对照实验：单次规则和配对规则判同一批答案已知的候选")
    jb.add_argument("--config", default="task.toml", help="任务配置，默认 task.toml；只用其中的主负载")
    jb.add_argument("--nulls", type=int, default=12, help="无效改动的个数，默认 12")
    jb.add_argument("--repeats", type=int, default=4, help="每档真实改进重复几次，默认 4")
    jb.add_argument("--truth-rounds", type=int, default=10, help="测真实改进参考幅度的轮数，默认 10")
    args = ap.parse_args()

    if args.cmd == "h2h":
        specs = [r.rsplit("@", 1) if "@" in r else (r, None) for r in args.runs]
        runs = [Path(p).resolve() for p, _ in specs]
        cuts = [int(c) if c else None for _, c in specs]
        root = runs[0].parent.parent
        run_dir = root / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-h2h")
        run_dir.mkdir(parents=True)
        h2h_run(root, run_dir, runs, args.labels or [r.name for r in runs], args.rounds, cuts)
        return
    if args.cmd == "run" and args.resume:
        run_dir = Path(args.resume).resolve()
        root = run_dir.parent.parent
        cfg = load(run_dir / "task.toml")
        opts = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    else:
        cfg_path = Path(args.config).resolve()
        cfg, root = load(cfg_path), cfg_path.parent
        run_dir = root / "runs" / datetime.now().strftime(f"%Y%m%d-%H%M%S-{args.cmd}")
        run_dir.mkdir(parents=True)
        shutil.copyfile(cfg_path, run_dir / "task.toml")   # 配置跟着结果走
        opts = {}
    if args.cmd == "fleet":
        if args.agents:
            cfg.agents = args.agents
        if args.max_candidates is not None:
            cfg.max_candidates = args.max_candidates
        if args.time_budget is not None:
            cfg.time_budget_s = args.time_budget
        if args.agent == "claude":
            agents = [ClaudeAgent(run_dir / "agents" / f"A{i + 1}", model=args.agent_model) for i in range(cfg.agents)]
            for a in agents:
                a.run_dir.mkdir(parents=True, exist_ok=True)
        else:
            shared = ScriptedFleetAgent(FLEET_PLAN, think_s=args.think)
            agents = [shared] * cfg.agents
        ctl = Controller(cfg, None, root, run_dir)
        Fleet(ctl, agents, root, rotate=args.rotate, max_calls=args.max_calls).run()
        return
    if args.cmd == "judgebench":
        JudgeBench(cfg, root, run_dir, nulls=args.nulls, repeats=args.repeats, truth_rounds=args.truth_rounds).run()
        return
    if args.cmd == "aa":
        ctl = Controller(cfg, None, root, run_dir)
        ctl.setup()
        ctl.calibrate()
        return

    # 命令行上明确给了的选项覆盖上一次的，没给的沿用
    opts.update({k: getattr(args, k) for k in RUN_OPTS if getattr(args, k) is not None})
    (run_dir / "run.json").write_text(json.dumps(opts, ensure_ascii=False, indent=1), encoding="utf-8")
    if opts.get("max_candidates") is not None:
        cfg.max_candidates = opts["max_candidates"]
    if opts.get("patience") is not None:
        cfg.patience = opts["patience"]
    if opts.get("time_budget") is not None:
        cfg.time_budget_s = opts["time_budget"]
    if opts.get("max_calls") is not None:
        cfg.max_calls = opts["max_calls"]
    if opts.get("keep_going") is not None:
        cfg.keep_going = opts["keep_going"]
    if cfg.keep_going and not cfg.max_calls:
        ap.error("--keep-going 需要同时给出 --max-calls，否则 Agent 一直没有改动时闭环停不下来")
    if opts.get("agent_cmd"):
        agent = CommandAgent(opts["agent_cmd"], run_dir)
    elif opts.get("agent") == "claude":
        agent = ClaudeAgent(run_dir, model=opts.get("agent_model") or "sonnet")
    else:
        agent = ScriptedAgent(DEMO_PLAN)
    Controller(cfg, agent, root, run_dir).run(resume=bool(args.resume))
