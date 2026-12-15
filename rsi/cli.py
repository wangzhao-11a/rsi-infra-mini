"""命令行入口：python -m rsi run"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from .agents import ClaudeAgent, CommandAgent, ScriptedAgent
from .config import load
from .controller import Controller
from .demo_candidates import DEMO_PLAN

RUN_OPTS = ("agent", "agent_model", "agent_cmd", "max_candidates", "patience")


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
    run.add_argument("--resume", metavar="RUN_DIR", help="接着跑一次中断或停下的运行，给出它在 runs/ 下的目录")
    aa = sub.add_parser("aa", help="只做 A/A 标定，用来体检测量环境")
    aa.add_argument("--config", default="task.toml", help="任务配置，默认 task.toml")
    args = ap.parse_args()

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
    if opts.get("agent_cmd"):
        agent = CommandAgent(opts["agent_cmd"], run_dir)
    elif opts.get("agent") == "claude":
        agent = ClaudeAgent(run_dir, model=opts.get("agent_model") or "sonnet")
    else:
        agent = ScriptedAgent(DEMO_PLAN)
    Controller(cfg, agent, root, run_dir).run(resume=bool(args.resume))
