"""把一次运行的结果写成 report.md。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .stats import METRICS

LABEL = {"ttft": "TTFT", "tpot": "TPOT", "e2e": "端到端"}
NAMES = {"improve": "改善", "insufficient": "证据不足", "regress": "退化", "rejected": "拒收"}
ABLATION = {
    "needed": "有独立贡献",
    "unclear": "测不出差异，可以考虑去掉",
    "coupled": "它改的那些行已经被后面的改动改写，无法单独回退",
    "broken": "去掉后服务跑不起来，后面的改动依赖它",
}
NOT_DONE = [
    "L2 逐位置 logprob 对比（teacher forcing）和 L3 任务级精度评测",
    "配置扫描基线（B1）、理论下界估算",
    "经验库沉淀、跨任务学习曲线、已知答案任务集",
    "Agent 进程的独立用户隔离；Agent 不能自己跑剖析",
    "吞吐只记录不参与判定；噪声只在基线版上标定一次；消融只看主负载",
]


def _pct(ratio: float) -> str:
    return f"{(ratio - 1) * 100:+.1f}%"


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.2f}"


def _cell(text) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return out + [""]


def write(ctl) -> Path:
    cfg = ctl.cfg
    costs = [c["cost_usd"] for c in ctl.agent_calls if c.get("cost_usd")]
    L: list[str] = ["# RSI-Infra-Mini 实验报告", ""]
    L += [f"- 时间：{datetime.now():%Y-%m-%d %H:%M}，总耗时 {ctl.total:.0f} 秒",
          f"- 基线提交 `{ctl.baseline[:12]}`，最佳版提交 `{ctl.best[:12]}`",
          f"- 目标指标：{'、'.join(LABEL[t] for t in cfg.targets)}；允许修改的路径：{'、'.join(cfg.allowed_paths)}",
          f"- 候选 {len(ctl.entries)} 个，其中成为最佳版的 {sum(e['verdict'] == 'improve' for e in ctl.entries)} 个；"
          f"闭环结束的原因：{ctl.stop_reason or '—'}"]
    if costs:
        L.append(f"- Agent：claude 命令行，模型 {ctl.agent_calls[0].get('model')}，调用 {len(ctl.agent_calls)} 次，"
                 f"共 {sum(costs):.2f} 美元（按列表价折算）")
    L.append("")

    L += ["## 1　A/A 标定", "",
          "同一份基线源码当作 A 和 B 走完整的比较流程。每轮噪声是各轮 log(B/A) 的均方根；"
          "容差是同版本做一次比较时比值偏离 1 的 95% 范围，按轮数折算，轮数越多越窄。", ""]
    rows = []
    for wl in cfg.workloads:
        a, z = ctl.aa[wl.name], ctl.noise[wl.name]
        t, t_max = ctl.tol(wl.name, cfg.rounds), ctl.tol(wl.name, cfg.max_rounds)
        rows.append([f"{wl.name} {wl.desc}", f"{wl.prompt_len} / {wl.max_tokens}", z["n"],
                     f"{z['rms']['e2e'] * 100:.1f}%", *(f"{t[m] * 100:.1f}%" for m in METRICS),
                     f"{t_max['e2e'] * 100:.1f}%" if wl.role == "primary" else "—",
                     f"{a['exceeds_1pct'] * 100:.0f}%", f"{a['false_positive'] * 100:.0f}%"])
    L += _table(["负载", "输入 / 输出", "A/A 轮数", "端到端每轮噪声",
                 f"TTFT 容差（{cfg.rounds} 轮）", "TPOT 容差", "端到端容差", f"端到端容差（{cfg.max_rounds} 轮）",
                 "同版本差异超过 1% 的比例", "新规则误判率（样本内）"], rows)
    L += ["基线回放两次逐位一致。" if ctl.deterministic else "注意：基线回放两次不一致，正确性阈值需要重新标定。", ""]

    L += ["## 2　基线与最佳版", ""]
    if not ctl.final:
        L += ["没有候选成为最佳版，交付的仍是基线。", ""]
    else:
        rows = []
        for wl in cfg.workloads:
            f = ctl.final[wl.name]
            for m in METRICS:
                c = f["cis"][m]
                rows.append([wl.name, LABEL[m], _ms(f["before"][m]), _ms(f["after"][m]), _pct(c.ratio),
                             f"{_pct(c.lo)} 到 {_pct(c.hi)}"])
            rows.append([wl.name, "吞吐（词元/秒）", f"{f['before']['tps']:.0f}", f"{f['after']['tps']:.0f}",
                         _pct(f["after"]["tps"] / f["before"]["tps"]), "—"])
        L += _table(["负载", "指标", "基线（ms）", "最佳版（ms）", "变化", "95% 区间"], rows)
        L += ["最佳版相对基线的全部源码差异在 `final.diff`。", ""]

    L += ["## 3　候选清单", ""]
    rows = []
    for e in ctl.entries:
        ratio = "—"
        if "primary" in e:
            c = e["primary"]["e2e"]
            ratio = f"{_pct(c['ratio'])}（{_pct(c['lo'])} 到 {_pct(c['hi'])}）"
        rows.append([e["n"], e["id"], e["hypothesis"], e.get("expected") or "—", "、".join(e["changed"]),
                     NAMES[e["verdict"]], e["stage"], e["reason"], ratio])
    L += _table(["#", "候选", "假设", "Agent 的预期", "改动文件", "结论", "判定环节", "说明",
                 "主负载端到端变化（95% 区间）"], rows)
    L += ["每个候选的目录里有 `edit-changes.diff`（相对编辑起点）、`source-changes.diff`（相对基线）和 `result.json`。"
          "每一轮给 Agent 的任务书是 `agent-NN-brief.md`。", ""]

    L += ["## 4　留一消融", ""]
    if not ctl.ablation:
        L += ["最佳版里的改动不足两处，或者消融被关掉了，没有做。", ""]
    else:
        L += ["从最佳版里单独回退每一处改动，在主负载上和最佳版比较。", ""]
        rows = []
        for a in ctl.ablation:
            c = a.get("cis", {}).get("e2e")
            rows.append([a["n"] or "—", a["id"], NAMES.get(a["verdict"], "—"),
                         f"{_pct(c['ratio'])}（{_pct(c['lo'])} 到 {_pct(c['hi'])}）" if c else "—",
                         ABLATION[a["status"]]])
        L += _table(["#", "改动", "当初的结论", "去掉后主负载端到端的变化（95% 区间）", "消融结论"], rows)

    L += ["## 5　时间账", ""]
    clock = dict(ctl.clock)
    clock["其他（git、统计、停服务）"] = max(ctl.total - sum(clock.values()), 0.0)
    rows = [[k, f"{v:.1f}", f"{v / ctl.total * 100:.0f}%"] for k, v in sorted(clock.items(), key=lambda kv: -kv[1])]
    L += _table(["环节", "秒", "占比"], rows)
    if ctl.agent_calls:
        ids = {e["n"]: e["id"] for e in ctl.entries}
        rows = [[c["round"], ids.get(c["round"], "（没有留下改动）"), c.get("turns", "—"),
                 f"{c['cost_usd']:.3f}" if c.get("cost_usd") else "—", c.get("denials", 0)] for c in ctl.agent_calls]
        L += _table(["轮", "候选", "Agent 交互轮数", "美元", "被拒绝的操作数"], rows)

    L += ["## 6　这个最小版没有做的", ""] + [f"- {x}" for x in NOT_DONE] + [""]

    path = ctl.run_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
