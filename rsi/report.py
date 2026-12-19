"""把一次运行的结果写成 report.md。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .stats import METRICS

LABEL = {"ttft": "TTFT", "tpot": "TPOT", "e2e": "端到端"}
NAMES = {"improve": "改善", "insufficient": "证据不足", "regress": "退化", "rejected": "拒收"}
ROLE = {"primary": "（主）", "guard": "（守卫）", "holdout": "（留出）"}
ABLATION = {
    "needed": "有独立贡献",
    "unclear": "测不出差异，可以考虑去掉",
    "coupled": "它改的那些行已经被后面的改动改写，无法单独回退",
    "broken": "去掉后服务跑不起来，后面的改动依赖它",
}
NOT_DONE = [
    "L2 逐位置 logprob 对比（teacher forcing）和 L3 任务级精度评测",
    "配置扫描基线（B1）、理论下界估算",
    "经验库沉淀、跨任务学习曲线、面向 Agent 的已知答案任务集",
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


def _fleet(f: dict) -> list[str]:
    L = ["### 3.1　多 Agent 分工", "",
         "想是并行的，测是串行的：同一台机器上同时压测两个版本会互相干扰，所以设备只有一条队列。"
         "队列先把排队的候选都快筛一遍，再挑快筛最快的做完整比较。最佳版变了，排队的候选挪到新最佳版之上重新快筛；"
         "挪不过去就退回给提出它的 Agent 重做（判定环节「合并」）。", ""]
    rows = [[d["name"], d["proposals"], d["accepted"], f"{d['speedup']:.2f} 倍", f"{d['agent_s']:.0f}",
             f"{d['device_s']:.0f}", d["closed"] or "开着"] for d in f["directions"]]
    L += _table(["方向", "提交的候选", "成为最佳版", "累计提速（主负载端到端）", "Agent 秒", "设备秒", "结束时"], rows)
    util = f["device_s"] / f["wall_s"] if f["wall_s"] else 0.0
    L += [f"- 闭环 {f['wall_s']:.0f} 秒里，设备在测量的时间占 {util * 100:.0f}%，其余时间在等 Agent 交候选。",
          f"- Agent 时间合计 {f['agent_s']:.0f} 秒，是 {f['agents']} 个 Agent 并行的总和，不计入下面的时间账。",
          f"- 候选从提交到开始验收平均排队 {f['mean_wait_s']:.0f} 秒；最佳版变化后重新快筛 {f['rescreens']} 次；"
          f"合并冲突退回重做 {f['conflicts']} 次。"]
    if f["dropped"]:
        L.append(f"- 停下时还有 {f['dropped']} 个候选在排队，没有验收。")
    if f["moves"]:
        L.append("- 名额调动：" + "；".join(f["moves"]) + "。")
    return L + [""]


def write(ctl) -> Path:
    cfg = ctl.cfg
    costs = [c["cost_usd"] for c in ctl.agent_calls if c.get("cost_usd")]
    L: list[str] = ["# RSI-Infra-Mini 实验报告", ""]
    L += [f"- 时间：{datetime.now():%Y-%m-%d %H:%M}，总耗时 {ctl.total:.0f} 秒",
          f"- 基线提交 `{ctl.baseline[:12]}`，最佳版提交 `{ctl.best[:12]}`",
          f"- 目标指标：{'、'.join(LABEL[t] for t in cfg.targets)}；允许修改的路径：{'、'.join(cfg.allowed_paths)}",
          f"- 候选 {len(ctl.entries)} 个，其中成为最佳版的 {sum(e['verdict'] == 'improve' for e in ctl.entries)} 个；"
          f"闭环结束的原因：{ctl.stop_reason or '—'}"]
    if ctl.fleet:
        f = ctl.fleet
        if f.get("rotate"):
            L.append(f"- 轮换：{f['agents']} 个 Agent 依次拿 {len(f['directions'])} 个方向的任务书，调用 {f['calls']} 次，见 3.1 节")
        else:
            L.append(f"- 多 Agent：{f['agents']} 个 Agent 并行，{len(f['directions'])} 个方向；测量只有一条队列，见 3.1 节")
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
        rows.append([f"{wl.name} {wl.desc}{ROLE[wl.role]}", f"{wl.prompt_len} / {wl.max_tokens}", z["n"],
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
            name = wl.name + ROLE[wl.role]
            for m in METRICS:
                c = f["cis"][m]
                rows.append([name, LABEL[m], _ms(f["before"][m]), _ms(f["after"][m]), _pct(c.ratio),
                             f"{_pct(c.lo)} 到 {_pct(c.hi)}"])
            rows.append([name, "吞吐（词元/秒）", f"{f['before']['tps']:.0f}", f"{f['after']['tps']:.0f}",
                         _pct(f["after"]["tps"] / f["before"]["tps"]), "—"])
        L += _table(["负载", "指标", "基线（ms）", "最佳版（ms）", "变化", "95% 区间"], rows)
        L += ["### 2.1　分位数与 goodput", "",
              "分位数把多轮里的逐请求记录合并后计算，不是各轮均值的分位数。goodput 不参与判定，"
              "用来补充检查平均提速是否以一部分请求超过 SLA 为代价。", ""]
        qrows = []
        for wl in cfg.workloads:
            f = ctl.final[wl.name]
            for m in METRICS:
                qrows.append([wl.name + ROLE[wl.role], LABEL[m],
                              _ms(f["before_extra"][f"p50_{m}"]), _ms(f["after_extra"][f"p50_{m}"]),
                              _ms(f["before_extra"][f"p95_{m}"]), _ms(f["after_extra"][f"p95_{m}"]),
                              _ms(f["before_extra"][f"p99_{m}"]), _ms(f["after_extra"][f"p99_{m}"])])
        L += _table(["负载", "指标", "基线 p50", "最佳版 p50", "基线 p95", "最佳版 p95",
                     "基线 p99", "最佳版 p99"], qrows)
        sla_wls = [w for w in cfg.workloads
                   if any(getattr(w, f"{m}_sla_ms", None) is not None for m in METRICS)]
        if sla_wls:
            grows = []
            for wl in sla_wls:
                f = ctl.final[wl.name]
                sla = "、".join(f"{LABEL[m]}≤{getattr(wl, f'{m}_sla_ms'):g}ms" for m in METRICS
                                if getattr(wl, f"{m}_sla_ms", None) is not None)
                grows.append([wl.name + ROLE[wl.role], sla,
                              f"{f['before_extra']['goodput']:.1f}（{f['before_extra']['good_frac'] * 100:.1f}%）",
                              f"{f['after_extra']['goodput']:.1f}（{f['after_extra']['good_frac'] * 100:.1f}%）",
                              f"{f['after_extra']['goodput'] / f['before_extra']['goodput']:.3f}"
                              if f["before_extra"]["goodput"] else "—"])
            L += ["goodput = 满足 SLA 的请求的输出词元吞吐（tok/s），括号里是达标请求占比。", ""]
            L += _table(["负载", "SLA", "基线 goodput（达标率）", "最佳版 goodput（达标率）", "比值"], grows)
        L.append("")
        held = [w for w in cfg.workloads if w.role == "holdout"]
        if held:
            L += ["留出负载在闭环里没有出现过：任务书不写它，判定不用它，这里是第一次测。"
                  "它用来检验优化是不是只对见过的负载有效。"]
            L += [f"- {w.name} {w.desc}（输入 {w.prompt_len}、输出 {w.max_tokens}、并发 {w.concurrency}）："
                  f"{NAMES.get(ctl.final[w.name].get('verdict'), '—')}" for w in held]
            L.append("")
        L += ["最佳版相对基线的全部源码差异在 `final.diff`。", ""]

    L += ["## 3　候选清单", ""]
    rows = []
    for e in ctl.entries:
        ratio = "—"
        if "primary" in e:
            c = e["primary"]["e2e"]
            ratio = f"{_pct(c['ratio'])}（{_pct(c['lo'])} 到 {_pct(c['hi'])}）"
        who = [f"{e.get('direction', '—')} · {e.get('slot', '—')}"] if ctl.fleet else []
        rows.append([e["n"], *who, e["id"], e["hypothesis"], e.get("expected") or "—", "、".join(e["changed"]),
                     NAMES[e["verdict"]], e["stage"], e["reason"], ratio])
    L += _table(["#", *(["方向 · Agent"] if ctl.fleet else []), "候选", "假设", "Agent 的预期", "改动文件", "结论",
                 "判定环节", "说明", "主负载端到端变化（95% 区间）"], rows)
    if ctl.fleet:
        L += ["表按验收完成的先后排列。每个候选的目录里有 `edit-changes.diff`（相对它所挪到的最佳版）、"
              "`source-changes.diff`（相对基线）和 `result.json`。每个 Agent 每一轮的任务书在 `briefs/` 下。", ""]
        L += _fleet(ctl.fleet)
    else:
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
        rows = [[c["round"] or "—", ids.get(c["round"], "（没有留下改动）"), c.get("turns", "—"),
                 f"{c['cost_usd']:.3f}" if c.get("cost_usd") else "—", c.get("denials", 0)] for c in ctl.agent_calls]
        L += _table(["轮", "候选", "Agent 交互轮数", "美元", "被拒绝的操作数"], rows)

    L += ["## 6　这个最小版没有做的", ""] + [f"- {x}" for x in NOT_DONE] + [""]

    path = ctl.run_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
