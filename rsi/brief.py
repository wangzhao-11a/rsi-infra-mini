"""给 Agent 的任务书。裁判在每一轮开始前写好：规则、负载、最佳版的实测数字、已经试过什么。"""
from __future__ import annotations

LABEL = {"ttft": "TTFT", "tpot": "TPOT", "e2e": "端到端时延"}
NAMES = {"improve": "改善", "insufficient": "证据不足", "regress": "退化", "rejected": "拒收"}


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.2f}"


def _cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def render(ctl, n: int, view: dict | None = None) -> str:
    """单 Agent 时 n 是全局轮次。多 Agent 时 view 描述这个 Agent 的方向和别人在做什么，n 是它自己的第几个候选。"""
    cfg = ctl.cfg
    targets = "、".join(LABEL[t] for t in cfg.targets)
    paths = "、".join(f"`{p}`" for p in (view["allowed"] if view else cfg.allowed_paths))
    L = [
        "# 任务", "",
        "你在给一个推理服务做性能优化。当前目录是引擎源码。",
        f"目标：降低主负载的{targets}，并且不让任何一个负载的 TTFT、TPOT、端到端时延变差。", ""]
    if view and view.get("rotation"):
        L += ["# 这一轮的方向", "",
              f"你轮流负责这几个方向，每个候选换一个：{'、'.join(view['rotation'])}。",
              f"这一轮是「{view['direction']}」：{view['focus'] or '没有补充说明'}。",
              "这一轮只在这个方向里找改动。", ""]
    elif view:
        others = "、".join(f"{s}（{d}）" for s, d in view["others"]) or "没有"
        L += ["# 你的方向", "",
              f"你是 {view['slot']}，负责「{view['direction']}」：{view['focus'] or '没有补充说明'}。",
              f"同时在做别的方向的 Agent：{others}。它们的改动成为最佳版之后，你下一轮的工作区会包含这些改动。",
              "只在你的方向里找改动，别的方向留给负责它的 Agent。", ""]
    L += [
        "# 规则", "",
        "这些规则由裁判程序强制执行。它只看你留下的文件差异和实测结果，不看你的说明。", "",
        f"- 只能修改这些路径下的文件：{paths}。改动落到别处，整个候选拒收。",
        "- 输出必须和基线一致。裁判用固定的提示词做贪心解码回放，词元序列出现实质分叉，"
        f"或者 logprob 漂移超过 {cfg.drift_tol:g}，拒收。浮点运算顺序变化带来的更小差异是允许的。",
        "- 不得降低数值精度：不能把计算改成更低精度的数据类型（例如 float64 改成 float32、float16），"
        "也不能用近似算法代替原来的计算。上面的漂移上限就是按双精度定的，单精度的误差在 1e-7 量级，一定拒收。",
        "- 一轮只做一处改动，对应一个假设。几处改动混在一起，裁判没法归因。",
        "- 你不能运行代码，也不需要自己测。裁判会起服务实测，结果写进下一轮的任务书。",
        "- 觉得没有值得做的改动了，就不要改任何文件，直接说明理由。", "",
        "# 负载", "",
        "TTFT 是首个词元的时延，主要由预填充决定；TPOT 是之后每个词元的间隔；端到端是整个请求。"
        "下表是当前最佳版的实测值，单位毫秒。", "",
        "| 负载 | 角色 | 输入词元数 | 输出词元数 | TTFT | TPOT | 端到端 |",
        "|---|---|---|---|---|---|---|",
    ]
    for wl in cfg.visible:   # 留出负载不写进任务书
        m = ctl.best_metrics[wl.name]
        role = "主负载" if wl.role == "primary" else "守卫"
        L.append(f"| {wl.name} {wl.desc} | {role} | {wl.prompt_len} | {wl.max_tokens} | "
                 f"{_ms(m['ttft'])} | {_ms(m['tpot'])} | {_ms(m['e2e'])} |")

    # 服务怎么启动也要告诉 Agent。不写的话，它会去"优化"环境里已经定死的东西，例如线程数。
    cmd = " ".join(c.format(python="python", port="<端口>") for c in cfg.service_cmd)
    L += ["", "# 运行环境", "",
          "每次测量都重新启动服务，" + ("一次只发一个请求。" if all(w.concurrency == 1 for w in cfg.visible)
                                 else "请求有并发。"), ""]
    if cfg.service_desc:
        L += [cfg.service_desc.strip(), ""]
    L += [f"- 启动命令：`{cmd}`" if not cfg.service_desc else "- 启动方式见上",
          "- 环境变量：" + ("、".join(f"`{k}={v}`" for k, v in cfg.service_env.items()) or "没有额外设置"),
          "- 绑核：" + (f"服务进程绑在 {len(cfg.service_cpus)} 个逻辑核上" if cfg.service_cpus else "不绑")]

    accepted = sum(e["verdict"] == "improve" for e in ctl.entries)
    where = f"这是你的第 {n} 个候选。" if view else f"第 {n} 轮。"
    L += ["", "# 现在的位置", "", f"{where}相对基线已经有 {accepted} 处改动成为最佳版。"]
    stacked = view["stacked"] if view else ctl.stacked
    if stacked:
        L.append(f"工作区检出的是最佳版再叠加 {len(stacked)} 个“证据不足”的候选（{'、'.join(stacked)}）："
                 "它们没有测出退化，也没有测出收益。你可以在它们之上继续改。")
    else:
        L.append("工作区检出的就是当前最佳版。")
    if not view and getattr(ctl, "idle", 0):
        # 只说还有几次机会，不给任何方向上的提示：这一条是用来和分方向的任务书对照的
        left = ctl.cfg.max_calls - ctl.calls + 1
        L.append(f"上一次调用你没有留下改动。这次运行一共可以调用你 {ctl.cfg.max_calls} 次，包括这一次还剩 {left} 次。"
                 "请换个地方再找找；确实没有值得做的改动，就不要改。")
    if view and view.get("redo"):
        r = view["redo"]
        L.append(f"你上一个候选 {r['id']}（{_cell(r['hypothesis'])}）没有验收：{r['reason']}。"
                 "工作区已经是新的最佳版。这个想法如果还成立，请在它之上重做一遍。")

    if view:
        L += ["", "# 正在排队或测量的候选", ""]
        if view["inflight"]:
            L += ["| Agent | 方向 | 候选 | 假设 | 改动文件 |", "|---|---|---|---|---|"]
            L += [f"| {i['slot']} | {i['direction']} | {_cell(i['id'])} | {_cell(i['hypothesis'])} | "
                  f"{'、'.join(i['changed'])} |" for i in view["inflight"]]
            L += ["", "不要重复这些改动。它们的结论出来之后会出现在下一节的表里。"]
        else:
            L.append("没有。")

    L += ["", "# 已经试过的", ""]
    if ctl.entries and view:
        L += ["| 轮 | 方向 | 候选 | 假设 | 结论 | 判定环节 | 说明 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {e['n']} | {e.get('direction', '—')} | {_cell(e['id'])} | {_cell(e['hypothesis'])} | "
              f"{NAMES[e['verdict']]} | {e['stage']} | {_cell(e['reason'])} |" for e in ctl.entries]
    elif ctl.entries:
        L += ["| 轮 | 候选 | 假设 | 结论 | 判定环节 | 说明 |", "|---|---|---|---|---|---|"]
        L += [f"| {e['n']} | {_cell(e['id'])} | {_cell(e['hypothesis'])} | {NAMES[e['verdict']]} | "
              f"{e['stage']} | {_cell(e['reason'])} |" for e in ctl.entries]
    if ctl.entries:
        L += ["", "结论的含义：改善，成为新的最佳版；证据不足，测不出差异，没有成为最佳版；"
                  "退化，实测变慢，已丢弃；拒收，没有通过校验，已丢弃。"
              + ("判定环节是「合并」的，是别人的改动先成为了最佳版，这个候选和它冲突，退回给提出它的 Agent 重做。"
                 if view else "")]
    else:
        L.append("还没有。")

    L += ["", "# 回复格式", "",
          "改完文件后，用下面这样一个 JSON 结束回复，id 用小写英文和短横线：", "",
          '{"id": "short-name", "hypothesis": "改了什么，为什么会更快", "expected": "预期哪个指标变化多少"}', ""]
    return "\n".join(L)
