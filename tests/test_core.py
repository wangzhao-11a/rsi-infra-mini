"""裁判逻辑的单元测试。不需要起服务。"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rsi import brief, repo
from rsi.agents import AgentError, CommandAgent, parse_card
from rsi.config import Config
from rsi.controller import safe_id
from rsi.correctness import check
from rsi.loadgen import make_prompt
from rsi.repo import out_of_scope
from rsi.stats import CI, cis_from_rounds, judge, noise_from_aa, ratio_ci, tolerance

TOL = {"ttft": 0.02, "tpot": 0.02, "e2e": 0.02}


def _cis(e2e: CI, other: CI = CI(1.0, 0.99, 1.01, 3)) -> dict:
    return {"ttft": other, "tpot": other, "e2e": e2e}


def test_ratio_ci_brackets_a_clear_gain():
    ci = ratio_ci([100.0, 101.0, 99.0], [80.0, 81.5, 79.0])
    assert 0.78 < ci.ratio < 0.82
    assert ci.lo < ci.ratio < ci.hi < 0.9


def test_ratio_ci_is_wide_when_rounds_disagree():
    ci = ratio_ci([100.0, 100.0, 100.0], [90.0, 110.0, 100.0])
    assert ci.lo < 0.9 and ci.hi > 1.1


def test_single_round_gives_no_evidence():
    ci = ratio_ci([100.0], [50.0])
    assert ci.lo == 0.0 and ci.hi == float("inf")
    assert judge(_cis(ci), TOL, ["e2e"]) == "insufficient"


def test_judge_three_states():
    assert judge(_cis(CI(0.90, 0.88, 0.92, 3)), TOL, ["e2e"]) == "improve"
    assert judge(_cis(CI(0.99, 0.97, 1.01, 3)), TOL, ["e2e"]) == "insufficient"
    assert judge(_cis(CI(1.10, 1.05, 1.15, 3)), TOL, ["e2e"]) == "regress"


def test_gain_inside_tolerance_is_not_an_improvement():
    # 区间整体低于 1，但没有低过 1 − 容差
    assert judge(_cis(CI(0.985, 0.981, 0.989, 5)), TOL, ["e2e"]) == "insufficient"


def test_regression_on_any_metric_vetoes_a_target_gain():
    cis = _cis(CI(0.80, 0.78, 0.82, 3))
    cis["tpot"] = CI(1.20, 1.10, 1.30, 3)
    assert judge(cis, TOL, ["e2e"]) == "regress"


def test_noise_is_rms_of_log_ratios_around_zero():
    # 同版本的真值是 1，系统性偏移也要算进噪声，所以不减均值
    assert abs(noise_from_aa([np.exp(0.03)] * 6) - 0.03) < 1e-12
    assert abs(noise_from_aa([np.exp(0.04), np.exp(-0.04)]) - 0.04) < 1e-12


def test_tolerance_has_a_floor_and_narrows_with_rounds():
    assert tolerance(0.0005, n_obs=18, rounds=3, floor=0.01) == 0.01
    t3, t7 = tolerance(0.05, 18, 3, 0.01), tolerance(0.05, 18, 7, 0.01)
    assert 0.05 < t3 < 0.08 and t7 < t3
    assert abs(np.log1p(t3) / np.log1p(t7) - np.sqrt(7 / 3)) < 1e-9
    # A/A 的轮数少，估计本身不确定，容差要更宽
    assert tolerance(0.05, 6, 3, 0.01) > t3


def test_tolerance_covers_95_percent_of_same_version_comparisons():
    # 单次标定估出来的容差本身会偏大或偏小；对很多次标定取平均，覆盖率应当是 95%
    rng = np.random.default_rng(1)
    hits = []
    for _ in range(2000):
        tol = tolerance(noise_from_aa(np.exp(rng.normal(0, 0.05, 18))), 18, 3, 0.0)
        hits.append(abs(np.exp(rng.normal(0, 0.05, 3).mean()) - 1) <= tol)
    assert 0.93 < np.mean(hits) < 0.97


def test_cis_from_rounds_pairs_by_round():
    rounds = [{"a": {"ttft": 1.0, "tpot": 1.0, "e2e": 2.0}, "b": {"ttft": 0.5, "tpot": 1.0, "e2e": 1.0}}] * 3
    cis = cis_from_rounds(rounds)
    assert abs(cis["ttft"].ratio - 0.5) < 1e-12 and abs(cis["tpot"].ratio - 1.0) < 1e-12


def _seq(tokens, gaps):
    """造一条回放记录：每个位置第一名 logprob 为 -1，第二名比它低 gap。"""
    return {"tokens": tokens, "tops": [[[t, -1.0], [0, -1.0 - g]] for t, g in zip(tokens, gaps)]}


def test_identical_replay_passes():
    ref = [_seq([5, 6, 7], [1.0, 1.0, 1.0])]
    res = check(ref, ref, tie_eps=1e-6, drift_tol=1e-6)
    assert res["ok"] and res["identical"] == 1 and res["tie_flips"] == 0


def test_tie_flip_is_legal():
    ref = [_seq([5, 6, 7], [1.0, 1e-9, 1.0])]
    cand = [_seq([5, 9, 3], [1.0, 1e-9, 1.0])]
    res = check(ref, cand, tie_eps=1e-6, drift_tol=1e-6)
    assert res["ok"] and res["tie_flips"] == 1 and not res["real"]


def test_real_divergence_fails():
    ref = [_seq([5, 6, 7], [1.0, 0.5, 1.0])]
    cand = [_seq([5, 9, 7], [1.0, 0.5, 1.0])]
    res = check(ref, cand, tie_eps=1e-6, drift_tol=1e-6)
    assert not res["ok"] and res["real"][0]["pos"] == 1


def test_logprob_drift_fails_even_when_tokens_match():
    ref = [_seq([5, 6], [1.0, 1.0])]
    cand = [{"tokens": [5, 6], "tops": [[[5, -1.0], [0, -2.0]], [[6, -1.01], [0, -2.0]]]}]
    assert not check(ref, cand, tie_eps=1e-6, drift_tol=1e-6)["ok"]


def test_shorter_output_fails():
    ref = [_seq([5, 6, 7], [1.0, 1.0, 1.0])]
    cand = [_seq([5, 6], [1.0, 1.0])]
    assert not check(ref, cand, tie_eps=1e-6, drift_tol=1e-6)["ok"]


def test_out_of_scope():
    assert out_of_scope(["runtime/model.py"], ["runtime/"]) == []
    assert out_of_scope(["runtime/model.py", "server.py"], ["runtime/"]) == ["server.py"]
    assert out_of_scope(["runtime_evil/x.py"], ["runtime/"]) == ["runtime_evil/x.py"]


def test_card_is_the_last_json_object_with_an_id():
    reply = '先看了 {"x": 1}。\n改完了。\n```json\n{"id": "cache-wt", "hypothesis": "缓存转置", "expected": "TPOT -50%"}\n```\n'
    assert parse_card(reply) == {"id": "cache-wt", "hypothesis": "缓存转置", "expected": "TPOT -50%"}
    assert parse_card("没有可做的改动了。") == {}


def test_command_agent_contract(tmp_path):
    """外部命令 Agent 的约定：任务书和上下文从环境变量给，改动留在工作区，假设卡写到指定路径。"""
    ws, run_dir = tmp_path / "ws", tmp_path / "run"
    ws.mkdir()
    run_dir.mkdir()
    brief_path = run_dir / "agent-01-brief.md"
    brief_path.write_text("任务书", encoding="utf-8")
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "ctx = json.loads(Path(os.environ['RSI_CONTEXT']).read_text(encoding='utf-8'))\n"
        "brief = Path(os.environ['RSI_BRIEF']).read_text(encoding='utf-8')\n"
        "Path('edited.txt').write_text(f\"{ctx['round']}:{brief}\", encoding='utf-8')\n"
        "Path(os.environ['RSI_CARD']).write_text(json.dumps({'id': 'from-cmd', 'hypothesis': 'h'}), encoding='utf-8')\n",
        encoding="utf-8")
    agent = CommandAgent(f'"{sys.executable}" "{script}"', run_dir)
    card = agent.propose(ws, {"round": 1, "brief": str(brief_path)})
    assert card == {"id": "from-cmd", "hypothesis": "h", "expected": ""}
    assert (ws / "edited.txt").read_text(encoding="utf-8") == "1:任务书"

    failing = CommandAgent(f'"{sys.executable}" -c "raise SystemExit(3)"', run_dir)
    with pytest.raises(AgentError, match="退出码 3"):
        failing.propose(ws, {"round": 1, "brief": str(brief_path)})


def test_candidate_id_cannot_escape_its_directory():
    assert safe_id("../../etc/passwd", 3) == "etc-passwd"
    assert safe_id("", 3) == "cand-03" and safe_id(None, 3) == "cand-03"
    assert safe_id("缓存 转置", 4) == "cand-04"


def _fake_ctl(entries, stacked):
    cfg = Config(service_cmd=["{python}", "server.py", "--port", "{port}"], allowed_paths=["runtime/"],
                 service_env={"OPENBLAS_NUM_THREADS": "1"}, service_cpus=[4, 5], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 256, "max_tokens": 16},
        {"name": "W1", "prompt_len": 8, "max_tokens": 48}])
    m = {"ttft": 0.040, "tpot": 0.0007, "e2e": 0.050}
    return SimpleNamespace(cfg=cfg, best_metrics={"W0": m, "W1": m}, entries=entries, stacked=stacked)


def test_brief_states_rules_and_feeds_back_history():
    first = brief.render(_fake_ctl([], []), 1)
    assert "`runtime/`" in first and "还没有。" in first and "40.00" in first
    # 服务怎么启动要写明，否则 Agent 会去改环境里已经定死的东西
    assert "`python server.py --port <端口>`" in first and "`OPENBLAS_NUM_THREADS=1`" in first
    assert "绑在 2 个逻辑核上" in first
    entries = [{"n": 1, "id": "halve", "hypothesis": "迭代减半 | 省一半", "verdict": "rejected",
                "stage": "正确性", "reason": "6 条回放与基线实质分叉"},
               {"n": 2, "id": "local-var", "hypothesis": "局部变量", "verdict": "insufficient",
                "stage": "主负载", "reason": "测了 7 轮"}]
    later = brief.render(_fake_ctl(entries, ["local-var"]), 3)
    assert "6 条回放与基线实质分叉" in later and "迭代减半 / 省一半" in later
    assert "再叠加 1 个“证据不足”的候选（local-var）" in later


def test_leave_one_out_revert(tmp_path):
    r = tmp_path / "engine"
    r.mkdir()
    (r / "a.py").write_text("x = 1\n\n\n\n\ny = 1\n", encoding="utf-8")
    repo.git(r, "init", "-q", "-b", "main")
    base = repo.commit_all(r, "baseline")
    (r / "a.py").write_text("x = 2\n\n\n\n\ny = 1\n", encoding="utf-8")
    c1 = repo.commit_all(r, "c1")
    (r / "a.py").write_text("x = 2\n\n\n\n\ny = 2\n", encoding="utf-8")
    c2 = repo.commit_all(r, "c2")
    (r / "a.py").write_text("x = 2\n\n\n\n\ny = 3\n", encoding="utf-8")
    c3 = repo.commit_all(r, "c3")
    assert repo.commits_between(r, base, c3) == [c1, c2, c3]
    assert repo.has_commit(r, c2) and not repo.has_commit(r, "0" * 40)

    v = repo.without(r, c3, c1)             # 独立的改动可以单独回退
    assert v and repo.git(r, "show", f"{v}:a.py").splitlines()[0] == "x = 1"
    assert repo.without(r, c3, c2) is None  # 后面的改动改写了同一行，回退不了
    assert repo.git(r, "rev-parse", "HEAD") == c3 and repo.git(r, "status", "--porcelain") == ""


def test_leave_one_out_revert_of_adjacent_changes(tmp_path):
    r = tmp_path / "engine"
    r.mkdir()
    (r / "a.py").write_text("def init():\n    a = 1\n\n\ndef f(x):\n    t = x.T\n    return x @ t\n", encoding="utf-8")
    repo.git(r, "init", "-q", "-b", "main")
    repo.commit_all(r, "baseline")
    # 第一处改动：加一行缓存，并且用上它
    (r / "a.py").write_text("def init():\n    a = 1\n    cache = 2\n\n\ndef f(x):\n    return x @ cache\n", encoding="utf-8")
    c1 = repo.commit_all(r, "c1")
    # 第二处改动紧挨着第一处加的那一行，git revert 会报冲突
    (r / "a.py").write_text("def init():\n    a = 1\n    cache = 2\n    table = 3\n\n\ndef f(x):\n    return x @ cache\n",
                            encoding="utf-8")
    c2 = repo.commit_all(r, "c2")

    v = repo.without(r, c2, c1)
    assert v, "紧挨着的改动应当能靠内容定位回退掉"
    assert repo.git(r, "log", "-1", "--format=%s", v).startswith("without"), "这个用例应当走到反向补丁那条路"
    assert repo.git(r, "show", f"{v}:a.py") == "def init():\n    a = 1\n    table = 3\n\n\ndef f(x):\n    t = x.T\n    return x @ t"
    v2 = repo.without(r, c2, c2)            # 最后一处改动总是可以直接回退
    assert v2 and repo.tree_hash(r, v2) == repo.tree_hash(r, c1)


def test_salt_changes_prompt_but_not_length():
    a = make_prompt("W0", 256, 3, "aaaaaaaa")
    b = make_prompt("W0", 256, 3, "bbbbbbbb")
    assert len(a) == len(b) == 256 and a != b and a[8:] == b[8:]
    assert len(make_prompt("W1", 8, 0, "aaaaaaaa")) == 8


def test_holdout_workload_stays_out_of_the_brief():
    ctl = _fake_ctl([], [])
    ctl.cfg = Config(service_cmd=["x"], allowed_paths=["runtime/"], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 256, "max_tokens": 16},
        {"name": "W1", "prompt_len": 8, "max_tokens": 48},
        {"name": "W9", "desc": "留出", "role": "holdout", "prompt_len": 96, "max_tokens": 24, "concurrency": 2}])
    assert [w.name for w in ctl.cfg.visible] == ["W0", "W1"] and [w.name for w in ctl.cfg.guards] == ["W1"]
    text = brief.render(ctl, 1)
    assert "W9" not in text and "并发" not in text and "一次只发一个请求" in text


def test_single_rule_ratchets_on_lucky_runs():
    from rsi.judgebench import single_rule
    # 真值全是 100：第二个是运气好的一次，被采纳后成了新的最好成绩，之后正常的测量都过不了
    acc, best = single_rule(100.0, [101.0, 97.0, 99.0, 98.0], 0.0035)
    assert acc == [False, True, False, False] and best == 97.0
    # 不累积时，每个都和同一个最好成绩比
    acc, best = single_rule(100.0, [99.0, 98.0], 0.0035, ratchet=False)
    assert acc == [True, True] and best == 100.0
    # 门槛提高之后，小幅波动不再被采纳
    assert single_rule(100.0, [99.0, 98.0], 0.05)[0] == [False, False]


def test_default_limits_reject_single_precision_but_not_reordering():
    # 2026-12-15 的实测：改运算顺序的漂移最大 3.6e-15，Agent 把解码改成 float32 后是 3.1e-7
    cfg = Config(service_cmd=["x"], allowed_paths=["runtime/"], workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4}])
    ref = [_seq([5, 6], [1.0, 1.0])]
    def drifted(d):
        return [{"tokens": [5, 6], "tops": [[[5, -1.0 + d], [0, -2.0]], [[6, -1.0], [0, -2.0]]]}]
    assert check(ref, drifted(3.6e-15), cfg.tie_eps, cfg.drift_tol)["ok"]
    assert not check(ref, drifted(3.1e-7), cfg.tie_eps, cfg.drift_tol)["ok"]


def test_brief_forbids_lowering_precision():
    text = brief.render(_fake_ctl([], []), 1)
    assert "不得降低数值精度" in text and "1e-09" in text


def test_judgebench_corrects_for_drift(tmp_path):
    """机器中途整体变慢 25%：按同期基线校正后，无效改动的比值都在 1 附近，漂移照实报出来。"""
    from rsi.judgebench import GAINS, THRESHOLDS, JudgeBench, drift_of
    jb = JudgeBench.__new__(JudgeBench)
    jb.nulls, jb.repeats, jb.run_dir = 4, 1, tmp_path
    jb.wl = SimpleNamespace(name="W0")
    jb.ctl = SimpleNamespace(noise={"W0": {"rms": {"e2e": 0.04}}})
    jb.cost = {"single": {"groups": 0, "seconds": 0.0}, "paired": {"groups": 0, "seconds": 0.0}}
    jb.retries = 0
    slow = [1.0, 1.0, 1.25, 1.25]
    rows = [{"base_e2e": 0.05 * f, "single_e2e": 0.05 * f * r, "paired_verdict": "insufficient", "paired_ratio": 1.0}
            for f, r in zip(slow, [1.0, 0.99, 1.01, 0.98])]
    jb.bases = [r["base_e2e"] for r in rows]
    jb.out = {"settings": {"nulls": 4, "repeats": 1, "truth_rounds": 2, "single_requests": 24,
                           "paired_group_requests": 8, "rounds": 3, "max_rounds": 7},
              "truth": {k: {"ratio": 0.95, "lo": 0.9, "hi": 1.0, "n": 2} for k in GAINS},
              "null": {"rows": rows},
              "gain": [{"k": k, "rep": 0, "base_e2e": 0.05, "single_e2e": 0.047, "paired_verdict": "improve",
                        "paired_ratio": 0.94} for k in GAINS]}
    s = jb.summarize()
    assert abs(drift_of(jb.bases) - 0.25) < 1e-9 and s["drift"] > 0.2
    d = s["null"][f"single@{THRESHOLDS[0]}"]
    assert d["each"] == 2 and d["accepted"] == 2 and abs(d["phantom"] - (1 / 0.98 - 1)) < 1e-9
    text = jb.report(s).read_text(encoding="utf-8")
    assert "整体漂移了 +25.0%" in text and "| 2 / 4 | 2 / 4 |" in text


def test_judgebench_retries_when_the_service_does_not_start(tmp_path):
    from rsi.judgebench import RETRIES, JudgeBench
    from rsi.service import ServiceError
    jb = JudgeBench.__new__(JudgeBench)
    jb.retries, logs = 0, []
    jb.ctl = SimpleNamespace(log=logs.append)
    tags = []

    def flaky(suffix):
        tags.append(suffix)
        if len(tags) == 1:
            raise ServiceError("服务就绪超时")
        return 42

    assert jb._retry(flaky, "null-3") == 42 and tags == ["", "-retry1"] and jb.retries == 1 and len(logs) == 1

    def dead(suffix):
        raise ServiceError("服务就绪超时")

    with pytest.raises(ServiceError):
        jb._retry(dead, "null-4")
    assert jb.retries == 1 + RETRIES


def test_openai_stream_chunks_are_parsed_like_vllm_sends_them():
    from rsi.loadgen import _body, consume, make_prompt
    api = {"model": "qwen4"}
    b = _body(api, "hi", 8, keep_tokens=True)
    assert b["ignore_eos"] and b["temperature"] == 0 and b["return_tokens_as_token_ids"] and b["logprobs"] == 2
    assert "logprobs" not in _body(api, "hi", 8, keep_tokens=False)
    tokens, tops = [], []
    chunk = {"choices": [{"index": 0, "text": " the", "logprobs": {
        "tokens": ["token_id:279"], "token_logprobs": [-0.1],
        "top_logprobs": [{"token_id:279": -0.1, "token_id:264": -2.5}]}}]}
    assert consume(api, chunk, tokens, tops) == 1
    assert tokens == [279] and tops == [[[279, -0.1], [264, -2.5]]]
    # 压测时不要 logprobs：只知道来了内容，词元数最后看 usage
    assert consume(api, {"choices": [{"index": 0, "text": " of"}]}, [], []) == 1
    assert consume(api, {"choices": [{"index": 0, "text": ""}]}, [], []) == 0
    p = make_prompt("W0", 50, 3, "abcdefgh", words=True)
    assert p.startswith("abcdefgh ") and len(p.split()) == 51
    assert make_prompt("W0", 50, 3, "zzzzzzzz", words=True).split()[1:] == p.split()[1:]


def test_shared_starts_measure_every_workload_once_per_round_and_side():
    from rsi.config import Config
    from rsi.measure import Bench
    cfg = Config(service_cmd=["x"], allowed_paths=["a"], share_starts=True, workloads=[
        {"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4},
        {"name": "W1", "role": "guard", "prompt_len": 8, "max_tokens": 4},
        {"name": "W3", "role": "holdout", "prompt_len": 8, "max_tokens": 4}])
    b = Bench.__new__(Bench)
    b.cfg, b._shared, starts = cfg, {}, []

    def group_all(commit, tag, holdout):
        starts.append((commit, tag, holdout))
        names = [w.name for w in cfg.workloads if holdout or w.role != "holdout"]
        return {n: {"e2e": len(starts), "who": commit} for n in names}

    b.group_all = group_all
    w0, w1, w3 = cfg.workloads
    r0 = b.compare("A", "B", w0, 3, "c01")
    r1 = b.compare("A", "B", w1, 3, "c01-W1", key="c01")
    assert len(starts) == 6 and [r["a"]["e2e"] for r in r0] == [r["a"]["e2e"] for r in r1]
    assert all(r["a"]["who"] == "A" and r["b"]["who"] == "B" for r in r0)
    assert [t for _, t, _ in starts[:2]] == ["c01-r0a", "c01-r0b"] and starts[2][1] == "c01-r1b"   # 奇数轮先 B
    assert not any(h for _, _, h in starts)                 # 闭环里的比较不测留出负载
    b.compare("A", "B", w0, 2, "c01", start=3)               # 加测的轮次接着起新的服务
    assert len(starts) == 10
    b.compare("A", "A", w0, 1, "aa-W0-0", key="aa-0")
    b.compare("A", "A", w3, 1, "aa-W3-0", key="aa-0")        # 标定时留出负载和其他负载同一次启动测
    assert len(starts) == 12 and starts[-1][2]


def test_group_with_a_memory_stall_is_voided_and_remeasured_with_new_prompts(tmp_path, monkeypatch):
    from rsi import measure
    from rsi.measure import Bench
    cfg = Config(service_cmd=["x"], allowed_paths=["a"], mem_stall_max_ms=100, mem_stall_retries=2,
                 workloads=[{"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4, "requests": 2}])
    b = Bench(cfg, tmp_path, tmp_path / "wt", tmp_path / "run", {"压测": 0.0})
    stalls = iter([0, 500_000, 500_000, 520_000, 520_000, 600_000])   # 三次各卡 500、20、80 ms
    monkeypatch.setattr(measure, "mem_stall_us", lambda: next(stalls))
    seen, e2e = [], iter([9.0, 1.0, 1.0])

    def fake(port, prompts, max_tokens, conc, warm, api=None, timeout=None):
        seen.append(prompts[0])
        v = next(e2e)
        return [{"ttft": 0.1, "tpot": 0.01, "e2e": v, "n_out": 4, "usage_out": 4} for _ in prompts], 1.0

    monkeypatch.setattr(measure, "run_requests", fake)
    out = b.run_on(SimpleNamespace(port=1), cfg.workloads[0], "abc", "t")
    assert out["e2e"] == 1.0 and len(seen) == 2 and seen[0] != seen[1]      # 卡 20 ms 的那次留下，没有再测第三次
    void = (tmp_path / "run" / "void.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(void) == 1 and '"mem_stall_ms": 500.0' in void[0]
    raw = (tmp_path / "run" / "raw.jsonl").read_text(encoding="utf-8")
    assert '"mem_stall_ms": 20.0' in raw and '"attempt": 1' in raw


def test_memory_stall_check_stops_after_the_retry_limit(tmp_path, monkeypatch):
    from rsi import measure
    from rsi.measure import Bench
    cfg = Config(service_cmd=["x"], allowed_paths=["a"], mem_stall_max_ms=100, mem_stall_retries=1,
                 workloads=[{"name": "W0", "role": "primary", "prompt_len": 8, "max_tokens": 4, "requests": 1}])
    b = Bench(cfg, tmp_path, tmp_path / "wt", tmp_path / "run", {"压测": 0.0})
    t = iter(range(0, 10_000_000, 1_000_000))                                 # 每次都卡 1 秒
    monkeypatch.setattr(measure, "mem_stall_us", lambda: next(t))
    calls = []
    monkeypatch.setattr(measure, "run_requests", lambda *a, **k: calls.append(1) or (
        [{"ttft": 0.1, "tpot": 0.01, "e2e": 1.0, "n_out": 4, "usage_out": 4}], 1.0))
    b.run_on(SimpleNamespace(port=1), cfg.workloads[0], "abc", "t")
    assert len(calls) == 2 and '"mem_stall_ms": 1000.0' in (tmp_path / "run" / "raw.jsonl").read_text()


def test_no_psi_means_no_stall_check(tmp_path, monkeypatch):
    from rsi import measure
    monkeypatch.setattr(measure, "PSI_MEMORY", tmp_path / "missing")
    assert measure.mem_stall_us() is None
    (tmp_path / "psi").write_text("some avg10=0.00 avg60=3.58 avg300=11.62 total=5121939253\n"
                                  "full avg10=0.00 avg60=3.58 avg300=11.62 total=5120567517\n")
    monkeypatch.setattr(measure, "PSI_MEMORY", tmp_path / "psi")
    assert measure.mem_stall_us() == 5121939253


def test_workspace_ignores_bytecode_the_agent_leaves_behind(tmp_path):
    (tmp_path / "tpl" / "pkg").mkdir(parents=True)
    (tmp_path / "tpl" / "pkg" / "m.py").write_text("x = 1\n")
    r = tmp_path / "repo"
    repo.init_workspace(tmp_path / "tpl", r)
    (r / "pkg" / "__pycache__").mkdir()
    (r / "pkg" / "__pycache__" / "m.cpython-311.pyc").write_bytes(b"\0")
    (r / "pkg" / "n.pyc").write_bytes(b"\0")
    assert repo.commit_all(r, "only bytecode") is None
    (r / "pkg" / "m.py").write_text("x = 2\n")
    c = repo.commit_all(r, "real edit")
    assert repo.changed_paths(r, f"{c}~1", c) == ["pkg/m.py"]


def test_ready_cmd_runs_once_the_service_answers(tmp_path):
    from rsi.service import Service, ServiceError
    server = [sys.executable, "-c",
              "import http.server,sys\n"
              "class H(http.server.BaseHTTPRequestHandler):\n"
              "    def do_GET(s): s.send_response(200); s.end_headers()\n"
              "    def log_message(s,*a): pass\n"
              "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n", "{port}"]
    mark = tmp_path / "ready.txt"
    ok = [sys.executable, "-c", f"open(r'{mark}','w').write('{{port}}')"]
    with Service(server, tmp_path, tmp_path / "s.log", 20, {"服务启动": 0.0}, ready_cmd=ok) as svc:
        assert mark.read_text() == str(svc.port)
    bad = [sys.executable, "-c", "raise SystemExit(3)"]
    with pytest.raises(ServiceError, match="就绪后的命令失败"):
        with Service(server, tmp_path, tmp_path / "s2.log", 20, {"服务启动": 0.0}, ready_cmd=bad):
            pass


def test_service_start_is_retried_after_a_flaky_failure(tmp_path):
    from rsi.service import Service, ServiceError
    flag = tmp_path / "failed-once"
    server = [sys.executable, "-c",
              "import http.server,os,sys\n"
              f"flag = r'{flag}'\n"
              "if not os.path.exists(flag):\n"
              "    open(flag, 'w').close(); sys.exit(1)\n"
              "class H(http.server.BaseHTTPRequestHandler):\n"
              "    def do_GET(s): s.send_response(200); s.end_headers()\n"
              "    def log_message(s,*a): pass\n"
              "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n", "{port}"]
    with pytest.raises(ServiceError, match="提前退出"):
        with Service(server, tmp_path, tmp_path / "a.log", 20, {"服务启动": 0.0}):
            pass
    flag.unlink()
    with Service(server, tmp_path, tmp_path / "b.log", 20, {"服务启动": 0.0}, retries=1) as svc:
        assert svc.port and flag.exists()
    assert "第 1 次启动失败，重试" in (tmp_path / "b.log").read_text(encoding="utf-8")


def test_metric_summary_percentiles_and_goodput():
    from rsi.config import Workload
    from rsi.measure import metric_summary, pool_rounds
    wl = Workload(name="W0", prompt_len=100, max_tokens=2, requests=2,
                  ttft_sla_ms=50, tpot_sla_ms=5, e2e_sla_ms=100)
    recs = [
        {"ttft": 0.010, "tpot": 0.001, "e2e": 0.050, "n_out": 10},
        {"ttft": 0.100, "tpot": 0.010, "e2e": 0.500, "n_out": 20},
    ]
    out = metric_summary(recs, wl, 1.0)
    assert out["p50_e2e"] == pytest.approx(0.275)
    assert out["p95_e2e"] == pytest.approx(0.4775)
    assert out["p99_e2e"] == pytest.approx(0.4955)
    assert out["good_n"] == 1
    assert out["good_frac"] == pytest.approx(0.5)
    assert out["goodput"] == pytest.approx(10.0)  # 只有第一个请求满足全部三条 SLA

    rounds = [
        {"a": {"recs": [recs[0]], "wall_s": 1.0}},
        {"a": {"recs": [recs[1]], "wall_s": 1.0}},
    ]
    pooled = pool_rounds(rounds, "a", wl)
    assert pooled["n"] == 2 and pooled["wall_s"] == 2.0
    assert pooled["goodput"] == pytest.approx(5.0)


def test_metric_summary_without_sla_counts_every_request_as_good():
    from rsi.config import Workload
    from rsi.measure import metric_summary
    wl = Workload(name="W0", prompt_len=100, max_tokens=2)
    recs = [{"ttft": 0.1, "tpot": 0.01, "e2e": 0.5, "n_out": 8}]
    out = metric_summary(recs, wl, 2.0)
    assert out["good_n"] == 1 and out["good_frac"] == 1.0
    assert out["goodput"] == pytest.approx(4.0)


def test_poisson_arrival_paces_requests(monkeypatch):
    from rsi import loadgen

    async def fake_request(session, url, prompt, max_tokens, keep_tokens, api=None):
        return {"ttft": 0.0, "tpot": 0.0, "e2e": 0.0, "n_out": 1, "usage_out": 1}

    monkeypatch.setattr(loadgen, "_request", fake_request)
    monkeypatch.setattr(loadgen.random.Random, "expovariate", lambda self, rate: 0.01)
    recs, wall = loadgen.run_requests(1, ["a", "b", "c"], 1, concurrency=1,
                                      arrival="poisson", request_rate=100)
    assert len(recs) == 3
    assert wall >= 0.02
    with pytest.raises(loadgen.InvalidMeasurement, match="request_rate"):
        loadgen.run_requests(1, ["a"], 1, arrival="poisson")


def test_poisson_workload_requires_request_rate():
    from rsi.config import Workload
    with pytest.raises(ValueError, match="request_rate"):
        Workload(name="W0", prompt_len=10, max_tokens=2, arrival="poisson")
