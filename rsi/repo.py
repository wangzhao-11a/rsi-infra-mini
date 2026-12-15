"""git 辅助：工作区、候选提交、源码指纹、测量用 worktree、路径白名单。"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path


def git(cwd: Path, *args: str, check: bool = True) -> str:
    cmd = ["git", "-c", "core.autocrlf=false", "-c", "user.name=rsi", "-c", "user.email=rsi@local", *args]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)} 失败：{r.stderr.strip()}")
    return r.stdout.strip()


def rmtree_force(path: Path) -> None:
    def onexc(func, p, exc):  # .git 里的对象文件在 Windows 上是只读的
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if path.exists():
        shutil.rmtree(path, onexc=onexc)


def init_workspace(template: Path, repo: Path) -> str:
    """把引擎模板复制成一个新的 git 仓库，返回基线提交。"""
    shutil.copytree(template, repo, ignore=shutil.ignore_patterns("__pycache__"))
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "baseline")
    return git(repo, "rev-parse", "HEAD")


def checkout(repo: Path, commit: str) -> None:
    """把 Agent 的工作区恢复到指定的编辑起点。"""
    git(repo, "checkout", "-q", "-f", "--detach", commit)
    git(repo, "clean", "-fdq")


def commit_all(repo: Path, message: str) -> str | None:
    """提交工作区的全部改动。没有改动时返回 None。"""
    git(repo, "add", "-A")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo).returncode == 0:
        return None
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def tree_hash(repo: Path, commit: str) -> str:
    """源码指纹：提交对应的 tree hash，只取决于文件内容。"""
    return git(repo, "rev-parse", f"{commit}^{{tree}}")


def changed_paths(repo: Path, a: str, b: str) -> list[str]:
    out = git(repo, "diff", "--name-only", a, b)
    return [p for p in out.splitlines() if p]


def diff_text(repo: Path, a: str, b: str) -> str:
    return git(repo, "diff", a, b)


def has_commit(repo: Path, commit: str) -> bool:
    return (repo / ".git").exists() and subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo, capture_output=True).returncode == 0


def commits_between(repo: Path, a: str, b: str) -> list[str]:
    """a 之后到 b 为止的提交，从早到晚。"""
    return git(repo, "rev-list", "--reverse", f"{a}..{b}").splitlines()


_HUNK = re.compile(rb"^@@ -\d+(?:,\d+)? \+\d+(?:,(\d+))? @@", re.M)


def without(repo: Path, best: str, commit: str) -> str | None:
    """在 best 之上单独回退 commit，返回新提交。回退不了时返回 None。

    先用 git revert。两处改动只是在源码里紧挨着时它也会报冲突，这时退一步：
    不带上下文地反向应用这个提交的补丁，靠它加进去的那些行本身定位。
    那些行已经被后面的改动改写时仍然会失败，这种情况才是真的无法单独回退。
    """
    checkout(repo, best)
    try:
        git(repo, "revert", "--no-edit", commit)
        return git(repo, "rev-parse", "HEAD")
    except RuntimeError:
        git(repo, "revert", "--abort", check=False)
        checkout(repo, best)
    base = ["git", "-c", "core.autocrlf=false"]
    patch = subprocess.run([*base, "diff", "-U0", f"{commit}^", commit], cwd=repo, capture_output=True).stdout
    added = [int(m.group(1)) if m.group(1) is not None else 1 for m in _HUNK.finditer(patch)]
    if not added or 0 in added:
        return None     # 有纯删除的片段：反向应用时没有可以定位的内容，宁可不做
    r = subprocess.run([*base, "apply", "-R", "--unidiff-zero", "-"], cwd=repo, input=patch, capture_output=True)
    if r.returncode:
        checkout(repo, best)
        return None
    return commit_all(repo, f"without {commit[:12]}")


def worktree(repo: Path, root: Path, commit: str) -> Path:
    """测量用的只读检出。服务从这里启动，与 Agent 的工作区互不影响。"""
    path = root / commit[:12]
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        git(repo, "worktree", "add", "-q", "--detach", str(path), commit)
    return path


def out_of_scope(paths: list[str], allowed: list[str]) -> list[str]:
    """返回不在允许前缀之内的路径。"""
    return [p for p in paths if not any(p.startswith(a) for a in allowed)]
