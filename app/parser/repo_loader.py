"""Shallow git clone with guardrails + .gitignore-aware file filtering."""
from __future__ import annotations

import hashlib
import os
import posixpath
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlparse

import pathspec
import stat
import subprocess
from git import Repo
from loguru import logger

from app.config import Settings
from app.models.schemas import SourceFile

LANGUAGE_BY_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".java": "java", ".go": "go",
}
CONFIG_EXT = {".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".env", ".sh", ".gradle", ".xml", ".properties"}
CONFIG_NAMES = {"dockerfile", "makefile", ".env", "procfile", "go.mod", "pom.xml", "requirements.txt"}
DOC_EXT = {".md", ".rst", ".mdx"}
IGNORED_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist", "build", "target", ".next", ".nuxt",
    ".idea", ".vscode", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "coverage", "site-packages",
    ".gradle", "bin", "obj", ".terraform", "vendor", "out",
}
LOCKFILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "pipfile.lock", "go.sum", "cargo.lock",
    "composer.lock", "gemfile.lock", "uv.lock", "bun.lockb", "npm-shrinkwrap.json",
}
BINARY_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf", ".zip", ".gz", ".tar", ".tgz", ".7z", ".jar",
    ".war", ".class", ".so", ".dll", ".dylib", ".exe", ".bin", ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4",
    ".mov", ".avi", ".wasm", ".pyc", ".pyo", ".o", ".a", ".db", ".sqlite", ".parquet", ".npy", ".pt", ".onnx", ".map",
}


def _make_spec(lines: list[str]) -> pathspec.PathSpec:
    spec_cls = getattr(pathspec, "GitIgnoreSpec", None)  # pathspec >= 0.11 (exact git semantics)
    return spec_cls.from_lines(lines) if spec_cls else pathspec.PathSpec.from_lines("gitwildmatch", lines)

def _force_remove(func, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)

class RepoError(Exception):
    """Raised for guardrail violations or git failures (message is safe to show to API clients)."""


@dataclass
class LoadedRepo:
    repo_id: str
    repo_url: str
    branch: Optional[str]
    commit_sha: str
    files: list[SourceFile]
    skipped: dict[str, int]


def detect_language(path: str) -> Optional[str]:
    p = Path(path)
    name, ext = p.name.lower(), p.suffix.lower()
    if ext in LANGUAGE_BY_EXT:
        return LANGUAGE_BY_EXT[ext]
    if name in CONFIG_NAMES or name.startswith(".env") or name.startswith("dockerfile") or name.startswith("docker-compose"):
        return "config"
    if ext in CONFIG_EXT:
        return "config"
    if ext in DOC_EXT:
        return "markdown"
    return None


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower() or "repo"


def make_repo_id(repo_url: str, branch: Optional[str]) -> str:
    cleaned = repo_url.rstrip("/").removesuffix(".git")
    tail = "-".join(cleaned.split("/")[-2:]) if "/" in cleaned else cleaned
    digest = hashlib.sha1(f"{cleaned.lower()}|{branch or ''}".encode()).hexdigest()[:8]
    return f"{slugify(tail)[:48]}-{digest}"


class RepoLoader:
    def __init__(self, settings: Settings):
        self.s = settings

    def _git(self, args: list[str], timeout: int) -> str:
        """Run git with a real, cross-platform timeout."""
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
        try:
            p = subprocess.run(["git", *args], env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RepoError(f"git {args[0]} exceeded {timeout}s timeout") from None
        except FileNotFoundError:
            raise RepoError("git executable not found on PATH") from None
        if p.returncode != 0:
            raise RepoError(f"git {args[0]} failed: {self._scrub(p.stderr)[-400:]}")
        return p.stdout

    # ------------------------------------------------------------------ url handling
    def validate_url(self, repo_url: str) -> None:
        parsed = urlparse(repo_url)
        if parsed.scheme == "https":
            host = (parsed.hostname or "").lower()
            if host not in self.s.allowed_hosts:
                raise RepoError(f"Host '{host}' is not allowed. Allowed hosts: {sorted(self.s.allowed_hosts)}")
            if len([p for p in parsed.path.split("/") if p]) < 2:
                raise RepoError("Repository URL must look like https://github.com/<owner>/<repo>")
            return
        if self.s.allow_local_repos:
            if parsed.scheme == "file":
                local = parsed.path.lstrip("/") if os.name == "nt" else parsed.path
            elif parsed.scheme == "" or len(parsed.scheme) == 1:  # "" = posix path, 1 char = Windows drive letter
                local = repo_url
            else:
                local = None
            if local and Path(local).exists():
                return
        raise RepoError("Only https:// repository URLs on allowed hosts are supported")
        """if self.s.allow_local_repos and (parsed.scheme in ("file", "") and Path(parsed.path or repo_url).exists()):
            return
        raise RepoError("Only https:// repository URLs on allowed hosts are supported")"""

    def _auth_url(self, repo_url: str) -> str:
        if self.s.github_token and repo_url.startswith("https://") and "@" not in repo_url.split("/")[2]:
            return repo_url.replace("https://", f"https://x-access-token:{self.s.github_token}@", 1)
        return repo_url

    def _scrub(self, text: str) -> str:
        return text.replace(self.s.github_token, "***") if self.s.github_token else text

    # ------------------------------------------------------------------ git
    def remote_head_sha(self, repo_url: str, branch: Optional[str]) -> Optional[str]:
        """Cheap `git ls-remote` used for incremental re-indexing; returns None on any failure."""
        try:
            out = self._git(["ls-remote", self._auth_url(repo_url), branch or "HEAD"], 30)
        except RepoError as exc:
            logger.warning("ls-remote failed: {}", exc)
            return None
        for line in out.splitlines():
            sha, _, ref = line.partition("\t")
            if branch is None or ref.endswith(f"/{branch}") or ref == branch:
                return sha.strip()
        return None

    @contextmanager
    def clone(self, repo_url: str, branch: Optional[str]) -> Iterator[tuple[Path, str]]:
        """Shallow-clone into a temp dir (always cleaned up) and yield (path, commit_sha)."""
        self.validate_url(repo_url)
        tmp = Path(tempfile.mkdtemp(prefix="rgr-"))
        dest = tmp / "repo"
        args = ["clone", "--depth", "1", "--single-branch", "--no-tags"]
        if branch:
            args += ["--branch", branch]
        args += ["--", self._auth_url(repo_url), str(dest)]
        repo = None
        try:
            logger.info("cloning {} (branch={})", repo_url, branch)
            self._git(args, self.s.clone_timeout_seconds)
            repo = Repo(dest)
            yield dest, repo.head.commit.hexsha
        finally:
            if repo is not None:
                repo.close()  # release file handles, required before deleting on Windows
            shutil.rmtree(tmp, onerror=_force_remove)

    # ------------------------------------------------------------------ filtering
    def _load_gitignores(self, root: Path) -> dict[str, pathspec.PathSpec]:
        specs: dict[str, pathspec.PathSpec] = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            if ".gitignore" in filenames:
                try:
                    lines = (Path(dirpath) / ".gitignore").read_text(encoding="utf-8", errors="ignore").splitlines()
                    rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
                    specs["" if rel == "." else rel] = _make_spec(lines)
                except OSError:
                    continue
        return specs

    @staticmethod
    def _ignored(rel: str, specs: dict[str, pathspec.PathSpec], is_dir: bool = False) -> bool:
        for base, spec in specs.items():
            if base and not rel.startswith(base + "/"):
                continue
            sub = rel[len(base) + 1:] if base else rel
            if spec.match_file(sub + "/" if is_dir else sub):
                return True
        return False

    def collect_files(self, root: Path) -> tuple[list[SourceFile], dict[str, int]]:
        skipped = {"ignored": 0, "binary": 0, "too_large": 0, "lockfile": 0, "unsupported": 0}
        specs = self._load_gitignores(root)
        files: list[SourceFile] = []
        total_bytes = 0
        max_bytes = self.s.max_repo_size_mb * 1024 * 1024
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            rel_dir = "" if rel_dir == "." else rel_dir
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in IGNORED_DIRS and not self._ignored(posixpath.join(rel_dir, d), specs, is_dir=True)
            )
            for fname in sorted(filenames):
                rel = posixpath.join(rel_dir, fname)
                abs_path = Path(dirpath) / fname
                low = fname.lower()
                if abs_path.is_symlink():
                    skipped["ignored"] += 1
                    continue
                if low in LOCKFILES:
                    skipped["lockfile"] += 1
                    continue
                if self._ignored(rel, specs) or low.endswith((".min.js", ".min.css", ".d.ts")):
                    skipped["ignored"] += 1
                    continue
                if abs_path.suffix.lower() in BINARY_EXT:
                    skipped["binary"] += 1
                    continue
                language = detect_language(rel)
                if language is None:
                    skipped["unsupported"] += 1
                    continue
                size = abs_path.stat().st_size
                total_bytes += size
                if total_bytes > max_bytes:
                    raise RepoError(f"Repository exceeds the {self.s.max_repo_size_mb} MB size limit")
                if size > self.s.max_file_size_kb * 1024:
                    skipped["too_large"] += 1
                    continue
                raw = abs_path.read_bytes()
                if b"\x00" in raw[:4096]:
                    skipped["binary"] += 1
                    continue
                files.append(SourceFile(path=rel, language=language, content=raw.decode("utf-8", errors="replace"), size=size))
                if len(files) > self.s.max_files:
                    raise RepoError(f"Repository has more than {self.s.max_files} indexable files")
        return files, skipped

    def load(self, repo_url: str, branch: Optional[str]) -> LoadedRepo:
        with self.clone(repo_url, branch) as (root, sha):
            files, skipped = self.collect_files(root)
        if not files:
            raise RepoError("No supported source files found in repository")
        logger.info("collected {} files at {} (skipped={})", len(files), sha[:10], skipped)
        return LoadedRepo(make_repo_id(repo_url, branch), repo_url, branch, sha, files, skipped)
