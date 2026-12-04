"""Select and verify the oldest eligible factory-approved issue."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from factory.provider import FactoryStop, sha256_bytes

APPROVAL_LABEL = "factory-approved"
BRANCH_PREFIX = "factory/issue-"
TARGET_HEADING = "## Factory targets"
TARGET_PATTERN = re.compile(r"^(?:src|tests)/[A-Za-z0-9_][A-Za-z0-9_./-]*\.py$")
MAX_TARGETS = 6
MAX_TARGET_BYTES = 50_000
MAX_ISSUE_BYTES = 20_000
MAINTAINER_ROLES = frozenset({"admin", "maintain"})

Api = Callable[[str], Any]


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    body: str
    targets: tuple[str, ...]
    digest: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "number": self.number,
                "title": self.title,
                "body": self.body,
                "targets": list(self.targets),
                "digest": self.digest,
            }
        )


def _normalize(value: str | None) -> str:
    return (value or "").replace("\r\n", "\n").strip()


def issue_digest(title: str, body: str) -> str:
    payload = json.dumps([_normalize(title), _normalize(body)], ensure_ascii=False)
    return sha256_bytes(payload.encode("utf-8"))


def validate_targets(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or not 1 <= len(value) <= MAX_TARGETS:
        raise FactoryStop(f"Factory targets must list 1 to {MAX_TARGETS} files")
    targets: list[str] = []
    for target in value:
        if not isinstance(target, str) or not TARGET_PATTERN.fullmatch(target):
            raise FactoryStop("Factory target must be a Python file under src/ or tests/")
        parts = target.split("/")
        if any(not part or part.startswith(".") or part == "__pycache__" for part in parts):
            raise FactoryStop("Factory target path is not allowed")
        if target in targets:
            raise FactoryStop("Factory targets must be unique")
        targets.append(target)
    return tuple(targets)


def parse_targets(body: str) -> tuple[str, ...]:
    lines = _normalize(body).split("\n")
    if lines.count(TARGET_HEADING) != 1:
        raise FactoryStop("Issue must contain exactly one Factory targets section")
    targets: list[str] = []
    for line in lines[lines.index(TARGET_HEADING) + 1 :]:
        if line.startswith("#"):
            break
        if not line.strip():
            continue
        match = re.fullmatch(r"- `([^`]+)`", line.rstrip())
        if match is None:
            raise FactoryStop("Factory targets must be a list of backticked paths")
        targets.append(match.group(1))
    return validate_targets(targets)


def check_targets_in_checkout(
    root: Path, targets: tuple[str, ...], max_bytes: int = MAX_TARGET_BYTES
) -> None:
    root = root.resolve()
    for target in targets:
        current = root
        for part in target.split("/")[:-1]:
            current = current / part
            if current.is_symlink() or (current.exists() and not current.is_dir()):
                raise FactoryStop("Factory target has an unsafe parent path")
        path = root / target
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise FactoryStop("Factory target is not a regular file")
        if path.exists() and path.stat().st_size > max_bytes:
            raise FactoryStop("Existing factory target is too large")


class GitHubApi:
    def __init__(self, token: str) -> None:
        if not token:
            raise FactoryStop("GitHub token is missing")
        self._token = token

    def __call__(self, path: str) -> Any:
        request = Request(
            f"https://api.github.com{path}",
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with urlopen(request, timeout=30) as response:  # noqa: S310
                return json.loads(response.read())
        except HTTPError as error:
            if error.code == 404:
                return None
            raise FactoryStop(f"GitHub API request failed with HTTP {error.code}") from error
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            raise FactoryStop("GitHub API request failed") from error


def _paginate(api: Api, path: str) -> list[Any]:
    items: list[Any] = []
    separator = "&" if "?" in path else "?"
    for page in range(1, 51):
        batch = api(f"{path}{separator}per_page=100&page={page}")
        if not isinstance(batch, list):
            raise FactoryStop("GitHub API returned an unexpected response")
        items.extend(batch)
        if len(batch) < 100:
            return items
    raise FactoryStop("GitHub API result is too large")


def claimed_heads(api: Api, repo: str) -> set[str]:
    heads = {
        pull["head"]["ref"]
        for pull in _paginate(api, f"/repos/{repo}/pulls?state=all")
        if isinstance(pull, dict)
    }
    refs = api(f"/repos/{repo}/git/matching-refs/heads/{BRANCH_PREFIX.rstrip('-')}")
    if refs is not None and not isinstance(refs, list):
        raise FactoryStop("GitHub API returned an unexpected response")
    heads.update(ref["ref"].removeprefix("refs/heads/") for ref in refs or [])
    return heads


def _label_names(data: dict[str, Any]) -> set[str]:
    return {
        label if isinstance(label, str) else label.get("name") for label in data.get("labels", [])
    }


def check_issue(api: Api, repo: str, data: Any, root: Path) -> Issue:
    if not isinstance(data, dict) or type(data.get("number")) is not int:
        raise FactoryStop("Issue is missing")
    if "pull_request" in data:
        raise FactoryStop("Pull requests are not factory issues")
    if data.get("state") != "open":
        raise FactoryStop("Issue is not open")
    if APPROVAL_LABEL not in _label_names(data):
        raise FactoryStop(f"Issue is missing the {APPROVAL_LABEL} label")
    title, body = _normalize(data.get("title")), _normalize(data.get("body"))
    if not title or len(title) > 200 or "\n" in title:
        raise FactoryStop("Issue title is empty, multiline, or too long")
    if len(body.encode("utf-8")) > MAX_ISSUE_BYTES:
        raise FactoryStop("Issue body is too large")
    author = (data.get("user") or {}).get("login")
    if not isinstance(author, str) or not re.fullmatch(r"[A-Za-z0-9-]+(\[bot\])?", author):
        raise FactoryStop("Issue author is missing")
    permission = api(f"/repos/{repo}/collaborators/{author}/permission")
    if not isinstance(permission, dict) or permission.get("role_name") not in MAINTAINER_ROLES:
        raise FactoryStop("Issue author is not a maintainer")
    targets = parse_targets(body)
    check_targets_in_checkout(root, targets)
    return Issue(data["number"], title, body, targets, issue_digest(title, body))


def select_oldest_eligible(
    api: Api, repo: str, root: Path, log: Callable[[str], None] = lambda message: None
) -> Issue | None:
    issues = _paginate(
        api, f"/repos/{repo}/issues?state=open&labels={APPROVAL_LABEL}&sort=created&direction=asc"
    )
    heads = claimed_heads(api, repo)
    for data in issues:
        if not isinstance(data, dict) or type(data.get("number")) is not int:
            continue
        number = data["number"]
        if f"{BRANCH_PREFIX}{number}" in heads:
            log(f"Skipping #{number}: factory branch or pull request already exists")
            continue
        try:
            return check_issue(api, repo, data, root)
        except FactoryStop as error:
            log(f"Skipping #{number}: {error}")
    return None


def verify_issue(
    api: Api, repo: str, number: int, expected_digest: str, root: Path, *, unclaimed: bool = True
) -> Issue:
    issue = check_issue(api, repo, api(f"/repos/{repo}/issues/{number}"), root)
    if issue.number != number or issue.digest != expected_digest:
        raise FactoryStop("Issue changed after selection")
    if unclaimed and f"{BRANCH_PREFIX}{number}" in claimed_heads(api, repo):
        raise FactoryStop("Factory branch or pull request already exists")
    return issue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select or verify a factory issue")
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    fetch = commands.add_parser("fetch")
    for command in (select, fetch):
        command.add_argument("--repo", required=True)
        command.add_argument("--root", type=Path, default=Path.cwd())
    fetch.add_argument("--issue", type=int, required=True)
    fetch.add_argument("--expected-sha", required=True)
    fetch.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        api = GitHubApi(os.environ.get("GH_TOKEN", ""))
        if args.command == "select":
            issue = select_oldest_eligible(
                api, args.repo, args.root, lambda message: print(message, file=sys.stderr)
            )
            if issue is None:
                print("found=false")
            else:
                print("found=true")
                print(f"issue_number={issue.number}")
                print(f"issue_sha={issue.digest}")
                print(f"targets={json.dumps(list(issue.targets), separators=(',', ':'))}")
        else:
            issue = verify_issue(api, args.repo, args.issue, args.expected_sha, args.root)
            args.output.write_text(issue.to_json(), encoding="utf-8")
    except (FactoryStop, OSError) as error:
        print(f"Factory stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
