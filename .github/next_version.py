"""Print the version to release for the commit that just landed on main, or nothing.

The newest v* tag is bumped by the labels on every pull request merged since then: `major`,
`minor`, or patch if there is neither. Direct pushes, and pull requests labelled
`skip-release`, release nothing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

FIRST_VERSION = "0.1.0"


def _run(*command: str) -> str:
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def _labels_of_merged_pulls(sha: str) -> list[set[str]]:
    repo = os.environ["GITHUB_REPOSITORY"]
    pulls = json.loads(_run("gh", "api", f"repos/{repo}/commits/{sha}/pulls"))
    return [
        {label["name"] for label in pull["labels"]}
        for pull in pulls
        if pull["merged_at"] is not None and pull["base"]["ref"] == "main"
    ]


def _bump(tag: str, labels: set[str]) -> str:
    major, minor, patch = (int(part) for part in tag.removeprefix("v").split("."))
    if "major" in labels:
        return f"{major + 1}.0.0"
    if "minor" in labels:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def next_version() -> tuple[str | None, str]:
    """The version, or None, and the reason."""
    head = _run("git", "rev-parse", "HEAD")
    merged = _labels_of_merged_pulls(head)
    for _ in range(3):
        if len(merged) > 0:
            break
        time.sleep(5)  # GitHub can take a moment to link a new commit to its pull request
        merged = _labels_of_merged_pulls(head)
    if len(merged) == 0:
        return None, "this commit did not come from a merged pull request"
    if any("skip-release" in labels for labels in merged):
        return None, "the pull request is labelled skip-release"

    tags = _run("git", "tag", "--list", "v*", "--sort=-v:refname").splitlines()
    last = next((tag for tag in tags if re.fullmatch(r"v\d+\.\d+\.\d+", tag)), None)
    if last is None:
        return FIRST_VERSION, "first release"
    since = _run("git", "rev-list", "--first-parent", f"{last}..HEAD").splitlines()
    if len(since) == 0:
        return None, f"{last} already contains this commit"
    labels = {label for sha in since for pull in _labels_of_merged_pulls(sha) for label in pull}
    return _bump(last, labels), f"{len(since)} commit(s) since {last}"


if __name__ == "__main__":
    version, reason = next_version()
    print(f"{version or 'No release'}: {reason}", file=sys.stderr)
    print(version or "")
