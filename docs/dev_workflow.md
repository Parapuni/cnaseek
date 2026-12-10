# Development and bidirectional cross-review

`main` holds reviewed milestones. Start a focused `feat/<topic>` branch from `main` and keep implementation, verification, and the review handoff on that branch.

1. **Plan and cross-review.** One agent drafts the milestone plan, including interfaces, behavior to preserve, and acceptance tests. The other reviews it against the prototype and records any blocking findings. Agree on changes to the plan before implementation.
2. **Implement and hand off.** The implementation agent follows the accepted plan, checks the working tree diff, and records verification commands, results, and remaining checks. For Milestone 0, Codex CLI is the implementation engineer and Antigravity reviews the uncommitted working tree on `feat/init-package-migration`.
3. **Review in the other direction.** The reviewing agent installs the editable package with `pip install -e ".[dev]"`, runs `python -m pytest -q`, and checks the CLI and exported files against the contract. Record actionable findings with file locations and reproduction steps. The implementation agent addresses findings on the same branch and reports the new verification results. Reverse reviewer and implementer roles when Antigravity implements a subsequent change.
4. **Integrate after approval.** The designated integration owner checks the final diff, commits the reviewed feature branch, merges it into `main`, and pushes. For Milestone 0 this is Antigravity. Review both modified and new files, since ordinary `git diff` omits untracked files.

Treat changes to the inference equations as a separately reviewed milestone. Review changes to the matrix loader using bin-level and sub-bin inputs, and verify that HCBench exports retain their file names and schemas.
