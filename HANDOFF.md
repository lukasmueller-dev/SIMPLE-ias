# Handoff: drop-roadmap

## State

- This branch has no `PROJECT_ROADMAP.md` and no `PROJECT_STATUS.md`. No tracked file mentions the roadmap.
- Both files exist only as untracked files in the main checkout (`feat/g1-pour`), both from the 2026-10-27 scaffold.
- The main checkout holds the one hit: `PROJECT_STATUS.md:24` says "Planned work lives in `PROJECT_ROADMAP.md`".
- The done-when already holds in this worktree. The branch has no diff to make.

## Next action

Pick one:

- Delete the roadmap by hand in the main checkout: `rm PROJECT_ROADMAP.md` and remove the `## Roadmap` section of `PROJECT_STATUS.md`. Then add the line `2026-12-09: no roadmap file; the vibe queue is the only backlog.` under Key decisions.
- Or commit `PROJECT_STATUS.md` on the default branch first. Then queue this job again.

## Blockers

- The job may write only in this worktree. It cannot reach the untracked files in the main checkout.
- A new `PROJECT_STATUS.md` here would clash with the untracked one in the main checkout on the next checkout or merge.
