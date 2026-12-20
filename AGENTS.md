# Working in HMC-Online

Read CLAUDE.md, the applicable notes under docs/, docs/packaging_plan.md and
docs/v3plan.md before core
changes. Preserve the existing research and experiment instructions. The plan is
authoritative for the v3 API, style, mathematics and verification. Legacy QP,
imports and energy signs in CLAUDE.md describe the pre-v3 code. Keep v3.1 deferred.

- Work on v3 from the repository root in HMC-Research. Obtain explicit permission
  before executing JAX, including imports, test collection, tests and experiments.
  Honor the approved scope. Never overwrite existing golden data. Do not weaken
  tests or merge to main without approval.
- Escalate unresolved mathematical or architectural choices to the user. Separate
  exact implicit-map claims from solver and quadrature errors. Record decisions,
  file owners, evidence and remaining issues in docs/v3-log.md.
- The primary thread is lead architect. Own dependency ordering, public interfaces,
  mathematical correctness, review, staged commits and final integration.
- Automatically delegate independent tasks when useful, with at most three active
  children and four agents including the lead. Only the lead delegates. Give each
  writer exclusive files, use separate worktrees for conflicts and return concise
  evidence. The lead reviews each change before committing.
- Choose the least costly reliable specialist in .codex/agents. Use utility for
  inventory, docs and mechanical changes, implementation for established JAX APIs,
  numerical for derivations and numerical algorithms, and verification for
  independent checks. Escalate uncertainty, failed implementations or ambiguous
  math to a stronger specialist or the lead. Avoid duplicate work.
- Check the active client model catalog before dispatch. Use explicit model and
  effort selections when a client only exposes direct subagent overrides.
  Do not silently substitute an unavailable model.
