# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---
# Rules for directory
Please keep the directory clean and well-structured. 
**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## Research execution priorities

- Target high-accuracy, real-time, metric stereo video depth for endoscopy.
  The core problem is transferring strong natural-image pretraining to
  endoscopic macro scenes with large disparity, low texture, specularities,
  and scarce labels. Unlike visually plausible monocular relative depth, the
  output must preserve calibrated absolute scale for surgical use.
- Train on SCARED datasets1--5, select methods on datasets6--7, and reserve
  datasets8--9 for final evaluation. Never train, tune, route, or select using
  datasets8--9.
- Prefer proven pretrained modules and make only the critical changes needed to integrate them.
- Use seed 0 short pilots first. Continue only when validation EPE and bad-pixel
  metrics show a credible gain; theory and novelty claims must follow results.
- Do not spend effort on repository-wide audits, hashes, defensive scaffolding, speculative tests, or unrelated refactors unless they directly unblock the experiment.
- Store datasets, checkpoints, prediction caches, and other large artifacts under
  `/home/ubuntu/zhixingyuan/develop/sjx/`. Keep `/home/ubuntu` and `/tmp` for
  Conda, code, logs, and small transient files only.
