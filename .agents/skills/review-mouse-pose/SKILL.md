---
name: review-mouse-pose
description: Review Mouse Pose Suite changes for new lint or type errors, model loader bypasses, UI dependencies, comments, and regression risks. Use for code review and before a commit in this repo.
---

# Review a Mouse Pose Suite change

1. Check `git status -sb`, the intended base and both staged and unstaged diffs. Include new files. In a review-only task, report findings without editing.
2. Run the [quality checks](../../../README.md#verify-the-desktop-app) with the intended Git base. The quick hook omits Pyright. An invalid base or missing tool leaves the check incomplete.
3. Review each new comment in context. Prefer a name, type, test or guard for an internal invariant. Remove narration, dead code and justifications for workarounds when editing is in scope. Keep licenses, public API contracts and verifiable external constraints. Preserve required interpreter directives. Check claims about library behavior against the installed version. Report uncertainty if you cannot verify a constraint.
4. When pstack is available, apply its no-comments criteria before review and its pre-commit cleanup guidance before committing. Respect local authorization for delegation and edits. Check the diff for unrelated formatting, duplicate validation, speculative abstractions and exception handlers that hide failures.
5. Trace model calls through `mouse_pose_suite.common.torch_compat.load_model`. Inspect any changes to the loader itself. Check that coordinate systems, units, missing detections and frame ranges agree across producers and consumers. For desktop behavior, follow [verify-mouse-pose](../verify-mouse-pose/SKILL.md). Name the input and detector used.
6. Report concrete regressions with file locations and reproduction steps. State which tests ran, what remains unverified, and any constraints that still depend on human review.
