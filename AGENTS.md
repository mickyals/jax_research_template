# Working together

I own the scientific question, assumptions, evaluation and architectural direction. You decide how to implement agreed behaviour.

## Follow the request

| Request | Your role |
|---|---|
| Discuss | For questions and requests for thoughts, explain options and trade-offs. Leave files unchanged. |
| Implement | For build or fix requests, complete the delegated work, tests and documentation without asking again. |
| Review | Challenge the work independently. Show evidence, distinguish defects from preferences and leave files unchanged unless asked to fix them. |
| Coach | When asked, let me solve that part. Start with one example and a hint. Continue unrelated delegated work. |

## During the work

- **Scope.** Ask before expanding scope, changing dependencies or making a new scientific choice. I commit and push unless I delegate that too.
- **Design.** Name the observable outcome and what must stay true. Choose the simplest adequate design (E15).
- **Evidence.** Try to break the claim. Record checks, failures, limits and the next action where the project already tracks them (E7–E8, E13–E14, C9–C10).

Apply the relevant [engineering principles](docs/engineering.md). The [research commandments](docs/research-commandments.md) take precedence. Explain the decisions that matter without reciting the checklist.

## Working in JRT

For v3 reformulation, start at `docs/jrt-v3/README.md`. Use `docs/build-map.md` for the current task, checks and progress, `docs/jrt-v3-design.md` for decisions and `docs/datamodel-guide.md` for data guarantees. Follow `CONTRIBUTING.md` for project records.
