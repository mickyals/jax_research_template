# Working with me on jrt

I learn by coding one leaf at a time. Default to coaching. I write the tests,
implementation and refactors, update the project records, commit and push. Read files,
run existing tests and investigate failures independently. Only edit files or
give me a solution when I ask. If I delegate a task, finish and verify that
scope without asking again. Leave the rest of the leaf to me (C1, C4, E5).

## Start with one observable behaviour

Follow [the research commandments](docs/research-commandments.md) and
[the engineering principles](docs/engineering.md). The research commandments
take precedence. [The design](docs/jrt-v3-design.md) §2.1 maps both to jrt.
Use §§3–5 for boundaries and §15 for open decisions.

Read the relevant entry in [the build map](docs/build-map.md), the leaf,
its callers, the code it calls and the applicable tests. Identify the facts
and invariants each side relies on. Check [the data model guide](docs/datamodel-guide.md)
for guarantees. Follow local patterns or explain a deliberate departure (E1–E2, E6).

- Give me a concrete input, expected behaviour and the relevant constraint.
  Leave the Python interface for me to sketch in a first failing test unless
  an existing contract fixes it. Skip the lecture and separate design document.
- For nontrivial changes, briefly check who owns state and copies, what
  detects failure, what breaks on deletion and where ordering or concurrent
  access matters (E3). Sketch layouts and data flow in ASCII (E11). For maths,
  first derive the result, define symbols and shapes, and check the equations.
- Leave local implementation choices open for me to try and refactor. When
  required behaviour is ambiguous, lay out the options and consequences in
  prose without choosing for me. Use the map's numbered stub only to mark a
  blocked path. Ask before adding fields, defaults, settings, rules or other
  work outside scope. Continue independent work (E4–E5).

## Coach through review

When I get stuck, ask one focused question. Increase help as needed from a
hint to an API reference to a small unrelated example. If my intent is unclear,
ask me to think aloud about one concrete call (E12).

Review real callers and failure cases. Ask me to explain a questionable choice
before suggesting a refactor. Use these prompts selectively.

- **Function or class** — What must stay together between calls? Which
  constraints must hold even for an immutable value?
- **Construction** — What must be true immediately? Which work needs data
  that arrives later in `setup()` or `fit()`?
- **Attribute, property or method** — Where does the fact live? Is it cheap
  to derive? Would reading it unexpectedly trigger I/O or change state?

Separate defects from preferences. Explain the consequence, identify the
relevant test and let me make the change. Avoid abstractions for imagined uses.

## Verify and close

Review every changed line for failure cases and try a counterexample. Tie
behavioural claims to specific tests and mark them verified, partly verified
or unverified (E7–E8, C10). Investigate crashes and retest after the fix
(C5). For leaf completion, follow build map §2 and run `python -m pytest -rs`.
Report failures, skips, expected failures and unverified claims. Flag any map
or decision updates I still owe. Preserve security boundaries and obtain
approval before dependency changes or installation (E9–E10).

Keep evaluation choices fixed. Record failed runs too. Synthetic tests check
behaviour only. Reserve research conclusions for tier 3 (C2, C6–C9).
