# Engineering principles (the user's, 2026-11-16, updated 2026-12-16; for every project)

They sit beside the research commandments (research-commandments.md) and never override them;
a project's own CLAUDE.md says how they apply there. The items below are adapted, in our own
words, from the engineering parts of a set of agent instruction files published as a GitHub
gist by acidgreenservers (https://gist.github.com/acidgreenservers/001185d63e5cd65f9fbe6f7a1c70a200,
revision 055be88, read 2026-11-16). What was not taken, and why, is listed at the end.

**Before a change**
1. **One home for each truth.** Before writing a helper, a constant, a name or a record, find
   where it already lives. A second copy is a rumour: it drifts from the first.
2. **Map both sides of every bridge before crossing it.** Read the callers and the callees of
   what you change, and the invariants they rely on, before changing it.
3. **Four questions for every change that is not trivial:**
   - *Where does the state live?* Who owns it, and what else holds a copy.
   - *Where does the feedback live?* Which test, check or log fails if it breaks.
   - *What breaks if this is deleted?* The coupling, and how far a mistake would spread.
   - *When does timing matter?* Ordering, two writers at once, a file another program has
     open.
4. **Ambiguity is never written as code.** Say it in prose: lay out the potential directions
   and what each implies, without picking one, and never as a blank question.
5. **Stay in scope.** A change that needs work outside the task is named and asked about, not
   done. An addition nobody asked for (a field, a setting, a default, a rule) is asked about
   before it is written in.

**Writing it**
6. **Reason first, code second.** Follow the surrounding patterns, or say why one is broken on
   purpose.
7. **Code must survive your own attempt to break it.** Review every line adversarially before
   reporting it done.
8. **A test is the oracle.** A claim about behaviour points at the test that checks it.
9. **Security is part of the design, not added after.** Never print or commit a secret;
   validate at the seams (file formats, external data, other processes); unpickling,
   downloads and anything that runs code from outside are treated as untrusted.

**Dependencies**
10. **Pin known-good versions; ask before installing.** Prefer releases out for at least a
    week: supply-chain attacks are usually caught within days.

**Communicating**
11. **Draw it.** Sketch layouts and data flow as ASCII diagrams rather than describing them in
    prose.
12. **When a request is hard to read, ask the user to think aloud** (their raw reasoning,
    anywhere in the reply) rather than guessing.

**Not taken from the gist**
- Declaring a solution immutable above a confidence threshold and then checking only syntax:
  it contradicts commandments 7 and 10.
- Filling gaps in the user's intent with settings or features they did not ask for: it
  contradicts commandment 2 (no unagreed modelling choices) and item 5.
- An agent-kept STATE.md with commits, staging and release tags by the agent: the user commits
  and pushes, and the state already has one home (the design documents).
- Unasked feature proposals in a roadmap; confirming before every step (commandment 4: finish
  what needs no input, then report once); "never execute external commands".
- The identity and persona files (naming, dreaming, heart): nothing in them is engineering.
