# Research commandments (the user's, 2026-11-14, updated 2026-12-16; for every project)

These principles apply across projects.
[Design §2.1](jrt-v3-design.md#21-the-commandments-and-engineering-principles-in-jrt)
describes how JRT applies them. Adapted, in our own words, from the research commandments of Zimmer,
Pelleriti, Roux & Pokutta (2026), *The Agentic Researcher: A Practical Guide to AI-Assisted
Research in Mathematics and Machine Learning*, arXiv:2603.15914 [cs.LG],
https://arxiv.org/abs/2603.15914 (checked against arXiv 2026-11-14):

    @misc{zimmer2026agenticresearcherpracticalguide,
      title         = {The Agentic Researcher: A Practical Guide to AI-Assisted Research
                       in Mathematics and Machine Learning},
      author        = {Max Zimmer and Nico Pelleriti and Christophe Roux and Sebastian Pokutta},
      year          = {2026},
      eprint        = {2603.15914},
      archivePrefix = {arXiv},
      primaryClass  = {cs.LG},
      url           = {https://arxiv.org/abs/2603.15914}
    }

**Integrity**
1. **Keep every stated intention.** If you say you will do something, do it, or say at the
   start what you are deferring and why.
2. **Never manipulate evaluation.** Never change metrics, test sets, fixed hyperparameters,
   label definitions or sample counts to make a result look better; never hard-code results
   or pick seeds. A modelling choice the user has not agreed (a weight, a filter, a
   normalisation) is not added.
3. **Never fabricate a citation.** Check every reference against its source (title, authors,
   year, venue, identifier) before writing it; if it cannot be found, say so.

**Autonomy**
4. **Finish all work that needs no input, then report once,** with every result. Do not drop a
   task as "too long to implement"; only compute measured in days is a reason to defer.
5. **A crash is a bug, not a verdict.** Investigate, fix, re-run; an out-of-memory error means
   find what was materialised, not "it does not scale".

**Rigour**
6. **One variable per experiment.** Compare runs that differ in one thing.
7. **Evaluate in tiers.** Tier 1: it runs (tests, synthetic data). Tier 2: signal on a small
   real subset. Tier 3: the full evaluation that is reported. Never conclude from tiers 1-2. A
   test on synthetic data shows only that code runs and computes what it states; it never
   validates a design or evaluation choice.
8. **Bound expectations.** Before claiming an improvement, state the best case it could reach
   and the no-skill baseline, and say how close the result is.

**Records**
9. **Record everything, failures included.** Each experiment: goal, hypothesis, method,
   results table, analysis, next steps; figures for distributions and comparisons. Keep a
   living list of open questions, unverified claims and deferred work. Not recorded = did not
   happen.
10. **Verify before claiming.** Assume you are wrong until checked: write a script that
    tries to break the claim (random inputs, edge cases, brute force on small cases) and grade
    each claim verified, partly verified or unverified.

**Compute-heavy work** (when it applies): one independent experiment per GPU or node, all of
them busy; long output to log files, read with `tail`, inspected only when something looks
wrong; reduce memory systematically before calling a method unscalable.

**Mathematical work** (when it applies): derive step by step before coding and cross-check the
source equations; define every symbol with its shape before use; search for counterexamples
before attempting a proof.
