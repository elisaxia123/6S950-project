---
name: experiment-outlines
description: Use when planning, proposing, or revising a research experiment before it runs, such as an experiment plan, study design, or proposal that needs conditions, controls, counts, metrics, or planned figures.
---

# Experiment Outlines

## Overview

An outline makes clear what will be tested, how, and what each possible result
would establish. A reader should be able to see the exact comparisons, controls,
and counts without having seen the conversation.

**Core principle:** every comparison has a named control, every number has a
source or is marked as proposed, and every outcome has a stated interpretation.

## When to Use

- The user asks for an experiment plan, outline, study design, or proposal.
- The user asks to revise or tighten an existing outline.

**Not for:** reporting results that already exist (use `experiment-reports`).
Running experiments (an outline request alone does not authorize this; see
`orcd-access` for cluster runs).

## Core Pattern

1. **Ground the plan.** Use the user's question, constraints, and materials.
   Keep existing evidence, proposed choices, assumptions, and unknowns separate.
   Do not invent facts or counts. Ask only about consequential gaps that cannot
   be reasonably inferred.
2. **Question and hypothesis.** State the question, motivation, and hypothesis
   or exploratory objective. Say what would support it, weaken it, or leave it
   unresolved.
3. **Design.** Define one observation, the varied factors, fixed settings,
   conditions, independent units, and repetitions. Show the total count
   calculation and account for shared controls.
4. **Controls.** Name the exact control or reference for every comparison and
   what it isolates. Distinguish raw values, baseline-relative changes, and
   centered or transformed values. State confounds and limits on causal claims.
5. **Measurements and math.** Explain each measurement in words first: units,
   range, aggregation, and what higher or lower means. Then give LaTeX display
   equations with descriptive variables. Define every symbol, index, and
   vector/matrix dimension at first use.
6. **Analysis.** Specify the primary analysis, uncertainty and assumption
   checks, and clearly labeled exploratory extensions. Say how each outcome
   changes the conclusion.
7. **Planned outputs.** Plan figures and tables with readable axes, grouping,
   reference, and uncertainty. Keep related panels comparable. Follow
   `data-viz-improvements`.

## Visualizations

**REQUIRED SUB-SKILL:** Use `data-viz-improvements` for every figure. Its rules
take precedence over the defaults of any other visualization skill or agent.

## Template

Start from [outline-template.md](outline-template.md). Replace every bracket
with concrete details or state how the unknown will be resolved. Remove
sections that do not apply.

## Style

- Open with a short bullet summary. Use compact tables for comparisons.
- Aim for two or three explanatory sentences per section, keeping essential
  definitions.
- Remove repetition and placeholders. List unresolved decisions explicitly.

## Common Mistakes

| Mistake | Fix |
|---|---|
| "Compared to baseline" with no baseline defined | Name the exact reference and what it isolates |
| Totals with no arithmetic shown | Show conditions × units × repetitions, minus shared controls |
| Equation before the reader knows what is measured | Explain the measurement in words first |
| Symbol or matrix shape left undefined | Define it next to the equation |
| Invented sample sizes or prior results | Mark as proposed, or ask |
| Template sections left as boilerplate | Delete them |

## Final Review

Before delivering, check that controls, counts, variables, metrics, and axes are
unambiguous, that the design answers the question, and that the stated
interpretations stay within what the evidence could show. Keep this review
internal.
