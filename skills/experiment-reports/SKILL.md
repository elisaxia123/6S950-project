---
name: experiment-reports
description: Use when writing, consolidating, or revising a report of experiment results from results files, code, tables, figures, or notes, such as evaluation reports, method comparisons, or research write-up updates.
---

# Experiment Reports

## Overview

A report states what was tested, what happened, and how far the evidence goes.
Write it for a reader who has not seen the experiment or the conversation.

**Core principle:** the design is complete and the analysis is brief. Every
setup detail needed to reproduce the experiment is stated, every number traces
to recorded evidence, every comparison names its control, and the analysis
highlights only the trends that matter.

## When to Use

- Results exist and need a write-up, a summary table, or figures.
- An existing report needs new results, fixes, or consolidation.

**Not for:** planning an experiment that has not run (use
`experiment-outlines`).

## Workflow

1. Read the results, configuration, analysis code, and any existing report.
   Flag missing or provisional results. Do not fill gaps with estimates.
2. Lead with the question and the main finding.
3. Document the full experiment design in the setup table. Leave nothing
   important out:
   - **Datasets:** source, version, splits, sizes, and filtering.
   - **Models and methods:** what is varied or compared, and the control.
   - **Parameters:** hyperparameters, configuration values, seeds, compute.
   - **Evaluation metrics:** definition, units, range, and improvement direction.
   - **Protocol:** inputs → outputs, experimental units, repetitions, and
     aggregation.
4. Build the report from [report-template.md](report-template.md). Remove
   unused sections and rows. Repeat the analysis block only for distinct
   questions. Put long derivations and secondary results in an appendix.
5. End with a short list of 2–4 future experiments. Give each one line on
   what it tests and which result or gap motivates it, most informative first.
6. When revising, edit the report itself. Keep tables, figures, captions,
   equations, and conclusions in sync. Keep useful math when adding diagrams.

## Mathematics

- Give relevant math as LaTeX equations, each with a sentence on what it
  computes and how it answers the question.
- Define every symbol, abbreviation, and index at first use, with units,
  range, and improvement direction.
- For vectors and matrices, give dimensions and what rows, columns, and entries
  represent. Say what one datapoint is and what each sum or average runs over.
- Distinguish coefficients, predictions, raw measurements, and relative
  changes. Add a small worked example when it resolves an ambiguity.

## Controls and Comparisons

- Name the exact control for each analysis: how it is built, what is matched,
  and what differs. Do not assume different analyses share a control.
- For differences and ratios, state the subtraction order or denominator.
- Keep fitting, calibration, selection, and evaluation data separate.

## Results and Figures

- Put key comparisons and baselines in an early summary table. Show
  condition-level results when the aggregate hides differences.
- Use consistent units and precision. State the source, type, and level of
  uncertainty; keep asymmetric bounds asymmetric.

## Brief Analysis

**Analysis must be brief and cover only the important trends.** This applies
to every results and analysis section:

- Write at most 2–3 lines per section: the main trend, its size, and one
  qualification if needed.
- Don't restate numbers already in a table or figure. Skip minor fluctuations
  and secondary observations, or move them to the appendix.
- Separate observations from interpretation. Mention failures, tradeoffs, and
  limitations only when they change the conclusion.

## Visualizations

**REQUIRED SUB-SKILL:** Use `data-viz-improvements` for every figure. Its rules
take precedence over the defaults of any other visualization skill or agent.

## Common Mistakes

| Mistake | Fix |
|---|---|
| Number with no source in the results | Trace it, or mark it as provisional |
| "Improves by 5%" with no denominator | State the reference and absolute values |
| One control assumed across analyses | Name the control per analysis |
| Error bars with no definition | State the type (SD, SE, CI), level, and n |
| Table updated, caption and text stale | Update all of them in the same edit |
| Conclusions broader than the evidence | Narrow the claim to the conditions tested |
| Analysis restating every number | Keep only the 1–2 trends that matter |
| Setup missing parameters, dataset splits, or metric definitions | Complete the setup table |

## Final Review

Before delivery, check numbers against the sources, design completeness
(parameters, datasets, metrics), variable definitions, controls, analysis
brevity, figure captions and readability, and links.
