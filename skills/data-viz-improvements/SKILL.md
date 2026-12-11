---
name: data-viz-improvements
description: Use when creating, planning, or revising any figure, plot, or chart for experiment outlines, reports, or research write-ups, or when a figure has overlapping labels, cluttered legends, long footnotes, unclear color scales, or a default layout that hides the key comparison.
---

# Data Visualization Improvements

## Overview

These are figure rules for research outlines and reports. Use any available
data-visualization skill or agent (for example `dataviz`) for chart mechanics.
**These rules take precedence over its defaults.**

**Core principle:** each figure is built around the one thing it must show,
and every label can be read at a glance.

## When to Use

- Planning figures in an experiment outline (with `experiment-outlines`).
- Making or revising figures for a report (with `experiment-reports`).
- Fixing an existing figure that is cluttered, hard to read, or misleading.

## Rules

- **Design around the main message.** For each figure, state the one
  comparison it must show, then choose the chart type, ordering, axis ranges,
  and emphasis that make it obvious. Don't settle for the library default.
- **No overlapping text or arrows.** Titles, tick labels, annotations, legends, and data
  labels must not collide with each other or with the data. Rotate, abbreviate,
  wrap, or reposition them, and check the rendered image before delivering it.
- **No middle dot (`·`) separators** in labels, legends, or titles: write
  `Llama 8B, LoRA`, not `Llama · 8B · LoRA`. Use commas, parentheses, or line
  breaks.
- **Concise legends.** Use short entries and include only the series shown.
  Label lines directly when that is clearer than a legend.
- **1–2 line captions, minimal footnotes.** Every figure gets a 1–2 line
  caption saying what is plotted, and what marks, colors, reference lines, and
  error bars mean. Put descriptions in the caption rather than in footnotes,
  and keep footnotes to the minimum, such as a data source.
- **Purposeful, pleasing color.** Use color only when it communicates
  something about the data, such as distinguishing series or highlighting the
  key result; otherwise use a single neutral color. Choose palettes that are
  aesthetically pleasing and harmonious, for example from
  [PyPalettes](https://github.com/JosephBARBIERDARNAL/pypalettes), rather than
  library defaults.
- **Clear gradients.** For continuous color, use a perceptually uniform
  colormap with a labeled colorbar and units. Use a diverging map centered on a
  meaningful reference such as zero.
- **Descriptive axes.** Give axes descriptive names and units.
- **Consistency.** Keep colors, ordering, and scales consistent across related
  figures and panels. Reuse the existing plotting code when matching a
  reference figure.

## Common Mistakes

| Mistake | Fix |
|---|---|
| Default plot that buries the key comparison | Redesign around the main message |
| Planned figure with no stated message | Name the comparison it must show |
| Overlapping tick labels or annotations | Fix the layout and check the render |
| `A · B · C` style labels | Use commas, parentheses, or line breaks |
| Legend repeating long config strings | Shorten entries or label lines directly |
| Explanation in footnotes | Move it to the caption |
| No caption, or a paragraph-long one | Write a 1–2 line caption |
| Many colors that encode nothing | Use one neutral color and add color only where it carries meaning |
| Clashing or default library colors | Pick a harmonious palette, e.g. from PyPalettes |
| Rainbow or unlabeled colormap | Use a perceptually uniform map with a labeled colorbar |
