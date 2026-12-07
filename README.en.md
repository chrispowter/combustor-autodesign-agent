# Combustor AutoDesign Agent

[简体中文](README.md) · **English**

AutoDesign Agent is a multi-agent research prototype for gas turbine combustor design. Given design targets, operating conditions and a set of adjustable parameters, it breaks a task into low-order calculations, CAD and flow simulation. Each design decision links back to the geometry, solver output and review that informed it.

[How the agent works](#how-the-agent-works) · [Annular combustor case study](#annular-combustor-case-study) · [Run the local demo](#quick-start)

## How the agent works

**The coordinating agent (MAIN) decides what to do next. The Harness runs the tools and saves the task state.** A language model can help MAIN plan and review the work. Engineering tools produce the numerical results. The Harness checks each stage’s inputs and keeps its outputs, logs and review decisions together so the next stage, or a resumed run, can use them.

![Combustor AutoDesign Agent architecture, showing the coordinating agent, execution harness, eight specialist agents, domain tools and numerical checks](assets/architecture.en.png)

| Design stage | What the agent does | What it records |
| --- | --- | --- |
| A1–A2 · Planning and preliminary design | Identifies operating points, targets and constraints. Uses 0D and 1D calculations to set design parameters. | Task plan, parameter values and the basis for choosing them |
| A3–A6 · Geometry and simulation | Builds the CAD model and mesh, runs OpenFOAM® and checks convergence, conservation and design metrics. | Geometry and mesh versions, solver output and evaluation results |
| A7–A8 · Selection and retrospective | Compares candidates across the required operating points and explains why a design was selected or returned for revision. | Candidate comparisons, a decision for each operating point and a retrospective |

MAIN first checks whether the numerical results are reliable enough to assess the design. A numerically invalid run goes to diagnostics. An operating point with insufficient evidence stays *unknown*. If a reliable result misses its target, the agent can propose a revision within the allowed parameter ranges and candidate budget. A candidate is feasible only when it passes every required operating point.

<details>
<summary>How the agent retrieves design evidence</summary>

The retrieval interface organizes engineering references into concepts, formulas, methods and cases. Each entry retains its source so the agent can trace the basis for a parameter choice or a review decision.

![Combustor design knowledge tree. Roots represent source materials, branches represent engineering topics, and leaf cards hold traceable concepts, formulas, methods and cases.](assets/knowledge-organization.en.png)

</details>

## Annular combustor case study

**If the primary holes in both liner walls are 5% larger in diameter, where does the air go?** The model covers a 15° periodic sector with inner and outer air supply passages, a two-stage swirler, primary and dilution holes, and angled cooling holes.

The agent held the other 38 design outputs and the inlet condition fixed, then rebuilt the CAD model and mesh. Both the baseline and modified geometries met the combined convergence criteria at SIMPLE outer iteration 2,670 in separate low-speed, isothermal cold-flow runs. Post-processing confirmed the flow balance for all 18 passages in each run.

![CAD of the modified sector and a comparison of primary and dilution flow as percentages of inlet flow](assets/annular-case-overview.en.png)

At this operating point, with one mesh per geometry, the primary holes’ share of inlet flow rose from **44.47% to 47.82%**, a gain of **3.36 percentage points**. The dilution holes’ share fell from **46.44% to 43.49%**, the largest decrease among the four flow paths.

[Full case study](examples/annular-cold/README.en.md) · [Flow split, pressure difference and mesh checks (JSON)](examples/annular-cold/results.json)

## Quick start

Run the bundled synthetic demo to see how the agent compares two candidates, records its choice and resumes a task. It uses rule-based review and runs locally with Python 3.12. No API key or OpenFOAM installation is required.

```bash
git clone https://github.com/chrispowter/combustor-autodesign-agent.git
cd combustor-autodesign-agent
python -m pip install -r requirements-demo.txt
python -X utf8 -m autodesign_agent.hot_design.demo_cli
```

**Selected fields from the output**

```json
{
  "synthetic": true,
  "status": "completed",
  "performance": {"candidate_id": "candidate-1"},
  "retrospective": {"status": "published"}
}
```

The demo writes its records to `outputs/github-demo/hot/`. Open these paths to inspect how the agent reached its decisions.

- `traces/github-demo.trace.jsonl` records stage routing, tool calls and reviews.
- `artifacts/github-demo.artifacts.jsonl` lists the artifacts saved at each stage.
- `memory/retrospectives/github-demo/` contains the evidence and review records for the A8 retrospective.

Resuming the same task returns the same structured result and reuses the existing artifact records.

```bash
python -X utf8 -m autodesign_agent.hot_design.demo_cli --resume
```

To start an independent run, pass a new directory with `--runtime` and use that directory again when resuming. [View the recorded demo result](examples/synthetic-run.json)

## Verification

The prototype’s closeout record lists **480 passing software tests**. In a separate offline replay, the Harness recomputed diagnostic metrics for an archived DLR combustion case and reproduced the original decision to reject the run on numerical grounds.

## Copyright

© 2026 chrispowter. All rights reserved in the original project material for which chrispowter holds copyright. No project-wide open-source license has been granted. [Copyright and third-party notices](COPYRIGHT.md#english)
