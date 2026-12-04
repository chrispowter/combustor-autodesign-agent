"""A6 rechecks saved face evidence and writes a reproducible hot performance report."""

import math
from pathlib import Path
import subprocess
import sys

from ...execution import read_json, save_json
from .monitoring import time_mean
from .postprocess import performance, surface_mean
from .surfaces import HotSurfaceHistory, fuel_statistics, surface_statistics
from .evaluation import engineering_evaluation, fuel_budget_interpretation


def analyze(solver, req, solver_id, output, *, plot_python=None):
    result = performance(solver, req, solver_id)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    diagnostics = {"evidence_kind": "scalar_service", "figures": [], "fuel_budget": None}
    if solver.surface_history_file:
        path = Path(solver.surface_history_file).resolve()
        if not path.is_relative_to(Path(solver.case_path).resolve()):
            raise ValueError("HOT_SURFACE_HISTORY_OUTSIDE_CURRENT_CASE")
        history = HotSurfaceHistory.model_validate(read_json(path))
        evaluated = surface_statistics(
            history,
            req.run_plan,
            candidate_id=solver.candidate_id,
            preparation_id=solver.preparation_id,
            mesh_revision=solver.mesh_revision,
        )
        fuel, budget, issues = fuel_statistics(history, req.run_plan, evaluated["window_s"])
        if evaluated["issues"] or issues or evaluated["window_s"] != solver.statistical_window_s:
            raise ValueError("HOT_A6_SAVED_STATISTICS_NOT_ACCEPTED")
        for name, metric in (evaluated["metrics"] | fuel).items():
            if solver.metrics.get(name) != metric:
                raise ValueError(f"HOT_A6_METRIC_DOES_NOT_MATCH_SAVED_FIELDS:{name}")
        for name in req.targets:
            if result.target_verdicts[name] != "unavailable" and name not in (evaluated["metrics"] | fuel):
                raise ValueError(f"HOT_A6_TARGET_NOT_IN_SAVED_FIELDS:{name}")
        outlet = next(s for s in history.surfaces if s.role == "outlet")
        series = evaluated["converted"][outlet.surface_id]
        times = [f.time_s for f in history.frames]
        start, end = result.window_s
        diagnostics = {
            "evidence_kind": history.evidence_kind,
            "source_history": str(path),
            "thermo_source": history.thermo_source_file,
            "window_s": result.window_s,
            "block_statistics": evaluated["diagnostics"],
            "fuel_budget": budget,
            "times_s": times,
            "outlet_instantaneous_mass_mean_Tt_K": [
                surface_mean(ts, ms)[0] for ts, ms in zip(series["Tt_K"], series["mdot"])
            ],
            "outlet_centres_m": outlet.centres_m,
            "outlet_face_ids": outlet.face_ids,
            "outlet_time_mean_Tt_K": [
                time_mean(times, [row[i] for row in series["Tt_K"]], start, end)
                for i in range(len(outlet.face_ids))
            ],
            "branch_flows_kg_s": {
                s.surface_id: {
                    "forward": result.metrics[f"branch.{s.surface_id}.forward_kg_s"].value,
                    "reverse": result.metrics[f"branch.{s.surface_id}.reverse_kg_s"].value,
                }
                for s in history.surfaces
                if s.role == "branch"
            },
        }
        save_json(root / "plot-data.json", diagnostics)
        python = str(plot_python or sys.executable)
        completed = subprocess.run(
            [
                python,
                "-I",
                str(Path(__file__).with_name("report_plot.py")),
                str(root / "plot-data.json"),
                str(root),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode:
            raise ValueError(f"HOT_REPORT_PLOTTING_FAILED:{completed.stderr[-2000:]}")
        figures = read_json(root / "figures.json")["files"]
        if not figures or any(not (root / name).is_file() for name in figures):
            raise ValueError("HOT_REPORT_FIGURES_MISSING")
        diagnostics["figures"] = figures
    else:
        diagnostics["limitation"] = (
            "This service supplied scalar metrics only; no face-field plots or fuel-fate evidence was provided"
        )
    engineering = engineering_evaluation(solver, req)
    engineering["formal_a6_report_generated"] = True
    if diagnostics.get("fuel_budget"):
        engineering["fuel_fate"] = fuel_budget_interpretation(diagnostics["fuel_budget"])
    diagnostics["engineering_evaluation"] = engineering
    save_json(root / "analysis.json", diagnostics)
    text = [
        "# 热态性能评价",
        "",
        f"候选：`{result.candidate_id}`；统计窗口：{result.window_s[0]:g}–{result.window_s[1]:g} s。",
        f"证据类型：`{diagnostics['evidence_kind']}`。工程发布就绪：否。",
        "",
        "| 指标 | 数值 | 不确定度 | 单位 | 目标判断 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, metric in result.metrics.items():
        value = (
            f"{metric.value:.8g}"
            if metric.value is not None and math.isfinite(metric.value)
            else "不可用"
        )
        uncertainty = f"±{metric.uncertainty:.4g}" if metric.uncertainty is not None else "—"
        text.append(
            f"| {name} | {value} | {uncertainty} | {metric.unit} | {result.target_verdicts.get(name, '未设目标')} |"
        )
    text += [
        "",
        "## 定义和证据边界",
        "",
        "不确定度列为既定统计筛查带，保留原数值和门槛，但尚无校准的置信覆盖率；不是已验证的 95% 置信区间。它包含分块离散、漂移和非线性全窗口/分块差，不包含网格、时间步、parcel 或模型误差。",
    ]
    text += ["", "## 逐目标适用性", "", "| 目标 | 数值区间比较（诊断） | 模型范围 | 正式判断 | 阻塞原因 |",
             "| --- | --- | --- | --- | --- |"]
    text += [f"| {name} | {row['diagnostic_interval_comparison']} | {row['model_applicability']} | {row['formal_verdict']} | {'; '.join(row['blocking_reasons']) or '—'} |"
             for name, row in result.target_assessments.items()]
    text += ["", "持续反应筛查通过不代表高效燃烧或稳焰裕度验证。蒸发、母体燃料消耗与化学能释放分别解释；库存变化必须保留。"]
    text += [
        f"\n- `{name}`：{metric.definition}"
        + (f"；不可用原因：{metric.reason}" if metric.reason else "")
        for name, metric in result.metrics.items()
    ]
    text += ["", "## 模型适用范围", ""] + [f"- {limitation}" for limitation in result.model_scope]
    if diagnostics["evidence_kind"] == "synthetic":
        text += [
            "",
            "本报告使用明确标识的合成数据，仅检查软件和数值定义，不能作为 CFD 或燃烧室性能证据。",
        ]
    if "limitation" in diagnostics:
        text += ["", diagnostics["limitation"]]
    text += [f"\n![{name}]({name})" for name in diagnostics["figures"]]
    (root / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    files = [
        str(root / name)
        for name in ["performance.json", "analysis.json", "report.md", *diagnostics["figures"]]
    ]
    result = result.model_copy(update={"report_files": files})
    save_json(root / "performance.json", result.model_dump(mode="json"))
    return result
