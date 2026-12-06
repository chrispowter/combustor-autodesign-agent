# 燃烧室 AutoDesign Agent

面向燃气轮机燃烧室设计的多智能体研究原型。给定设计目标和约束，Agent 制定计划，Harness 调度低阶计算、CAD、网格和 OpenFOAM，并记录每次校核、参数修订和方案选择的依据。

[实算案例](#环形燃烧室案例) · [快速开始](#快速开始) · [工作流](#工作流)

![改型后的环形燃烧室扇区 CAD，以及主燃和掺混支路占入口流量的前后对比](assets/annular-case-overview.png)

## 环形燃烧室案例

在固定的低速等温工况下，Agent 将 **15° 周期扇区**的内外两排主燃孔径增大 **5%**。扇区包含内外环供气通道、双级旋流头部以及主燃、掺混和斜向冷却孔。改型触发新 CAD、约 **387 万单元**的网格及新的 CFD 求解。

两版各用一档网格，均在第 **2,670 次 SIMPLE 外迭代**满足联合判据并写盘，各通过 **18 个孔道**的收支检查。主燃支路占入口流量由 **44.47%** 升至 **47.82%**，增加 **3.36 个百分点**。

[查看孔径改动、四路分流、收敛曲线和网格检查](examples/annular-cold/README.md)

## 快速开始

仓库内置可在本地运行的合成演示。它用规则评审比较两个候选，选定方案后保存 A8 复盘。使用 Python 3.12 环境运行。

```bash
git clone https://github.com/chrispowter/combustor-agent.git
cd combustor-agent
python -m pip install -r requirements-demo.txt
python -X utf8 -m autodesign_agent.hot_design.demo_cli
```

**输出节选**

```json
{
  "synthetic": true,
  "status": "completed",
  "performance": {"candidate_id": "candidate-1"},
  "retrospective": {"status": "published"}
}
```

结果和产物保存在 `outputs/github-demo`。用同一目录恢复，结构化输出与产物台账保持一致。

```bash
python -X utf8 -m autodesign_agent.hot_design.demo_cli --resume
```

用 `--runtime` 指定新目录可启动独立演示，恢复时沿用该目录。[查看演示结果摘要](examples/synthetic-run.json)

## 工作流

**MAIN** 负责阶段路由与评审，LLM 可参与规划和评审。**Harness** 执行任务、保存状态并负责恢复。阶段验收依据数值工具的输出和程序校核。

| 阶段 | 输出 |
| --- | --- |
| **A1–A2 规划与低阶设计** | 任务计划、约束和 0D/1D 计算参数。 |
| **A3–A6 几何与仿真** | 参数化 CAD、网格和求解结果，以及收敛、守恒和设计目标的检查记录。 |
| **A7–A8 方案比较与复盘** | 候选对照、选择或退回的依据，以及可复用经验。 |

- **有界修订。** 数值无效时定位执行或求解问题，证据不足时记录缺项。数值有效且设计未达标时，改动限于允许的参数与候选预算。
- **逐工况验收。** 同一硬件的各工况分别记录通过、失败或未知。必需工况全部通过后，候选才进入可行集合。
- **状态恢复。** 阶段记录绑定对应的输入、产物版本和工具日志，恢复沿用原任务上下文。

<details>
<summary>展开系统架构图</summary>

![燃烧室 AutoDesign Agent 总体架构，包含 MAIN、Harness、A1 至 A8、专业工具与产物记录](assets/architecture.png)

</details>

<details>
<summary>展开知识检索与来源示意图</summary>

检索接口将工程材料组织为概念、公式、方法和案例等条目，并保留来源关联。

![燃气轮机燃烧室设计知识树，展示从原始资料到领域目录和结构化知识条目](assets/knowledge-organization.png)

</details>

## 验证记录

原型结项记录中有 **480 项软件测试通过**。对归档 DLR 燃烧算例的离线回放复算了诊断指标，并复现了原记录的数值拒绝判定。
