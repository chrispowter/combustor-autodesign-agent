# 燃烧室 AutoDesign Agent

**简体中文** · [English](README.en.md)

AutoDesign Agent 是面向燃气轮机燃烧室设计的多智能体研究原型。给它一组设计目标、工况和允许调整的参数，它会把任务拆成低阶计算、几何建模和流动仿真等步骤。沿着任务记录，可以从一次方案选择追溯到使用的几何版本、求解结果和评审依据。

[Agent 如何工作](#工作流) · [环形燃烧室案例](#环形燃烧室案例) · [运行本地演示](#快速开始)

## 工作流

**主控 Agent（MAIN）决定下一步做什么，执行框架（Harness）负责运行工具和保存状态。** 语言模型可参与 MAIN 的规划与评审，计算值来自专业数值工具。Harness 检查阶段输入，把工具日志、输出文件和评审意见关联到同一任务，供后续阶段使用，也支持中断后恢复。

![AutoDesign Agent 总体架构。MAIN 与 Harness 协同，按需调用 A1 至 A8 的专业 Agent、领域工具和校验程序](assets/architecture.png)

| 设计环节 | Agent 做什么 | 留下什么 |
| --- | --- | --- |
| A1–A2 规划与初步设计 | 整理工况、目标和约束，通过 0D/1D 计算确定设计参数。 | 任务计划、参数及其取值依据 |
| A3–A6 建模与计算 | 从参数生成 CAD 和网格，调用 OpenFOAM® 求解，检查收敛性、守恒和目标指标。 | 对应版本的几何、网格、求解记录和评价结果 |
| A7–A8 方案比较与复盘 | 比较候选在各个必需工况下的表现，记录选择或退回的理由。 | 候选对照、逐工况结论和复盘记录 |

一次计算结束后，MAIN 先判断数值结果是否可信，再判断设计是否达标。数值无效时，流程转入诊断。证据不足时，对应工况记为“未知”。结果可信但未达标时，Agent 可以在指定的参数范围和候选数量内发起修订。只有全部必需工况通过，方案才进入可行候选集合。

<details>
<summary>查看 Agent 如何检索设计依据</summary>

检索接口按概念、公式、方法和案例组织工程资料。Agent 可以从条目追溯来源，为参数选择或评审提供依据。

![燃烧室设计知识的组织方式，展示工程资料、领域目录和结构化条目的关系](assets/knowledge-organization.png)

</details>

## 环形燃烧室案例

**内外两排主燃孔的孔径同时放大 5%，空气会怎样重新分配？** 这次任务取环形燃烧室的 15° 周期扇区，包含内外环供气通道、双级旋流头部、主燃孔、掺混孔和斜向冷却孔。

Agent 固定其余 38 项设计输出和入口工况，按新孔径重建 CAD 与网格。基线和改型分别完成一次低速等温冷态求解，均在第 2,670 次 SIMPLE 外迭代满足联合收敛判据。Agent 随后调用后处理工具核对保存的流场，两版各有 18 个孔道通过流量收支检查。

![改型后的环形燃烧室扇区 CAD，以及主燃和掺混支路占入口流量的前后对比](assets/annular-case-overview.png)

在这一工况下，两版各用一档网格。主燃支路占入口流量由 **44.47% 升至 47.82%**，增加 **3.36 个百分点**。掺混支路由 **46.44% 降至 43.49%**，是四组支路中降幅最大的一组。

[完整案例](examples/annular-cold/README.md) · [分流、压差和网格检查数据（JSON）](examples/annular-cold/results.json)

## 快速开始

想看 Agent 怎样选择方案、保存记录和恢复任务，可以运行仓库自带的双候选合成演示。演示使用规则评审，在本地即可完成，无需 API 密钥或 OpenFOAM。以下命令适用于 Python 3.12 环境。

```bash
git clone https://github.com/chrispowter/combustor-autodesign-agent.git
cd combustor-autodesign-agent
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

演示将记录写入 `outputs/github-demo/hot/`。可以打开以下文件查看 Agent 的决策过程。

- `traces/github-demo.trace.jsonl` 记录阶段路由、工具调用和评审。
- `artifacts/github-demo.artifacts.jsonl` 列出各阶段保存的产物。
- `memory/retrospectives/github-demo/` 保存 A8 复盘的证据和评审记录。

恢复同一任务时，演示返回相同的结构化结果，并复用已有产物记录。

```bash
python -X utf8 -m autodesign_agent.hot_design.demo_cli --resume
```

用 `--runtime` 指定新目录可启动独立演示，恢复时沿用该目录。[查看演示结果摘要](examples/synthetic-run.json)

## 验证记录

原型结项记录中有 **480 项软件测试通过**。对归档 DLR 燃烧算例的离线回放复算了诊断指标，并复现了原记录的数值拒绝判定。

## 版权

© 2026 chrispowter。对其享有著作权的项目原创内容保留所有权利。当前未授予项目级开源许可。[版权与第三方署名](COPYRIGHT.md#中文)
