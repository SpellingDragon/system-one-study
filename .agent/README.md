# .agent/ — 本项目沉淀的 agent 资产

| 资产 | 说明 |
|---|---|
| `skills/`（git 子模块） | 指向 `SpellingDragon/skills` 的技能合集，本目录按子模块指针检出。其中的 `openspec-multilevel-planning/` 是多级变更规划-执行-验收方法论及其验收检查器；`mattpocock-skills/`、`x-api-skill/`、`cursor-plugins/` 是该仓库对第三方技能项目的引用，本仓不初始化它们 |
| `agents/openspec-apply.md` | 子智能体定义（源自 `openspec init --tools qoder` 生成的用户级 agent 定义）：OpenSpec 变更实施专家，含自主决策规则；本项目每域实施均由它承担 |
| `rules/common.md` | "One For All" 通用工程纪律（第〇层元规则 / 第一层操作纪律 / 第二层工程实测表）；frontmatter `alwaysApply: true`，宿主自动注入，供任何 coding agent 长期遵循；语言中立表述，不绑定具体仓库 |

用法总说明见仓库根 [AGENTS.md](../AGENTS.md)；skill 正文：
- [SKILL.md](skills/openspec-multilevel-planning/SKILL.md) — 六阶段工作流 / 核心原则 / 反模式 R 系列（编号以 SKILL.md 为唯一源，此处不写死区间）
- [review-checklist.md](skills/openspec-multilevel-planning/review-checklist.md) — 规划防线（覆盖性检查 + 编排四问可执行性 + verify 可判定性 + 一致性）
- [apply-orchestration.md](skills/openspec-multilevel-planning/apply-orchestration.md) — 执行防线（**编排文档模板 §〇：金字塔式派发唯一依据** / verify 三要素前置 / 派发令要素 / 完成度五查与重派三型 / 波次收尾独立偏差评估 / 计划缺陷回写 / 终态验收双路法）

**维护约定**：`skills/` 是子模块，技能的改动一律在其真源仓库提交并推送，本仓随后更新指针（`git submodule update --remote skills` 后提交）。`agents/` 与 `rules/` 仍在与用户级 agent 资产目录双写同步（本目录是入库的项目级真源）。派发 openspec-apply 时，prompt 派发令要素见 skill apply-orchestration §二——定义文件是它的行为底盘，派发令要素是它的任务订单。
