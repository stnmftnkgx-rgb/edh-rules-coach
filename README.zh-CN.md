# EDH Rules Coach

EDH Rules Coach 是一个本地优先、重视规则合法性的 Commander/EDH 出牌建议引擎。它把两个容易混在一起的问题分开：

1. 规则层负责判断动作和目标是否合法；
2. 策略层只在合法动作中排序，并解释推荐原因。

如果系统无法确认规则或截图局面的可信度，它会选择“不推荐”，而不是猜一个动作。

> 本项目是独立社区项目，与 Wizards of the Coast、Scryfall 和 Forge 没有隶属、赞助或官方认可关系。详见 [NOTICE.md](NOTICE.md)。

## 当前能力

- 读取 JSON 局面并通过命令行给出建议。
- 没有外部规则引擎时，使用保守的候选动作生成器。
- 检查永久物类型、玩家目标、辟邪、帷幕和静态保护文字。
- 读取牌表并进行 Commander 构筑基础检查。
- 可选下载 Scryfall bulk data，在本地建立卡名索引；仓库不包含其数据集。
- 可选连接 Forge；仓库不包含 Forge 源码和发行包。
- 提供启发式、线性策略、Forge 动作先验和局面策略训练/评估工具。
- 提供截图和 TTS 标注工具，并带低置信度安全闸门。
- 当前有 130 个单元测试。

## 快速开始

需要 Python 3.11 或更高版本。截图和卡图辅助功能需要 Pillow、NumPy 和无界面的 OpenCV；规则、牌表和文本局面流程其余部分使用 Python 标准库。

从 PyPI 安装正式版本：

```powershell
python -m pip install edh-rules-coach
edh-coach --help
```

安装开发版本：

```powershell
git clone https://github.com/stnmftnkgx-rgb/edh-rules-coach.git
cd edh-rules-coach
python -m pip install -e .
edh-coach recommend --state data/sample_state.json --generate-actions --top-k 5
```

运行测试：

```powershell
python -m unittest discover -s tests -v
```

在隔离环境中构建并验证可安装的 wheel：

```powershell
python -m pip wheel . --no-deps --wheel-dir dist
python scripts/smoke_test_wheel.py --wheel-dir dist --fixture data/sample_state.json
```

下载个人本地使用的卡牌数据：

```powershell
./scripts/download_card_db.ps1
```

大型卡牌数据、卡图、个人牌表、训练日志、模型文件和 Forge 文件都不会进入 Git 仓库。

## 项目边界

当前的 fallback 规则不是完整的万智牌综合规则引擎。需要权威合法动作时，应连接 Forge 等外部引擎，或者在输入 JSON 中提供 `legal_actions`。示例输入见 [data/sample_state.json](data/sample_state.json)。

在把局面发送给推荐器或外部规则引擎前，可以先验证 JSON：

```powershell
edh-coach validate-state --state data/sample_state.json
edh-coach validate-state --state data/sample_state.json --json
```

项目随包分发 Draft 2020-12 Schema：[src/mtg_ai/schemas/game-state.schema.json](src/mtg_ai/schemas/game-state.schema.json)。它允许外部引擎增加扩展字段，同时检查核心结构和已知字段类型。

## 参与维护

欢迎提交真实 Bug、规则边界案例、文档改进和测试。修改同时影响 fallback 与 Forge 路径时，应在两个路径中保持逻辑一致，并补充小型回归测试。提交前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和 [SECURITY.md](SECURITY.md)。

维护者发布流程见 [docs/publishing.md](docs/publishing.md)。

## 许可证

Copyright 2026 stnmftnkgx-rgb and contributors.

项目使用 GNU General Public License version 3 or later，详见 [LICENSE](LICENSE)。
