# ML Lab — 现代机器学习渐进实战仓库

面向 **游戏 / 图形引擎开发背景** 的机器学习入门与前沿进阶仓库：以 ML 底层认知为主角，结合图形学/物理引擎直觉，用最基础的 **收益率、波动率与组合权重** 作为真实世界数据案例。

> 完整 6 模块路线图请阅读 **[CURRICULUM.md](./CURRICULUM.md)**（纯文本外框表，在 VS Code 与 Obsidian 中原生清晰显示）。

---

## 仓库目录结构

```text
D:\ML\
├── README.md                                        # 快速开始与进度打卡
├── CURRICULUM.md                                    # 完整课程蓝图与路线图
├── pyproject.toml                                   # 依赖配置与 pytest 选项
├── scripts/
│   └── verify_env.py                                # 一键检查环境与 GPU
├── mllab/
│   └── data.py                                      # 极简 ETF 价格/收益/波动加载器（支持离线兜底）
├── tests/
│   └── test_mllab.py                                # 数据工具单元测试
└── modules/
    ├── 00_ml_first_principles/                      # [已开放] ML 第一课：拟合、损失、梯度下降与过拟合
    ├── 01_linear_classification_and_regularization/ # [待解锁] 回归、正则化与逻辑回归分类
    ├── 02_trees_and_gbdt/                           # [待解锁] 决策树、随机森林与 LightGBM
    ├── 03_deep_learning_and_pytorch/                # [待解锁] 反向传播、PyTorch 与 1D-CNN (RTX 5080)
    ├── 04_attention_and_transformers/               # [待解锁] Self-Attention 与手写 Transformer
    └── 05_rl_and_frontier_ai/                       # [待解锁] 游戏视角入门 RL、动态组合与基础模型前沿
```

---

## 快速开始（多设备通用）

### 1. 激活虚拟环境

**Windows (PowerShell)**：
```powershell
# 首次在新设备拉取时创建并安装：
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .

# 已有 .venv 直接激活：
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**：
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. 环境自检 & 开始 Module 0

```powershell
python scripts/verify_env.py
pytest tests/test_mllab.py
```

随后按顺序打开：
- 讲义：[modules/00_ml_first_principles/README.md](./modules/00_ml_first_principles/README.md)
- 实验：[modules/00_ml_first_principles/lesson.ipynb](./modules/00_ml_first_principles/lesson.ipynb)（VS Code 右上角选择 `Quant ML Lab (.venv)` 内核）
- 练习：[modules/00_ml_first_principles/exercises.py](./modules/00_ml_first_principles/exercises.py)

写完练习后运行验收：
```powershell
pytest modules/00_ml_first_principles/test_exercises.py
```

---

## 学习进度打卡

- [ ] **Environment**：环境自检与 `tests/test_mllab.py` 通过
- [ ] **Module 0**：`00_ml_first_principles` — 看懂损失曲面、20 行手写梯度下降、理解过拟合
- [ ] **Module 1**：`01_linear_classification_and_regularization` — *待解锁*
- [ ] **Module 2**：`02_trees_and_gbdt` — *待解锁*
- [ ] **Module 3**：`03_deep_learning_and_pytorch` — *待解锁*
- [ ] **Module 4**：`04_attention_and_transformers` — *待解锁*
- [ ] **Module 5**：`05_rl_and_frontier_ai` — *待解锁*
