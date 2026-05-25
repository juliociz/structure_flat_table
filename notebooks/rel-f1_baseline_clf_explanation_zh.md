# `rel-f1_baseline_clf.ipynb` 中文详解

本文件逐节解释 [rel-f1_baseline_clf.ipynb](rel-f1_baseline_clf.ipynb) 的设计与实现。该 notebook 在 RelBench 的 `rel-f1` 数据集上为 **`driver-dnf` 二分类任务** 构造了一个 *"扁平表 + 树模型"* 的基线（baseline），用以与后续将要实现的 **关系深度学习 (RDL / GNN)** 方法对照。

---

## 1. 项目背景

- **大问题**：现实世界的数据通常分布在多张通过主外键互相关联的表中（典型的关系数据库），而不是一张扁平的特征矩阵。把它强行展开为一张大表会带来 *信息损失* 与 *泄漏风险*；近年的 **Relational Deep Learning (RDL)** 把数据库视为 *异构时序图*，用 GNN 直接在图上学习。
- **研究问题**：显式建模"关系结构"，相比经典扁平表方法（XGBoost / LightGBM），是否能在标准基准上稳定提升？提升多少？
- **基准**：[RelBench](https://relbench.stanford.edu/) — 提供了若干关系数据库 + 任务定义 + 评测协议。
- **本 notebook 的角色**：在 RelBench 的 `rel-f1`（F1 一级方程式数据）上跑通一个**扁平表基线**，给后面更复杂的 GNN 留一条"必须超越"的下限。

---

## 2. 数据与任务

### 2.1 `rel-f1` 数据库（9 张表）

| 表 | 行数 | 含义 |
| --- | --- | --- |
| `races` | 820 | 每场比赛的元信息（赛道、日期、年份…） |
| `drivers` | 857 | 车手主表（生日、国籍…） |
| `constructors` | 211 | 车队主表 |
| `results` | 20,323 | 每场比赛每位车手的成绩（grid、position、points、statusId…） |
| `qualifying` | 4,082 | 排位赛结果 |
| `standings` / `constructor_standings` / `constructor_results` / `circuits` | … | 积分榜、车队结果、赛道等 |

关键时间点：
- `val_timestamp = 2005-01-01`：训练集仅包含早于该时间点的行
- `test_timestamp = 2010-01-01`：训练 + 验证 集仅包含早于该时间点的行

### 2.2 任务 `driver-dnf`

- **任务类**：`DriverDNFTask`（二分类）
- **每行样本**：`(driverId, date, did_not_finish)`
  - `did_not_finish=1` 表示该车手在 *未来 30 天* 至少有一次"未完赛 (DNF)"
- **预测窗口**：`task.timedelta = 30 days`
- **官方指标**：`average_precision`, `accuracy`, `f1`, `roc_auc`（其中 ROC-AUC 是常用的主指标）
- **样本量**：训练 11,411 / 验证 566 / 测试 702
- **正样本比例非常高**：train ≈ 0.880，val ≈ 0.779，test ≈ 0.705 — 早期 F1 赛事的可靠性远低于今天，所以 DNF 是常态

> 任务表只有 3 列；我们要做的全部工作就是基于 `(driverId, date)` **去关联回数据库** 并造出有意义的特征。

---

## 3. Notebook 流水线总览

```text
get_dataset("rel-f1")          ──► 9 张关系表
        │
get_task("rel-f1","driver-dnf")──► train / val / test 三张 (driverId, date, label)
        │
[Section 4] 在 results / qualifying 上按车手做"截至此刻"的累积 & 滚动统计
        │  （得到 results_feat、qualifying_feat 两张"特征字典"表）
        │
[Section 5] 对每条任务行做 backward merge_asof，把最新的过往统计接到样本上
        │  + 接 drivers 静态特征 + 派生日历特征
        │
[Section 6] LightGBM 二分类训练，验证集 early stopping
        │
[Section 7] sklearn 指标 + RelBench 官方 task.evaluate()
        │
[Section 8] 特征重要性
        │
[Section 9] 落盘 test 预测 CSV，准备提交
```

---

## 4. 各章节详解

### 4.1 `## 0. Setup` — 环境

```python
# %pip install -q 'relbench[full]' lightgbm scikit-learn pandas numpy pyarrow
```

- 用 `%pip`（Jupyter 魔法命令）而不是裸 `pip`，因为后者在 **zsh** 下会被解释为 glob，`relbench[full]` 会触发 `zsh: no matches found`。`%pip` 走 Python 解释器，与 shell 解耦。
- 默认注释掉，避免每次重跑都触发安装。

```python
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, accuracy_score
from relbench.datasets import get_dataset
from relbench.tasks   import get_task
SEED = 42; np.random.seed(SEED)
```

### 4.2 `## 1. Load DB` — 加载关系数据库

```python
dataset = get_dataset("rel-f1", download=True)
db      = dataset.get_db()
```

- 首次调用时 RelBench 会下载 `rel-f1` 并缓存在 `~/Library/Caches/relbench/rel-f1/`。
- `db.table_dict` 是 `Dict[str, Table]`，每个 `Table` 包含一个 `df`（DataFrame）和列名元数据。

### 4.3 `## 2. Inspect schema` — 浏览表结构

只是把 `races / drivers / results / qualifying / constructors` 的前 3 行和 dtypes 打印出来 — 是探查阶段，**不影响管线**。要注意：
- `driverId`、`raceId` 等 ID 列的 dtype 是 pandas 的 **`Int64`**（可空整数），而 task 表给的是普通的 `int64`；后面 `merge_asof` 会因为这两种 dtype 不兼容而报错，需要显式 cast。
- `results.statusId` 是普通 `int64`，约定中 **`statusId == 1` 表示完赛**，其它（事故、机械故障、被套圈等）都视作 DNF。

### 4.4 `## 3. Load task` — 加载任务

```python
task        = get_task("rel-f1", "driver-dnf", download=True)
train_table = task.get_table("train").df.copy()
val_table   = task.get_table("val").df.copy()
test_table  = task.get_table("test", mask_input_cols=False).df.copy()
```

- `task.get_table("test", mask_input_cols=False)`：默认情况下 RelBench 会把测试集的标签掩码起来（保证提交协议公平），我们这里取 `False` 是为了 *本地内部评估* —— 如果你要提交到官方榜单，要按默认行为只保留 `(driverId, date)`。
- `task.time_col / entity_col / target_col` 让代码不耦合具体列名，便于换任务复用。

### 4.5 `## 4. Leak-safe features` — **关键章节：构造无泄漏特征**

这是 baseline 真正干活的地方。核心约束：

> 对于时间戳为 `t` 的样本，**只能使用严格早于 `t`** 的信息。

#### 4.5.1 在 `results` 上构造"截至此刻"特征

```python
results["race_date"] = results["raceId"].map(race_date_map)
results["is_dnf"]    = (results["statusId"] != 1).astype(int)
results["is_win"]    = (results["position_num"] == 1).astype(int)
results["is_podium"] = (results["position_num"] <= 3).astype(int)
```

- F1 原始数据里很多列会出现字面量 `'\N'`（MySQL dump 留下的痕迹）。`_num()` 用 `pd.to_numeric(..., errors="coerce")` 把这些值变成 `NaN`，避免后续计算炸掉。
- `is_dnf` 是一个 *简化的启发式*：只要 `statusId != 1` 就算 DNF。这与官方标签构造方式一致；如果想更细可以把"+1 lap"、"+2 laps"这种"虽然没完赛但跑完了大部分"的情况分离出来。

随后按 `(driverId, race_date)` 排序，按车手分组，**累积统计** + **滚动窗口统计**：

```python
g = results.groupby("driverId", sort=False)
results["career_races"]   = g.cumcount() + 1
results["career_wins"]    = g["is_win"].cumsum()
results["career_dnfs"]    = g["is_dnf"].cumsum()
results["career_dnf_rate"] = results["career_dnfs"] / results["career_races"]
# ...
for w in [3, 5, 10]:
    results[f"last{w}_dnf_rate"] = g["is_dnf"].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    # ...
```

这里有个**容易犯错的点**：在分组内做累积量是"含当前行"的（`cumcount()+1` 这一行就计入），看起来似乎泄漏。但因为 5.x 节的 `merge_asof` 用 `direction="backward"` + `allow_exact_matches=False`，最终接到任务行 `t` 上的，是 *最新一条严格早于 `t`* 的 results 行的累积值 — 那对那条 *过去的* 比赛而言，"包含自己"是正确的统计口径。**`allow_exact_matches=False` 是这个设计的命脉**。

最后把这些特征列收集成 `results_feat`（20,323 行 × 33 列），按 `race_date` 排序，留作下一步 asof 接表用。

#### 4.5.2 在 `qualifying` 上同样构造历史聚合

更轻一点，只算了排位赛位置的累积均值、`last3 / last5` 滚动均值、`pole_rate` 等。得到 `qualifying_feat`。

### 4.6 `## 5. Build feature matrices` — **关键章节：时间安全地接表**

这是把"过去统计"接回每条任务样本的步骤。

```python
def build_features(task_df):
    df = task_df.reset_index(drop=True).copy()
    df["_orig_idx"] = np.arange(len(df))          # 记住原始行序
    df["driverId"]  = df["driverId"].astype("int64")
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    df = pd.merge_asof(
        df, results_feat,
        left_on=TIME_COL, right_on="race_date",
        by="driverId",
        direction="backward",                     # 只能从过去往现在看
        allow_exact_matches=False,                # 同日的比赛也不能用
    )
    # ... 同样的方式接 qualifying_feat
    # ... 接 drivers 静态信息 (dob, nationality, age_years)
    # ... 派生日历特征 (ts_year, ts_month)

    # 恢复原始行序，让预测向量与 task.get_table(...) 行对齐
    df = df.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return df
```

下面三件事尤其关键：

1. **`pd.merge_asof(direction="backward", allow_exact_matches=False)`**
   - "backward" + 不允许等值匹配 = "找最新的、*严格* 早于 `TIME_COL` 的那一行"
   - `by="driverId"` 等价于 "按车手分组，组内做 asof 接表"
   - 这是 *向量化* 的写法；如果用 Python 循环对每行扫一遍历史，会慢成百上千倍。

2. **dtype 标准化**：`results_feat / qualifying_feat / DRIVER_STATIC` 里的 `driverId` 来自 RelBench 原始表，是 `Int64`（可空）；而 `task_df` 里的是 `int64`。直接 asof 会抛 `MergeError: incompatible merge keys [0] dtype('int64') and Int64Dtype()`。所以提前统一成 `"int64"`。

3. **保持行序**（这一段是我们在第一次跑的时候踩到的坑）：
   - `merge_asof` 要求左侧已按时间排好序，所以必须排序。
   - 但 `task.evaluate(predictions, task.get_table("val"))` 是 **行对行** 比对的：预测向量必须和 `task.get_table("val")` *原始返回顺序* 一致。
   - 解决方案：在排序前打上 `_orig_idx`，做完所有 merge 后再按 `_orig_idx` 排回来。
   - 如果忽略这一步，**内部 sklearn 的 AUC 看起来正常（≈0.80）**，但 `task.evaluate` 会给出 `roc_auc ≈ 0.50`（基本是随机），因为预测排在了错的行上。代码里的 `assert (train_feat[ENTITY_COL].values == train_table[ENTITY_COL].values).all()` 就是用来防住这种回归的。

最终每个 split 得到 **46 列**（3 列原始 + 33 列 results 聚合 + 1 列日期差 + 6 列 qualifying 聚合 + 3 列 driver 静态 + 2 列日历）。

### 4.7 `## 6. Train LightGBM` — 训练

```python
DROP_COLS = [TIME_COL, ENTITY_COL, TARGET_COL, "results_last_race_date"]
CAT_COLS  = ["nationality", "last_constructor"]
```

- 从特征矩阵里剔除时间戳、实体 ID、标签和辅助日期；剩 **42 列特征**。
- LightGBM 原生支持分类特征 — 把 `nationality` 与 `last_constructor`（每条样本里"最近一次比赛所属车队"）声明为 `category` dtype 即可。
- **要小心**：训练集决定了类别取值表，验证 / 测试要 `cat.set_categories(train.cat.categories)`，否则会有"未见类别"问题。

参数：

```python
params = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.05,
    num_leaves=63,
    feature_fraction=0.9,
    bagging_fraction=0.9, bagging_freq=5,
    min_data_in_leaf=20,
    lambda_l2=1.0,
    seed=SEED,
)
model = lgb.train(params, train_ds, num_boost_round=2000,
                  valid_sets=[train_ds, val_ds],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
```

- 用验证集做 **early stopping** — 实际只跑了 **6 轮就达到最佳**，说明信号其实很强、信噪比高。
- `lambda_l2=1.0` 和 `feature_fraction=0.9` 做了温和的正则。

### 4.8 `## 7. Evaluate` — 双路评估

1. **内部指标**（用 `mask_input_cols=False` 拿到的真标签 + sklearn 计算）
2. **官方指标**（`task.evaluate(p_val, task.get_table("val"))`）

实际运行结果：

| 集合 | AUC | AP | LogLoss | Acc@0.5 |
| --- | --- | --- | --- | --- |
| train | 0.8871 | 0.9800 | 0.317 | 0.880 |
| val   | **0.7980** | 0.9255 | 0.494 | 0.779 |
| test  | 0.6847 | 0.8104 | 0.658 | 0.705 |

RelBench `task.evaluate()` 在验证集上：

```python
{'average_precision': 0.9255, 'accuracy': 0.7792, 'f1': 0.8759, 'roc_auc': 0.7980}
```

— 和我们内部的指标完全吻合，**这是行序修复后的 sanity check**。

测试集 `task.evaluate(...)` 报错 `KeyError: 'did_not_finish'`，**这是预期行为**：RelBench 的 `get_table("test")` 默认会掩码标签，本地拿不到 ground truth；预测落盘后要上传到 RelBench 官方系统去评分。

> ⚠️ **train → test 的 AUC 落差很大**（0.887 → 0.685）。一方面是模型在 train 上过拟合（虽然 val 只有 0.798），更重要的原因是 **分布漂移**：val 切到 2005，test 切到 2010 —— 2000 年代中后期车辆可靠性显著提高、车队结构变化大，正样本率从 0.88 跌到 0.70。这是 `rel-f1` 数据集人尽皆知的难点，GNN 也面临同样的挑战。

### 4.9 `## 8. Feature importance` — 特征重要性

按 `gain`（信息增益累计）排序的前几名：

| Rank | Feature | Gain |
| --- | --- | --- |
| 1 | `last10_dnf_rate` | 3283 |
| 2 | `last10_points_sum` | 1285 |
| 3 | `last5_dnf_rate` | 886 |
| 4 | `last_constructor` | 857 |
| 5 | `last5_points_sum` | 508 |
| 6 | `last5_avg_grid` | 487 |
| 7 | `days_since_last_race` | 452 |
| 8 | `ts_month` | 267 |

完全符合直觉：**最近 10 场的 DNF 率**和**累计积分**最能预测下一次会不会 DNF；车队 (`last_constructor`) 是第二档信号（车队水平直接决定可靠性）；`days_since_last_race` 反映"是否新人/复出"。

### 4.10 `## 9. Save predictions` — 落盘

```python
out = test_feat[[ENTITY_COL, TIME_COL]].copy()
out["prediction"] = p_test
out.to_csv("rel-f1_driver-dnf_lgbm_baseline.csv", index=False)
```

702 行三列 (`driverId, date, prediction`)，与 `task.get_table("test")` 同顺序，可以直接作为提交文件用。

### 4.11 `## 10. Next steps` — 待办

按 notebook 自己列的：

- **更多表**：pit stops、lap times、sprint races、车队级 rolling 统计。
- **赛道维度**：下一场比赛在哪个赛道？该车手在那条赛道的历史 DNF 率？
- **车手 × 车队交互**：该 (driver, constructor) 组合的累计 DNF 率。
- **超参搜索**：用 Optuna 在 `num_leaves / min_data_in_leaf / lambda_l2 / learning_rate` 上做搜索。
- **XGBoost 对照** 或 **CV stacking** 提升稳定性。
- 之后再实现 RDL（GNN）方案，与本基线对比（项目里程碑 M4）。

---

## 5. 这套基线为什么"扁平"

很多人会问：你已经把 `results / qualifying / drivers / constructors` 全用上了，为什么还叫 **"扁平表"** 基线？

答案是：**所有跨表信息都被人手压成"一行一个标量"**。比如 `last_constructor` 只保留了"最近一场的 constructor ID"这一个 int，丢掉了"过去 N 场分别在什么车队"这种序列结构；`career_dnf_rate` 是一个均值，丢掉了 DNF 的 *时间分布*。换言之，*关系结构* 被聚合算子吃掉了。

而 RDL/GNN 的做法是：

- 把数据库视作 **异构时序图**（节点 = 实体，边 = 主外键关系，时间戳挂在边/节点上）。
- 在图上做消息传递，让模型自己学习"过去 N 场看哪些维度"。
- 不再需要手工写 `last5_avg_grid` 这种特征 — 这是图卷积自动发现的特征。

本 baseline 的存在意义就在于：给 GNN 一个**强而公平的下限**（用同样的数据、同样的评测协议）。如果 GNN 跑不过手工特征 + LightGBM，那说明要么实现有问题，要么数据/任务对图结构不敏感。

---

## 6. 复现实验

```bash
# 进入项目根目录
cd /Users/owen/beyond-flat-tables

# 安装依赖（注意：zsh 下必须给 relbench[full] 加引号）
pip install -q 'relbench[full]' lightgbm scikit-learn pandas numpy pyarrow

# 用 nbconvert 端到端跑一遍并把结果写回
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 \
    notebooks/rel-f1_baseline_clf.ipynb
```

跑完会在 `notebooks/` 目录下得到：

- `rel-f1_baseline_clf.ipynb`（带输出）
- `rel-f1_driver-dnf_lgbm_baseline.csv`（702 行预测）

第一次运行时 RelBench 会下载 ~几十 MB 的数据缓存到 `~/Library/Caches/relbench/`，之后都是秒级加载。
