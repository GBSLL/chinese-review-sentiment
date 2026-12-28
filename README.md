# 基于字符级 TF–IDF 的中文商品评论情感分类

《智能信息处理》课程实验。对中文评论做正负面二分类，比较字符级 TF–IDF 配合多项式朴素贝叶斯、线性 SVM 和单隐层 MLP 的表现。另比较线性 SVM 使用单字与单字加双字特征的效果。

## 数据准备

从发布页下载 ZIP，将其中的 `online_shopping_10_cats.csv` 解压到项目的 `data/` 目录。CSV 包含 `cat`（品类）、`label`（0 为负面，1 为正面）和 `review`（评论）。数据源未明确给出再分发许可，仓库仅提供来源链接和复现步骤。 [固定版本下载](https://github.com/SophonPlus/ChineseNlpCorpus/blob/9afa1292465c1247184073cf151adc583699d1d6/datasets/online_shopping_10_cats/online_shopping_10_cats.zip)

CSV 的 SHA-256 为 `f6c5b724122d8547b700ac4524898eb7e28abbee63f798e95a8faa408829afdb`。脚本清理空文本、重复文本及同文异标记录后，使用种子 `42` 分层抽取 6,000 条，划分为训练 4,200 条、验证 900 条、测试 900 条。词表与 IDF 只在训练集拟合，超参数以验证集宏平均 F1 选择。

## 复现实验

实测环境为 Windows 11、Python 3.14.6、scikit-learn 1.10.0。进入仓库根目录后，在 PowerShell 执行：

```powershell
py -3.14 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
& '.\.venv\Scripts\python.exe' .\run_baseline.py
& '.\.venv\Scripts\python.exe' .\run_experiments.py --output results/reproduction
```

`run_baseline.py` 生成固定划分行号和朴素贝叶斯验证结果。`run_experiments.py` 生成完整参数与指标（`experiment.json`）、逐条测试预测（`test_predictions.csv`）及三张 PNG 图（指标、混淆矩阵、CPU 耗时）。耗时随设备和负载而变化。

## 本人复跑结果

| 模型 | 测试宏平均 F1 | 负面召回率 |
|---|---:|---:|
| 多项式朴素贝叶斯，单字＋双字 | 0.8944 | 89.89% |
| 线性 SVM，单字＋双字 | 0.9122 | 90.56% |
| 单隐层 MLP，单字＋双字 | 0.9000 | 89.21% |
| 线性 SVM，仅单字 | 0.8833 | 86.74% |

结果基于同一语料的 900 条留出测试评论。
