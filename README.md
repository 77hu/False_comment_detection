<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-3.8+-154F5B?style=for-the-badge&logo=python&logoColor=white)](https://www.nltk.org/)
[![Django](https://img.shields.io/badge/Django-5.2-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)

</div>

<br/>

<h1 align="center">🔍 虚假评论检测系统</h1>

<h3 align="center"><em>Random Forest 分类器 · NLP 文本预处理 · Django Web 推理服务</em></h3>

<br/>

---

## 📑 目录

- [✨ 项目亮点](#-项目亮点)
- [🏗️ 系统架构](#️-系统架构)
- [🧩 核心模块](#-核心模块)
- [🚀 快速开始](#-快速开始)
- [📁 项目结构](#-项目结构)
- [📊 评估指标](#-评估指标)

---

## ✨ 项目亮点

<table>
<tr>
<td width="50%">

### 🌲 Random Forest 集成学习

使用 **Random Forest** 算法进行虚假评论二分类（Fake / Real）。融合数值特征（评分）、类别特征（验证购买、产品类别）和文本特征（标题、评论内容），输出预测概率。

> *集成多棵决策树，抗过拟合，特征重要性可视化。*

</td>
<td width="50%">

### 📝 多级 NLP 预处理管线

**分词 → 去标点 → 去停用词 → 词形还原 → Bigram 生成**。使用 NLTK 进行完整的英文文本清洗与特征工程，将评论文本转化为机器学习可用特征。

> *WordNetLemmatizer + stopwords + bigram 组合，提升语义特征表达能力。*

</td>
</tr>
</table>

---

## 🏗️ 系统架构

```
用户输入评论数据
    │
    ▼
┌─────────────────────────────────────────┐
│  Django Web 层                           │
│  └── 表单提交 / 结果展示                  │
└──────────────────┬──────────────────────┘
                   ▼
┌─────────────────────────────────────────┐
│  NLP 预处理管线                          │
│  Tokenize → Clean → Lemmatize → Bigram  │
└──────────────────┬──────────────────────┘
                   ▼
┌─────────────────────────────────────────┐
│  Random Forest 推理引擎                  │
│  ├── 数值特征: RATING (1-5)              │
│  ├── 类别特征: VERIFIED_PURCHASE,        │
│  │             PRODUCT_CATEGORY          │
│  └── 文本特征: PRODUCT_TITLE,            │
│                REVIEW_TITLE,             │
│                REVIEW_TEXT               │
└──────────────────┬──────────────────────┘
                   ▼
┌─────────────────────────────────────────┐
│  结果输出                                │
│  {预测标签: fake/real, 概率: [x, y]}     │
└─────────────────────────────────────────┘
```

---

## 🧩 核心模块

### 文本预处理 (`preProcess`)

| 步骤 | 操作 | 工具 |
|------|------|------|
| Tokenize | 分词 + 小写化 | `word_tokenize` |
| Clean | 去标点 + 过滤单字符 + 去停用词 | `string.punctuation`, NLTK stopwords |
| Lemmatize | 词形还原 (过去式→原型, 复数→单数) | `WordNetLemmatizer` |
| Bigram | 相邻词组组合增强语义 | `nltk.bigrams` |

### 特征合并 (`combine_text_columns`)

```python
combined = PRODUCT_TITLE + " " + REVIEW_TITLE + " " + REVIEW_TEXT
```

将产品的标题、评论标题和评论内容拼接为统一文本，供 NLP 管线统一处理。

### 模型推理

| 方法 | 说明 |
|---|---|
| `predict()` | 输出二分类标签 (fake / real) |
| `predict_proba()` | 输出各类别概率分布 |

---

## 🚀 快速开始

### 环境要求

| 依赖 | 版本要求 |
|---|---|
| Python | ≥ 3.10 |
| Django | ≥ 5.0 |
| NLTK | ≥ 3.8 |

### 安装

```bash
# 1. 克隆仓库
git clone https://github.com/77hu/False_comment_detection.git
cd False_comment_detection

# 2. 安装依赖
pip install pandas scikit-learn nltk joblib django

# 3. 下载 NLTK 数据
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

# 4. 启动 Django 服务
python manage.py runserver
```

---

## 📁 项目结构

```
📦 False_comment_detection/
├── 📓 fake_model.ipynb                 # 模型训练 + 推理 Demo
├── 📊 fake_review_rf_model.pkl         # 训练好的 Random Forest 模型
├── 📄 clear_data.csv                   # 标注数据集 (~1400条)
├── 🌐 fake_review_dynamic.html         # 动态可视化页面
└── 📘 README.md                        # 本文档
```

---

## 📊 评估指标

| 指标 | 说明 |
|---|---|
| 准确率 (Accuracy) | 整体分类正确率 |
| 精确率 (Precision) | Fake 类预测的准确性 |
| 召回率 (Recall) | Fake 类样本的覆盖率 |
| F1-Score | 精确率与召回率的调和平均 |
| 概率输出 | predict_proba 提供置信度参考 |

---

## 📄 License

本项目仅供学习和研究使用。
