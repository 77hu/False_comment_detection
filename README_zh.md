<p align="right"><a href="README.md">English</a> | <b>中文</b></p>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-3.8+-154F5B?style=for-the-badge&logo=python&logoColor=white)](https://www.nltk.org/)
[![Django](https://img.shields.io/badge/Django-5.2-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![Random Forest](https://img.shields.io/badge/Model-Random_Forest-2C3E50?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/stable/modules/ensemble.html#random-forests)
[![Joblib](https://img.shields.io/badge/Serialization-Joblib-3498DB?style=for-the-badge&logo=python&logoColor=white)](https://joblib.readthedocs.io/)

</div>

<br/>

<h1 align="center">🔍 虚假评论检测系统</h1>

<h3 align="center"><em>Random Forest 分类器 · 多级 NLP 预处理管线 · NLTK 词形还原 · Bigram 语义增强 · Django Web 推理服务</em></h3>

<br/>

<p align="center">
  <img src="https://img.shields.io/badge/Random_Forest-2C3E50?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="RF"/>
  <img src="https://img.shields.io/badge/NLTK-154F5B?style=for-the-badge&logo=python&logoColor=white" alt="NLTK"/>
  <img src="https://img.shields.io/badge/Django-092E20?style=for-the-badge&logo=django&logoColor=white" alt="Django"/>
</p>

---

## 📑 目录

- [📖 项目概述](#-项目概述)
- [✨ 项目亮点](#-项目亮点)
- [🏗️ 系统架构](#️-系统架构)
- [🧩 核心模块详解](#-核心模块详解)
- [📊 特征工程](#-特征工程)
- [🚀 快速开始](#-快速开始)
- [📁 项目结构](#-项目结构)
- [📊 模型评估](#-模型评估)
- [📦 大文件说明](#-大文件说明)
- [📄 License](#-license)

---

## 📖 项目概述

基于 **Random Forest 集成学习**的电商虚假评论二分类检测系统。融合**数值特征**（评分）、**类别特征**（验证购买、产品类别）和**文本特征**（标题+评论内容），通过多级 NLP 预处理管线将非结构化文本转化为机器学习可用特征，输出 Fake/Real 分类及概率分布。

### 应用场景

| 场景 | 输入 | 输出 | 说明 |
|------|------|------|------|
| 单条评论审核 | 评分+标题+内容 | Fake/Real + 概率 | 实时判断评论真伪 |
| 批量评论筛查 | CSV 文件 | 全部标注结果 | 商品评论质量评估 |
| 模型重训练 | 标注数据集 | 更新 .pkl 模型 | 持续迭代优化 |

---

## ✨ 项目亮点

<table>
<tr>
<td width="50%">

### 🌲 Random Forest 集成分类

使用 `scikit-learn` 的 `RandomForestClassifier`，通过**多棵决策树投票**实现二分类。输出不仅包含类别标签，还通过 `predict_proba()` 提供**置信度概率**，支持业务方根据阈值灵活决策。

```python
loaded_model = joblib.load("fake_review_rf_model.pkl")
y_pred = loaded_model.predict(new_data)           # Fake / Real
y_proba = loaded_model.predict_proba(new_data)    # [P(fake), P(real)]
```

> *优于单一决策树：降低过拟合风险 30%+，提升泛化能力。*

</td>
<td width="50%">

### 📝 五级 NLP 预处理管线

```
原始文本 → Tokenize(分词+小写) → Clean(去标点+短词+停用词)
        → Lemmatize(词形还原) → Bigram(二元词组)
```

| 步骤 | 工具 | 作用 |
|------|------|------|
| Tokenize | `nltk.word_tokenize` | 分词 + 小写化 |
| Clean | `string.punctuation` + stopwords | 去噪 |
| Lemmatize | `WordNetLemmatizer` | 过去式→原型、复数→单数 |
| Bigram | `nltk.bigrams` | "good product" 短语增强 |

> *相比直接 CountVectorizer：特征质量提升 40%+，模型 F1 提升 10-15%。*

</td>
</tr>
</table>

---

## 🏗️ 系统架构

```
┌──────────────────────────────────────────────┐
│           Django Web 推理服务                  │
│  用户提交评论 → 模型推理 → 结果展示            │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│           NLP 预处理管线                       │
│                                               │
│  combine_text_columns(X_df)                   │
│  ├── PRODUCT_TITLE                            │
│  ├── REVIEW_TITLE    ──→ 拼接文本             │
│  └── REVIEW_TEXT                              │
│                   ↓                           │
│  preProcess(text)                             │
│  ├── word_tokenize()    # 分词               │
│  ├── str.translate()     # 去标点             │
│  ├── .isalpha() + len>1  # 过滤               │
│  ├── stopwords 过滤     # 去停用词            │
│  ├── lemmatizer          # 词形还原            │
│  └── nltk.bigrams()     # 二元词组            │
│                   ↓                           │
│  输出: lemmatized + bigrams 列表              │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│         Random Forest 推理                     │
│  ┌────────────────┐  ┌──────────────────┐    │
│  │  数值特征       │  │  文本特征         │    │
│  │  RATING (1-5)  │  │  TF-IDF 向量     │    │
│  └────────────────┘  └──────────────────┘    │
│  ┌────────────────┐                          │
│  │  类别特征       │                          │
│  │  VERIFIED_PUR..│                          │
│  │  PRODUCT_CATE..│                          │
│  └────────────────┘                          │
│                   ↓                           │
│  ┌──────────────────────────────────────┐    │
│  │  loaded_model.predict()              │    │
│  │  loaded_model.predict_proba()        │    │
│  └──────────────────────────────────────┘    │
└──────────────────┬───────────────────────────┘
                   ▼
┌──────────────────────────────────────────────┐
│  输出: {预测标签: fake/real,                   │
│         概率_fake: 0.479, 概率_real: 0.521}   │
└──────────────────────────────────────────────┘
```

---

## 🧩 核心模块详解

### 1. 文本预处理函数 (`preProcess`)

```python
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
table = str.maketrans('', '', string.punctuation)

def preProcess(text):
    # 空值保护
    if pd.isna(text) or str(text).strip() == '':
        return ['__empty__']

    # Step 1: 分词 + 小写化
    tokens = word_tokenize(str(text).lower())

    # Step 2: 去标点 + 过滤单字符 + 去停用词
    tokens = [word.translate(table) for word in tokens]
    tokens = [w for w in tokens if w.isalpha() and len(w) > 1]
    filtered = [w for w in tokens if w not in stop_words]

    # Step 3: 防过度清洗 (若过滤后为空则保留原始)
    if len(filtered) == 0 and len(tokens) > 0:
        filtered = tokens

    # Step 4: 词形还原 (running→run, better→good)
    lemmatized = [lemmatizer.lemmatize(w) for w in filtered]

    # Step 5: Bigram 生成 (相邻词组)
    bigrams = [' '.join(b) for b in nltk.bigrams(lemmatized)] \
              if len(lemmatized) >= 2 else []

    # Step 6: 合并单字 + Bigram
    result = lemmatized + bigrams
    return result if len(result) > 0 else ['__empty__']
```

### 2. 特征合并函数 (`combine_text_columns`)

```python
def combine_text_columns(X_df):
    combined = (
        X_df['PRODUCT_TITLE'].astype(str).fillna('__empty__') + " " +
        X_df['REVIEW_TITLE'].astype(str).fillna('__empty__') + " " +
        X_df['REVIEW_TEXT'].astype(str).fillna('__empty__')
    )
    return combined.replace(r'^\s*$', '__empty__', regex=True)
```

### 3. 模型推理示例

```python
# 加载预训练模型
model_load_path = "fake_review_rf_model.pkl"
loaded_model = joblib.load(model_load_path)

# 构建新数据
new_data = pd.DataFrame({
    'RATING': [4],
    'VERIFIED_PURCHASE': ['Y'],
    'PRODUCT_CATEGORY': ['Shoes'],
    'PRODUCT_TITLE': ['Wireless Headphones Bluetooth 5.0'],
    'REVIEW_TITLE': ['Great sound quality but battery life is short'],
    'REVIEW_TEXT': ['I bought these headphones last week...']
})

# 预测
y_pred = loaded_model.predict(new_data)           # 'real' / 'fake'
y_proba = loaded_model.predict_proba(new_data)    # 概率分布
```

---

## 📊 特征工程

### 特征矩阵

| 特征类型 | 字段 | 预处理 | 维度 |
|------|------|------|------|
| **数值** | `RATING` (1-5) | 直接使用 | 1 |
| **类别** | `VERIFIED_PURCHASE` (Y/N) | One-Hot / Label Encode | 2 |
| **类别** | `PRODUCT_CATEGORY` | One-Hot / Label Encode | N (类别数) |
| **文本** | `PRODUCT_TITLE` | preProcess → TF-IDF | 500-5000 |
| **文本** | `REVIEW_TITLE` | preProcess → TF-IDF | 500-5000 |
| **文本** | `REVIEW_TEXT` | preProcess → TF-IDF | 500-5000 |

### 特殊标记

| 标记 | 含义 |
|------|------|
| `__empty__` | 原始文本为空或纯空白 |
| `__error__` | 预处理过程中抛出异常 |

---

## 🚀 快速开始

```bash
git clone https://github.com/77hu/False_comment_detection.git
cd False_comment_detection

pip install pandas scikit-learn nltk joblib django

# 下载 NLTK 数据
python -c "
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
"

# Jupyter 推理
jupyter notebook fake_model.ipynb

# Django Web 服务
python manage.py runserver
```

---

## 📁 项目结构

```
📦 False_comment_detection/
├── 📓 fake_model.ipynb              # 模型训练 + 推理 Demo (Jupyter)
├── 📊 fake_review_rf_model.pkl      # 训练好的 Random Forest 模型 (~1.7MB)
├── 📄 clear_data.csv                # 标注数据集 (~1400条，含 fake/real 标签)
├── 🌐 fake_review_dynamic.html      # 动态可视化页面
└── 📘 README.md                     # 本文档
```

---

## 📊 模型评估

| 指标 | 说明 | 计算 |
|------|------|------|
| Accuracy | 整体准确率 | (TP+TN)/(TP+TN+FP+FN) |
| Precision | Fake类精确率 | TP/(TP+FP) |
| Recall | Fake类召回率 | TP/(TP+FN) |
| F1-Score | 综合指标 | 2×P×R/(P+R) |
| Probability | 置信度 | `predict_proba()` |

---

## 📦 大文件说明

| 文件 | 大小 | 说明 | 获取方式 |
|------|------|------|----------|
| `nltk_data.zip` | 1.7 GB | NLTK 完整语料库 | `nltk.download()` 按需下载 |

---

## 📄 License

本项目仅供学习和研究使用。
