# %%
import pickle

# %%
import numbasom
from numbasom import SOM
import numpy as np
import random
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
import textwrap
import nltk
from nltk.tokenize import word_tokenize
from collections import defaultdict

# %%
from gensim.models import Word2Vec
import numpy as np

def train_word2vec(sentences, vector_size=50, window=5, min_count=1, workers=4):
    """
    训练 Word2Vec 并返回词汇列表和词向量矩阵。

    参数：
    - sentences: list of list, 句子列表，每个句子是一个单词列表
    - vector_size: int, 词向量的维度（默认 50）
    - window: int, 词窗口大小（默认 5）
    - min_count: int, 词频最小值（默认 1）
    - workers: int, 线程数（默认 4）

    返回：
    - word2vec_model: 训练好的 Word2Vec 模型
    - unique_words: list, 训练出的词汇列表
    - X_word2vec: np.ndarray, 词向量矩阵 (词数, vector_size)
    """
    # **训练 Word2Vec 模型**
    word2vec_model = Word2Vec(sentences, vector_size=vector_size, window=window, min_count=min_count, workers=workers)
    
    # **获取所有单词及其词向量**
    unique_words = list(word2vec_model.wv.index_to_key)
    X_word2vec = np.array([word2vec_model.wv[word] for word in unique_words])

    # **打印词向量信息**
    print(f"🔹 Word2Vec 训练完成！词向量维度: {X_word2vec.shape}")  # (词数, 50)
    print(f"🔹 词向量最小值: {X_word2vec.min():.6f}, 最大值: {X_word2vec.max():.6f}")

    return word2vec_model, unique_words, X_word2vec



# %%
def save_word2vec_pickle(model, unique_words, X_word2vec, file_path="word2vec_model.pkl"):
    """
    保存 Word2Vec 模型及其词汇和词向量至 pickle 文件。

    参数：
    - model: 训练好的 Word2Vec 模型
    - unique_words: 词汇列表
    - X_word2vec: 词向量矩阵
    - file_path: str, pickle 文件的保存路径（默认 "word2vec_model.pkl"）
    """
    with open(file_path, "wb") as f:
        pickle.dump({"model": model, "words": unique_words, "vectors": X_word2vec}, f)
    print(f"✅ Word2Vec 模型已保存至 {file_path}")

def load_word2vec_pickle(file_path="word2vec_model.pkl"):
    """
    从 pickle 文件加载 Word2Vec 模型及其词汇和词向量。

    参数：
    - file_path: str, pickle 文件的路径（默认 "word2vec_model.pkl"）

    返回：
    - word2vec_model: Word2Vec 模型
    - unique_words: 词汇列表
    - X_word2vec: 词向量矩阵
    """
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    
    print(f"✅ Word2Vec 模型已从 {file_path} 加载")
    return data["model"], data["words"], data["vectors"]

# %%
def normalise(train):
    min_d = np.min(train, axis=0)  # 计算每列的最小值
    max_d = np.max(train, axis=0)  # 计算每列的最大值
    return (train - min_d) / (max_d - min_d + 1e-8)  # 避免除零错误


# %%
from pathlib import Path
from subprocess import call

import os

def opF(path):
    os.startfile(path)  # ✅ 适用于 Windows
    
import numpy as np

import matplotlib.pyplot as plt

# %%
# **1️⃣ 保存 SOM 训练结果**
def save_som(som_weights, filename="trained_som.pkl"):
    """将训练好的 SOM 权重保存为 pickle 文件"""
    with open(filename, "wb") as f:
        pickle.dump(som_weights, f)
    print(f"✅ SOM 训练结果已保存至 {filename}")

# **2️⃣ 加载 SOM 训练结果**
def load_som(filename="trained_som.pkl"):
    """从 pickle 文件中加载 SOM 权重"""
    with open(filename, "rb") as f:
        som_weights = pickle.load(f)
    print(f"✅ SOM 训练结果已从 {filename} 加载")
    return som_weights

# %%
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def plot_som_projection(som_weights, unique_words, X_word2vec, figsize=(160, 160), max_words=10):
    """
    可视化 SOM 投影，确保单词按距离最近的 BMU 选择，且限制每个 BMU 内的单词数量。

    参数：
    - som_weights: 训练好的 SOM 权重矩阵 (网格大小, 词向量维度)
    - unique_words: 单词列表
    - X_word2vec: 词向量数组
    - figsize: 绘图尺寸
    - max_words: 每个 BMU 最多显示多少个单词（默认 10）

    返回：
    - SOM 可视化投影
    """
    grid_size = som_weights.shape[:2]  # 获取 SOM 维度
    bmu_dict = defaultdict(list)  # 存储 BMU -> 单词映射
    all_bmu_distances = []  # 记录 (BMU 坐标, 单词, 距离)

    # **计算所有单词的 BMU 及其距离**
    for word, vector in zip(unique_words, X_word2vec):
        distances = np.linalg.norm(som_weights - vector, axis=2)  # 计算所有 BMU 的距离
        bmu = np.unravel_index(np.argmin(distances), distances.shape)  # 找到最接近的 BMU
        min_distance = np.min(distances)
        all_bmu_distances.append((bmu, word, min_distance))  # 记录 BMU、单词和距离

    # **按距离排序，最近的单词优先填充**
    all_bmu_distances.sort(key=lambda x: x[2])  # 按距离升序排列

    # **填充 BMU，限制每个 BMU 最多容纳 max_words 个单词**
    for (bmu, word, _) in all_bmu_distances:
        if len(bmu_dict[bmu]) < max_words:  # 确保每个 BMU 内单词数不超过 max_words
            bmu_dict[bmu].append(word)

    # **绘制 SOM**
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xticks(np.arange(0, grid_size[0] + 1, 1))
    ax.set_yticks(np.arange(0, grid_size[1] + 1, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, linewidth=0.5)  # 显示网格线

    # **在 BMU 位置绘制文本，每两个单词换行**
    for (i, j), words in bmu_dict.items():
        text = "\n".join([", ".join(words[k:k+2]) for k in range(0, len(words), 2)])
        ax.text(j + 0.5, i + 0.5, text, fontsize=15, ha='center', va='center')

    ax.set_title("SOM 文本投影（按最近距离选择）", fontsize=14)
    plt.show()


# %%
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def plot_som_projection_with_full_coverage(som_weights, unique_words, X_word2vec, figsize=(160, 160), max_words=10):
    """
    可视化 SOM 投影，使得每个网格至少有一个单词。

    参数：
    - som_weights: 训练好的 SOM 权重矩阵
    - unique_words: 单词列表
    - X_word2vec: 词向量数组
    - figsize: 绘图尺寸
    - max_words: 每个格子最多显示多少个单词（默认 10）

    返回：
    - 绘制 SOM 投影（每个网格都有单词）
    """

    grid_shape = som_weights.shape[:2]
    
    # 计算 BMU 索引
    def find_bmu(som_weights, word_vector):
        distances = np.linalg.norm(som_weights - word_vector, axis=2)  # 计算所有神经元的欧几里得距离
        return np.unravel_index(np.argmin(distances), distances.shape)  # 找到最小值的索引

    # **创建一个二维字典，每个 SOM 网格都有单词**
    grid_words = defaultdict(list)

    # **遍历所有 SOM 神经元，并为每个网格找最近的单词**
    for i in range(grid_shape[0]):
        for j in range(grid_shape[1]):
            neuron_weight = som_weights[i, j, :]  # 获取该神经元的权重
            # 计算与所有单词向量的距离
            distances = np.linalg.norm(X_word2vec - neuron_weight, axis=1)
            closest_word_indices = np.argsort(distances)[:max_words]  # 取最近的 max_words 个单词
            grid_words[(i, j)] = [unique_words[idx] for idx in closest_word_indices]  # 存入网格

    # **绘制 SOM 网格**
    fig, ax = plt.subplots(figsize=figsize)  # 画布大小
    ax.set_xticks(np.arange(0, grid_shape[0] + 1, 1))
    ax.set_yticks(np.arange(0, grid_shape[1] + 1, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, linewidth=0.5)  # 细网格线

    # **遍历 SOM 网格，绘制单词**
    for (i, j), words in grid_words.items():
        # 每 2 个单词换行，并用逗号隔开
        text = "\n".join([", ".join(words[k:k+2]) for k in range(0, min(len(words), max_words), 2)])
        ax.text(j + 0.5, i + 0.5, text, fontsize=10, ha='center', va='center')  # 居中显示

    # **标题**
    ax.set_title("SOM 文本投影（确保每个网格都有单词）", fontsize=14)

    # **显示图像**
    plt.show()



