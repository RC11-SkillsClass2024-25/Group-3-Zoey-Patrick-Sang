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




