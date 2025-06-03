# -------------------------------
# 🔍 SOM Activation Visualization
# -------------------------------

import numpy as np
import os
import matplotlib.pyplot as plt
import math
import pandas as pd
from collections import defaultdict
import textwrap
import random

def find_bmu(vec, som_weights):
    distances = np.linalg.norm(som_weights - vec, axis=2)
    bmu_idx = np.unravel_index(np.argmin(distances), distances.shape)
    min_dist = distances[bmu_idx]
    return bmu_idx, min_dist  # 返回坐标 + 距离

def find_bmu_2(vec, som_weights):
    distances = np.linalg.norm(som_weights - vec, axis=2)
    flat_indices = np.argpartition(distances.flatten(), 2)
    bmu_2_idx = np.unravel_index(flat_indices[2], distances.shape)
    dist = distances[bmu_2_idx]
    return bmu_2_idx, dist


# -------------------------------
# Section ONE: Data from dataset 1 as input to search in three lattices
# -------------------------------

def load_lattice_npy(folder, prefix, epoch):
    filename = f"{prefix}_epoch_{epoch}.npy"
    path = os.path.join(folder, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Lattice file not found: {path}")
    
    lattice = np.load(path)
    return lattice

import os
import numpy as np
import re

def load_all_lattices(folder, prefix):
    lattices = []
    pattern = re.compile(rf"{re.escape(prefix)}_epoch_(\d+)\.npy")

    # 遍历文件夹，匹配符合条件的文件
    files = []
    for fname in os.listdir(folder):
        match = pattern.match(fname)
        if match:
            epoch = int(match.group(1))
            files.append((epoch, os.path.join(folder, fname)))
    
    # 按 epoch 排序后加载
    for epoch, path in sorted(files):
        lattice = np.load(path)
        lattices.append(lattice)

    return lattices


def load_pickle(file_path):
    """Load a pickle file from the given file path."""
    import pickle
    with open(file_path, 'rb') as file:
        print(f"Variable loaded from {file_path}")
        return pickle.load(file)


def visualize_multiple_dimensions_with_titles(
    lattice: np.ndarray,
    dim_indices: list[int],
    title_map: dict[int, str],   # 映射：维度索引 → 书名
    cols: int = 4
):
    """
    可视化 lattice 中多个维度在 2D 网格上的激活强度，并显示书名。

    参数：
    - lattice: shape = (H, W, D)
    - dim_indices: 维度索引列表
    - title_map: 维度索引（bookID）到书名的映射字典
    - cols: 每行子图数量
    """
    num_dims = len(dim_indices)
    rows = math.ceil(num_dims / cols)

    plt.figure(figsize=(4 * cols, 4 * rows))

    for i, dim in enumerate(dim_indices):
        if dim < 0 or dim >= lattice.shape[-1]:
            raise ValueError(f"维度 {dim} 超出范围，应在 0 到 {lattice.shape[-1]-1} 之间")

        activation_map = lattice[:, :, dim]
        ax = plt.subplot(rows, cols, i + 1)
        im = ax.imshow(activation_map, cmap='plasma', origin='lower')

        title = title_map.get(dim, "unknown")
        # 插入换行符，使长标题更适合布局
        wrapped_title = f"Dim {dim}:\n{title}"
        ax.set_title(wrapped_title, fontsize=9)


        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

def find_nearest_reference_dim(target_dim, lattice, ref_range=(0, 134), method="euclidean"):
    """
    查找某个 lattice 中 target_dim 与参考范围内哪个维度最相似（唯一最近）。

    返回：
        best_ref_dim: 最相近的参考维度
        min_distance: 距离值
    """
    H, W, D = lattice.shape
    if target_dim < 0 or target_dim >= D:
        raise ValueError(f"❌ target_dim {target_dim} 超出 lattice 维度范围 D={D}")

    target_map = lattice[:, :, target_dim].flatten()
    ref_start, ref_end = ref_range
    min_distance = float("inf")
    best_ref_dim = None

    for ref_dim in range(ref_start, ref_end):
        ref_map = lattice[:, :, ref_dim].flatten()
        
        if method == "euclidean":
            dist = np.linalg.norm(target_map - ref_map)
        elif method == "cosine":
            dist = 1 - np.dot(target_map, ref_map) / (np.linalg.norm(target_map) * np.linalg.norm(ref_map))
        else:
            raise ValueError("Unsupported method")

        if dist < min_distance:
            min_distance = dist
            best_ref_dim = ref_dim

    print(f"✅ Dimension {target_dim} ↔ Best match: {best_ref_dim} (distance={min_distance:.4f})")
    return best_ref_dim, min_distance

def visualize_dim_pair(lattice, dim1, dim2, id_dict=None, max_chars=40):
    import matplotlib.pyplot as plt
    import textwrap

    def get_title(dim):
        title = id_dict.get(dim, "Unknown") if id_dict else "Unknown"
        # 自动换行并截断
        wrapped = textwrap.fill(title, width=max_chars)
        return f"Dim {dim}:\n{wrapped}"

    # 可视化
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title(get_title(dim1), loc='left', fontsize=10)
    plt.imshow(lattice[:, :, dim1], cmap='magma')

    plt.subplot(1, 2, 2)
    plt.title(get_title(dim2), loc='left', fontsize=10)
    plt.imshow(lattice[:, :, dim2], cmap='magma')

    plt.tight_layout()
    plt.show()

def print_titles_with_match(dims, lattice, id_dict, ref_range=(0, 134)):
    """
    输入一组 lattice 的维度索引 [0~511]，打印并返回：
    - 原始维度
    - 原始标题
    - 匹配的参考维度（若是参考本身则与原始维度相同）
    - 匹配维度对应的标题
    - 距离（参考维度为自身时为0）

    返回：
        List[Dict] 每项格式如下：
        {
            "dim": 原始维度,
            "title": 原始标题,
            "match_dim": 匹配的参考维度,
            "match_title": 匹配标题,
            "distance": 欧氏距离
        }
    """
    results = []

    for dim in dims:
        raw_title = id_dict.get(dim, "? unknown")

        if dim < ref_range[1]:
            # 是参考维度本身
            match_dim = dim
            match_title = raw_title
            dist = 0.0
            print(f"📘 Dim {dim} → Title: {raw_title}")
        else:
            # 查找最接近的参考维度
            match_dim, dist = find_nearest_reference_dim(dim, lattice, ref_range=ref_range)
            match_title = id_dict.get(match_dim, "? unknown")
            print(f"🔁 Dim {dim} → Title: {raw_title} ➜ Ref Dim {match_dim} → Title: {match_title} (dist={dist:.4f})")

        results.append({
            "dim": dim,
            "title": raw_title,
            "match_dim": match_dim,
            "match_title": match_title,
            "distance": dist
        })

    return results



def my_lattice_activations(input_vectors, lattice, exponent=8):
    """
    手动实现 lattice_activations 的等效功能：
    给定输入向量组和 SOM lattice，返回每个向量的激活图。

    参数：
    - input_vectors: shape (N, D)
    - lattice: shape (H, W, D)
    - exponent: 控制激活衰减速度（越大越集中）

    返回：
    - activations: shape (N, H, W)
    """
    input_vectors = np.atleast_2d(input_vectors)  # 确保是 (N, D)
    N = input_vectors.shape[0]
    H, W, D = lattice.shape

    activations = np.empty((N, H, W), dtype=np.float32)

    for i, vec in enumerate(input_vectors):
        # 广播计算距离：lattice - vec → shape (H, W, D)
        diff = lattice - vec  # 每个位置向量 - 输入向量
        dist = np.linalg.norm(diff, axis=-1)  # 欧式距离图 (H, W)
        activations[i] = np.exp(-exponent * dist)  # 距离转激活强度

    return activations
def plot_multiple_activations(activations, indices=None, titles=None, cmap='Blues', cols=5, max_chars=40):
    """
    将多个激活图以子图网格形式显示，并支持显示索引 + 书名。
    
    参数：
    - activations: shape (N, H, W)
    - indices: 每张图的索引列表（如对应向量/维度索引）
    - titles: 每张图的书名列表（与 indices 对应）
    - cmap: colormap
    - cols: 每行显示多少张图
    - max_chars: 每行显示最多字符数（用于自动换行）
    """
    N = len(activations)
    rows = math.ceil(N / cols)
    plt.figure(figsize=(4 * cols, 4 * rows))

    for i, act in enumerate(activations):
        ax = plt.subplot(rows, cols, i + 1)
        im = ax.imshow(act, cmap=cmap, origin='lower')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # 构造标题
        idx = indices[i] if indices is not None else i
        name = titles[i] if titles is not None else "Input"

        wrapped = textwrap.fill(name, width=max_chars)
        ax.set_title(f"{idx}: {wrapped}", fontsize=10, loc='left')

        ax.axis('off')

    plt.tight_layout()
    plt.show()

import matplotlib.pyplot as plt
from collections import defaultdict
from PIL import Image

def visualize_poster_grid_with_activation(mapped, activation_map, 
                                          som_size=(30, 30), 
                                          image_size=(48, 72), 
                                          max_images_per_cell=1,
                                          alpha_scale=1.0):
    """
    显示图像网格，每张图像的透明度由其所在位置的 activation_map 控制。
    """
    from collections import defaultdict
    import matplotlib.pyplot as plt
    from PIL import Image

    som_w, som_h = som_size
    grid_map = defaultdict(list)

    for (x, y), dist, img_path in mapped:
        grid_map[(x, y)].append((dist, img_path))

    fig, ax = plt.subplots(figsize=(som_w, som_h))
    ax.set_xlim(0, som_w)
    ax.set_ylim(0, som_h)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Poster Grid with Activation-Based Transparency")

    # 遍历每个 cell，画图像（带透明度）
    for (x, y), dist_img_list in grid_map.items():
        dist_img_list.sort()
        selected = dist_img_list[:max_images_per_cell]

        for i, (_, path) in enumerate(selected):
            try:
                img = Image.open(path).convert("RGBA")  # 要支持 alpha 通道
                img.thumbnail(image_size)

                alpha = activation_map[y, x] * alpha_scale  # 比如 alpha_scale = 1.5
                alpha = np.clip(alpha, 0, 1)                # 限制范围



                # 转为 numpy 并应用 alpha
                img_arr = np.asarray(img).copy()
                img_arr[..., 3] = (alpha * 255).astype(np.uint8)

                # 计算位置
                img_x = x + 0.1 + (i * 0.1)
                img_y = y + 0.1
                img_w, img_h = img.size
                aspect = img_h / img_w
                display_width = 0.8
                display_height = display_width * aspect

                ax.imshow(img_arr, extent=(
                    x + 0.1, x + 0.1 + display_width,
                    y + 0.1, y + 0.1 + display_height
                ), aspect='auto')

            except Exception as e:
                print(f"❌ Failed to load image: {path}, error: {e}")
                continue

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    plt.show()

import numpy as np

def find_best_matches_by_cosine_similarity(query_vectors, database_vectors, dim_indices):
    """
    在归一化后的向量空间中，使用余弦相似度（点积）寻找最接近的数据库向量。

    参数：
        query_vectors: np.ndarray, shape (M, D)，待查询的向量集合（如 frames_vectors_norm）
        database_vectors: np.ndarray, shape (N, D)，搜索的目标数据库向量集合（如 aligned_poster_vectors_norm）
        dim_indices: list[int]，query_vectors 中需要查询的索引

    返回：
        best_match_indices: list[int]，每个 dim_index 在 database_vectors 中最相似的索引
        best_scores: list[float]，每个匹配的最大相似度分数（可选）
    """
    queries = query_vectors[dim_indices]  # shape: (len(dim_indices), D)
    similarity = queries @ database_vectors.T  # 余弦相似度矩阵，shape: (len(dim_indices), N)

    best_match_indices = np.argmax(similarity, axis=1)
    best_scores = np.max(similarity, axis=1)

    return best_match_indices.tolist(), best_scores.tolist()

import os
from PIL import Image
import matplotlib.pyplot as plt

def show_frame_by_index(index, fixed_paths):
    """
    给定索引，显示 fixed_paths 中的对应帧图像，并提取并打印出标题。

    参数：
        index: int，索引值，范围应为 0 ~ len(fixed_paths) - 1
        fixed_paths: list[str]，图像路径列表
    """
    if not (0 <= index < len(fixed_paths)):
        print("❌ 索引超出范围")
        return

    path = fixed_paths[index]

    # 提取标题（去掉文件夹名和前缀 "screenshots_"）
    try:
        parts = path.replace("\\", "/").split("/")
        folder = parts[-2]  # 例如 screenshots_2046
        title = folder.replace("screenshots_", "").replace("_", " ")

        # 显示图像
        img = Image.open(path)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"[{index}] {title}", fontsize=12)
        plt.show()

    except Exception as e:
        print(f"⚠️ 无法显示图像: {path}")
        print("错误信息:", e)

import os
from PIL import Image
import matplotlib.pyplot as plt

def show_poster_by_index(index, poster_paths, aligned_titles):
    if not (0 <= index < len(poster_paths)):
        print("❌ 索引超出范围")
        return

    path = poster_paths[index]
    title = aligned_titles[index].title()  # 可选：.title() 使每个单词首字母大写

    try:
        img = Image.open(path).convert("RGB")
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"[{index}] {title}", fontsize=12)
        plt.show()

    except Exception as e:
        print(f"⚠️ 无法显示图像: {path}")
        print("错误信息:", e)

def get_book_id(index, aligned_titles, df_titles):
    """
    输入 aligned_titles 的索引，返回最可能匹配的 bookID。
    使用包含关系进行模糊匹配。
    """
    query_title = aligned_titles[index].strip().lower()
    
    # 标准化函数（可选）：去掉标点、空格
    def standardize(t):
        return ''.join(e for e in t.lower() if e.isalnum())
    
    query_std = standardize(query_title)

    # 创建一个候选列表
    candidates = df_titles[df_titles["title"].notnull()]
    candidates["title_std"] = candidates["title"].apply(standardize)

    # 查找包含该标题的候选项
    matched = candidates[candidates["title_std"].str.contains(query_std)]

    if not matched.empty:
        best = matched.iloc[0]
        print(f"✅ 匹配成功：{query_title} → {best['title']}")
        return int(best["bookID"])
    else:
        print(f"❌ 未找到标题 '{query_title}' 的近似匹配")
        return None

def get_book_ids(indices, aligned_titles, df_titles):
    return [get_book_id(i, aligned_titles, df_titles) for i in indices]
