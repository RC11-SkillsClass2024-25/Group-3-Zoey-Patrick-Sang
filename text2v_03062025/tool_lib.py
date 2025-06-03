import pickle
import textwrap

def load_pickle(file_path):
    """Load a pickle file from the given file path."""
    import pickle
    with open(file_path, 'rb') as file:
        print(f"Variable loaded from {file_path}")
        return pickle.load(file)
    
def save_to_pickle(variable, filename):
    """Save a variable to a pickle file."""
    with open(filename, 'wb') as f:
        pickle.dump(variable, f)
    print(f"Variable saved to {filename}")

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

import scipy
def calculateQE(SOM, data):
    sumSqDist = 0
    for d in data:
        (g, h), _ = find_bmu(d, SOM)
        v1 = SOM[g, h]
        v2 = d
        sumSqDist += scipy.spatial.distance.cdist([v1], [v2], 'sqeuclidean')[0][0]
    return sumSqDist / len(data)

def calculateTE(SOM, data):
    failed = 0
    for d in data:
        (g1, h1), _ = find_bmu(d, SOM)
        (g2, h2), _ = find_bmu_2(d, SOM)
        dist = scipy.spatial.distance.cityblock([g1, h1], [g2, h2])
        if dist > 1:
            failed += 1
    return failed / len(data)

def get_all_qe_te(lattices, data):
    qe_list = []
    te_list = []
    for i, som_weights in enumerate(lattices):
        qe = calculateQE(som_weights, data)
        te = calculateTE(som_weights, data)
        qe_list.append(qe)
        te_list.append(te)
        print(f"Epoch {i+1}: QE = {qe:.4f}, TE = {te:.4f}")
    return qe_list, te_list

import os
import numpy as np

def save_lattices_per_epoch(lattices, folder="saved_lattices", prefix="lattice", use_pickle=False):
    """
    保存每一轮训练后的 SOM lattice。
    
    参数：
    - lattices: list of ndarray，每轮的 SOM lattice
    - folder: str，保存目录
    - prefix: str，每个文件名前缀
    - use_pickle: bool，是否保存为 .pkl（否则为 .npy）
    """
    os.makedirs(folder, exist_ok=True)
    
    for i, lattice in enumerate(lattices):
        filename = f"{prefix}_epoch_{i+1}"
        path = os.path.join(folder, filename)
        
        if use_pickle:
            with open(path + ".pkl", "wb") as f:
                pickle.dump(lattice, f)
        else:
            np.save(path + ".npy", lattice)
    
    print(f"保存了 {len(lattices)} 个 SOM lattice 到 '{folder}' 文件夹中。")


import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_som_rgb_from_som_pca(lattice):
    """
    使用 SOM 自身的单元格权重做 PCA → RGB 映射可视化。
    输入:
        lattice: ndarray, shape (som_x, som_y, dim)
    """
    shape = lattice.shape[:2]
    flat = lattice.reshape(-1, lattice.shape[-1])  # (num_cells, dim)

    pca = PCA(n_components=3)
    rgb_vals = pca.fit_transform(flat)  # shape: (num_cells, 3)
    
    # Normalize to 0-1 for RGB
    rgb_norm = (rgb_vals - rgb_vals.min()) / (rgb_vals.max() - rgb_vals.min())
    rgb_image = rgb_norm.reshape(*shape, 3)

    plt.figure(figsize=(6, 6))
    plt.imshow(rgb_image)
    plt.title("SOM RGB Map (PCA on SOM lattice)")
    plt.axis("off")
    plt.show()

def plot_som_rgb_from_data_pca(lattice, training_data):
    """
    使用训练数据做 PCA，然后将 PCA 应用于 SOM 的权重向量 → RGB 映射。
    输入:
        lattice: ndarray, shape (som_x, som_y, dim)
        training_data: ndarray, shape (num_samples, dim)
    """
    shape = lattice.shape[:2]
    flat = lattice.reshape(-1, lattice.shape[-1])  # (num_cells, dim)

    pca = PCA(n_components=3)
    pca.fit(training_data)           # Fit on full training data
    rgb_vals = pca.transform(flat)   # Transform SOM cell weights

    rgb_norm = (rgb_vals - rgb_vals.min()) / (rgb_vals.max() - rgb_vals.min())
    rgb_image = rgb_norm.reshape(*shape, 3)

    plt.figure(figsize=(6, 6))
    plt.imshow(rgb_image)
    plt.title("SOM RGB Map (PCA on training data)")
    plt.axis("off")
    plt.show()

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def visualize_multiword_cells(mapped, som_size=(30, 30), max_words_per_cell=3, fontsize=6):
    """
    每个网格显示多个单词，按 BMU 距离排序后取前 n 个，换行显示
    mapped: [((x, y), dist, word), ...]
    """
    som_w, som_h = som_size
    grid_map = defaultdict(list)
    
    # 1. 聚合每个网格的词和距离
    for (x, y), dist, word in mapped:
        grid_map[(x, y)].append((dist, word))
    
    # 2. 绘图
    plt.figure(figsize=(min(som_w, 70), min(som_h, 70)))
    
    for (x, y), dist_word_list in grid_map.items():
        dist_word_list.sort()  # 按距离排序
        selected_words = [w for _, w in dist_word_list[:max_words_per_cell]]
        label = "\n".join(selected_words)
        plt.text(x + 0.5, y + 0.5, label, fontsize=fontsize,
                 ha='center', va='center')
    
    plt.title(f"SOM Word Map (max {max_words_per_cell} words per cell)")
    plt.xlim(0, som_w)
    plt.ylim(0, som_h)
    plt.xticks([])
    plt.yticks([])
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.show()


def visualize_cell_word_counts(mapped, som_size=(30, 30), cmap='viridis'):
    """
    可视化每个 SOM 网格中包含的词的数量（作为热力图）
    
    mapped: [((x, y), dist, word), ...]
    som_size: tuple，SOM 网格大小
    cmap: 字符串，Matplotlib 颜色映射方案
    """
    som_w, som_h = som_size
    grid_map = defaultdict(int)

    # 1. 统计每个网格中包含的单词数
    for (x, y), _, _ in mapped:
        grid_map[(x, y)] += 1

    # 2. 创建一个二维数组存储计数
    count_matrix = np.zeros((som_h, som_w), dtype=int)
    for (x, y), count in grid_map.items():
        if 0 <= x < som_w and 0 <= y < som_h:
            count_matrix[y, x] = count  # 注意：matplotlib 的 imshow 以 (row, col) 方式读入

    # 3. 绘图
    plt.figure(figsize=(min(som_w, 20), min(som_h, 20)))
    plt.imshow(count_matrix, origin='lower', cmap=cmap)
    plt.colorbar(label='Number of Words')
    plt.title("Word Count per SOM Cell")
    plt.xticks([])
    plt.yticks([])
    plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.show()

def visualize_multiword_with_activation(mapped, lattice, dim_index,
                                        som_size=(30, 30),
                                        max_words_per_cell=3,
                                        fontsize=6,
                                        cmap='Oranges',
                                        id_dict=None,
                                        max_chars=40):
    """
    在 SOM 网格上可视化多个单词，并叠加 lattice 中指定维度的激活强度作为背景色。
    """
    from collections import defaultdict
    import matplotlib.pyplot as plt
    import numpy as np
    import textwrap

    som_w, som_h = som_size
    grid_map = defaultdict(list)

    for (x, y), dist, word in mapped:
        grid_map[(x, y)].append((dist, word))

    # lattice: (H, W, D)，我们确保是 (H, W)
    activation = lattice[:, :, dim_index]  # shape: (H, W)
    norm_activation = (activation - activation.min()) / (activation.ptp() + 1e-8)

    plt.figure(figsize=(min(som_w, 70), min(som_h, 70)))
    ax = plt.gca()

    # ✅ 显示完整背景（注意 origin + extent 要匹配行列）
    plt.imshow(norm_activation,
               origin='lower',         # 原点在左下角
               cmap=cmap,
               extent=(0, som_w, 0, som_h),  # x=0~som_w, y=0~som_h
               aspect='equal',
               zorder=0)

    # ✅ 添加文字 label
    for (x, y), dist_word_list in grid_map.items():
        dist_word_list.sort()
        selected_words = [w for _, w in dist_word_list[:max_words_per_cell]]
        label = "\n".join(selected_words)

        plt.text(x + 0.5, y + 0.5, label,
                 fontsize=fontsize, ha='center', va='center', zorder=1, color='black')

    # ✅ 设置标题
    if id_dict and dim_index in id_dict:
        raw_title = id_dict[dim_index]
        wrapped = textwrap.fill(raw_title, width=max_chars)
        title_str = f"Dim {dim_index}: {wrapped}"
    else:
        title_str = f"Dim {dim_index}"

    plt.title(title_str)
    plt.xlim(0, som_w)
    plt.ylim(0, som_h)
    plt.xticks([])
    plt.yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.show()



def show_top_activated_cells_words(mapped, lattice, dim_index, top_k=3, words_per_cell=50):
    """
    打印激活值最高的 top_k 个单元格中的前 N 个单词（按 BMU 距离排序）

    参数：
    - mapped: [((x, y), dist, word)]
    - lattice: shape=(H, W, D)
    - dim_index: 要分析的维度索引
    - top_k: 选取激活值最高的多少个网格
    - words_per_cell: 每个格子中展示多少个词
    """
    from collections import defaultdict

    som_h, som_w, _ = lattice.shape
    activation = lattice[:, :, dim_index].T  # shape = (W, H)
    flat_indices = np.dstack(np.meshgrid(np.arange(som_w), np.arange(som_h))).reshape(-1, 2)

    # 1. 按激活强度排序，获取 top_k 个坐标
    flat_scores = [(tuple(coord), activation[coord[0], coord[1]]) for coord in flat_indices]
    flat_scores.sort(key=lambda x: x[1], reverse=True)
    top_cells = [coord for coord, _ in flat_scores[:top_k]]

    # 2. 收集 mapped 中每个 cell 的词和距离
    grid_map = defaultdict(list)
    for (x, y), dist, word in mapped:
        grid_map[(x, y)].append((dist, word))

    # 3. 打印结果
    for rank, (x, y) in enumerate(top_cells, 1):
        print(f"\n=== Top {rank} Cell at ({x}, {y}) ===")
        if (x, y) not in grid_map:
            print("No words mapped to this cell.")
            continue
        dist_word_list = sorted(grid_map[(x, y)])[:words_per_cell]
        for i, (_, word) in enumerate(dist_word_list, 1):
            print(f"{i:>2}. {word}")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import textwrap
from collections import defaultdict

def visualize_activation_map_with_words_for_word_v3(word, vocab, vectors, lattice, mapped,
                                                    som_size=(30, 30),
                                                    cmap='Oranges',
                                                    highlight_color='red',
                                                    max_words_per_cell=3,
                                                    fontsize=6,
                                                    max_chars=40):
    """
    可视化输入单词在 SOM 上的完整激活图（背景表示激活强度），
    每格居中显示最多 max_words_per_cell 个投影单词，
    且不显示输入词本身，仅高亮其 BMU。
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from matplotlib.patches import Rectangle
    import textwrap

    if word not in vocab:
        print(f"Word '{word}' not found in vocab.")
        return

    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape
    som_w, som_h = som_size

    # 计算激活值（负欧氏距离）
    distances = np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    activations = -distances
    norm_activations = (activations - activations.min()) / (activations.ptp() + 1e-8)

    # BMU 坐标
    bmu = np.unravel_index(np.argmax(activations), activations.shape)
    x_bmu, y_bmu = bmu[1], bmu[0]

    # grid_map 构建
    grid_map = defaultdict(list)
    for (x, y), dist, w in mapped:
        grid_map[(x, y)].append((dist, w))

    # === 开始绘图 ===
    plt.figure(figsize=(min(W, 70), min(H, 70)))
    ax = plt.gca()

    # ✅ 先画完整激活背景图
    plt.imshow(norm_activations,
               origin='lower',
               cmap=cmap,
               extent=(0, W, 0, H),
               aspect='equal',
               zorder=0)

    # ✅ 再叠加每格的文字（不包括输入词）
    for (x, y), dist_word_list in grid_map.items():
        filtered = [(d, w) for d, w in dist_word_list if w != word]
        filtered.sort()
        selected_words = [w for _, w in filtered[:max_words_per_cell]]
        label = "\n".join(selected_words)

        if label:
            plt.text(x + 0.5, y + 0.5, label,
                     fontsize=fontsize, ha='center', va='center', color='black', zorder=1)

    # ✅ 高亮 BMU 的边框（不显示输入词）
    ax.add_patch(Rectangle((x_bmu, y_bmu), 1, 1,
                           edgecolor=highlight_color, facecolor='none',
                           linewidth=2.5, zorder=2))

    # === 设置图面 ===
    wrapped = textwrap.fill(f"Activation map for word: {word}", width=max_chars)
    plt.title(wrapped)
    plt.xlim(0, W)
    plt.ylim(0, H)
    plt.xticks([])
    plt.yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.show()

    print(f"Word '{word}' → BMU at ({x_bmu}, {y_bmu}), max activation = {activations[bmu]:.4f}")


import numpy as np

def get_activation_center_torus(word, vocab, vectors, lattice, temperature=1.0, top_percentile=100):
    """
    计算 torus SOM 上的激活值权重中心。
    使用复平面加权平均法计算 toroidal 坐标上的“周期性中心”。
    """
    if word not in vocab:
        raise ValueError(f"Word '{word}' not in vocab.")
    
    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape

    # 距离 → 正激活值
    distances = np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    activations = np.exp(-distances / temperature)

    # 筛选 top-k%
    if top_percentile < 100:
        threshold = np.percentile(activations, 100 - top_percentile)
        mask = activations >= threshold
    else:
        mask = np.ones_like(activations, dtype=bool)

    weights = activations * mask
    total_weight = weights.sum()
    if total_weight == 0:
        return None

    # 构造网格坐标
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')

    # 映射到单位圆上的角度
    theta_x = 2 * np.pi * x_coords / W
    theta_y = 2 * np.pi * y_coords / H

    # 转为复数表示的角度平均
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)

    mean_x = (x_complex * weights).sum() / total_weight
    mean_y = (y_complex * weights).sum() / total_weight

    # 求平均角度并映射回坐标
    angle_x = np.angle(mean_x) % (2 * np.pi)
    angle_y = np.angle(mean_y) % (2 * np.pi)

    torus_center_x = angle_x * W / (2 * np.pi)
    torus_center_y = angle_y * H / (2 * np.pi)

    # BMU 坐标
    bmu_idx = np.unravel_index(np.argmax(activations), activations.shape)

    return (torus_center_x, torus_center_y), (int(round(torus_center_x)), int(round(torus_center_y))), activations[bmu_idx], (bmu_idx[1], bmu_idx[0])

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

def visualize_activation_with_centers(word, vocab, vectors, lattice,
                                      temperature=1.0,
                                      top_percentile=10,
                                      topk_points=10,
                                      cmap="Oranges"):
    """
    可视化 SOM 激活图，并标注：
    - 红框：BMU（最大激活点）
    - 蓝圆：torus 角度平均中心
    - 黄星：Top-k 最大激活值位置的加权平均中心
    """
    if word not in vocab:
        print(f"Word '{word}' not found.")
        return

    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape

    # ===== 计算激活值 =====
    distances = np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    activations = -distances
    activations = (activations - activations.min()) / (activations.ptp() + 1e-8)


    # ============ BMU ============
    bmu_idx = np.unravel_index(np.argmax(activations), activations.shape)
    bmu_x, bmu_y = bmu_idx[1], bmu_idx[0]

    # ============ Torus 中心 ============
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    theta_x = 2 * np.pi * x_coords / W
    theta_y = 2 * np.pi * y_coords / H
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)
    total_weight = activations.sum()
    mean_x = (x_complex * activations).sum() / total_weight
    mean_y = (y_complex * activations).sum() / total_weight
    angle_x = np.angle(mean_x) % (2 * np.pi)
    angle_y = np.angle(mean_y) % (2 * np.pi)
    torus_x = angle_x * W / (2 * np.pi)
    torus_y = angle_y * H / (2 * np.pi)

    # ============ Top-k 中心 ============
    flat_act = activations.ravel()
    top_indices = np.argpartition(flat_act, -topk_points)[-topk_points:]
    top_y, top_x = np.unravel_index(top_indices, activations.shape)
    top_weights = flat_act[top_indices]
    topk_x = np.average(top_x, weights=top_weights)
    topk_y = np.average(top_y, weights=top_weights)


    # ======== 可视化 ========
    plt.figure(figsize=(min(W, 20), min(H, 20)))
    ax = plt.gca()

    plt.imshow(activations, origin='lower', cmap=cmap,
            extent=(0, W, 0, H), aspect='equal', zorder=0)


    # BMU 红框
    ax.add_patch(Rectangle((bmu_x, bmu_y), 1, 1, edgecolor='red', facecolor='none', linewidth=2, zorder=2))
    plt.text(bmu_x + 0.5, bmu_y + 0.5, 'BMU', ha='center', va='center', fontsize=6, color='red', zorder=3)

    # Torus 蓝圆
    plt.plot(torus_x + 0.5, torus_y + 0.5, 'o', color='blue', markersize=8, label='Torus Center', zorder=4)

    # Top-k 黄星
    plt.plot(topk_x + 0.5, topk_y + 0.5, '*', color='gold', markersize=12, label='Top-k Center', zorder=4)

    # 图例和标题
    plt.title(f"Activation Map for Word: '{word}'")
    plt.xlim(0, W)
    plt.ylim(0, H)
    plt.xticks([])
    plt.yticks([])
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.legend()
    plt.tight_layout()
    plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def visualize_activation_centered_on_topk_torus(word, vocab, vectors, lattice,
                                                topk_points=20,
                                                zoom_size=20,
                                                cmap="Oranges"):
    """
    将 Top-k 激活点的加权中心设为图中心，支持 torus 环绕采样。
    """
    if word not in vocab:
        print(f"Word '{word}' not found.")
        return

    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape

    # === 计算激活值（线性归一化的负距离）===
    distances = np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    activations = -distances
    activations = (activations - activations.min()) / (activations.ptp() + 1e-8)

    # === Top-k 激活点加权中心 ===
    flat_act = activations.ravel()
    top_indices = np.argpartition(flat_act, -topk_points)[-topk_points:]
    top_y, top_x = np.unravel_index(top_indices, activations.shape)
    top_weights = flat_act[top_indices]
    topk_x = np.average(top_x, weights=top_weights)
    topk_y = np.average(top_y, weights=top_weights)
    center_x = int(round(topk_x))
    center_y = int(round(topk_y))

    # === BMU ===
    bmu_y, bmu_x = np.unravel_index(np.argmax(activations), activations.shape)

    # === Torus 中心 ===
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    theta_x = 2 * np.pi * x_coords / W
    theta_y = 2 * np.pi * y_coords / H
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)
    total_weight = activations.sum()
    mean_x = (x_complex * activations).sum() / total_weight
    mean_y = (y_complex * activations).sum() / total_weight
    torus_x = (np.angle(mean_x) % (2 * np.pi)) * W / (2 * np.pi)
    torus_y = (np.angle(mean_y) % (2 * np.pi)) * H / (2 * np.pi)

    # === Torus采样区域（zoom_size × zoom_size）===
    zoom_half = zoom_size // 2
    view = np.zeros((zoom_size, zoom_size))

    for i in range(zoom_size):
        for j in range(zoom_size):
            src_x = (center_x - zoom_half + i) % W
            src_y = (center_y - zoom_half + j) % H
            view[j, i] = activations[src_y, src_x]  # 注意行列对应 (y, x)

    # === 可视化 ===
    plt.figure(figsize=(10, 10))
    ax = plt.gca()

    plt.imshow(view, origin='lower', cmap=cmap,
               extent=(0, zoom_size, 0, zoom_size),
               aspect='equal', zorder=0)

    # ⭐ Top-k 中心（始终在中心）
    plt.plot(zoom_half + 0.5, zoom_half + 0.5, '*', color='gold', markersize=12, label='Top-k Center', zorder=5)

    # 🔴 BMU 如果在视野内
    dx = (bmu_x - center_x) % W
    dy = (bmu_y - center_y) % H
    if dx <= zoom_half or dx >= W - zoom_half:
        if dy <= zoom_half or dy >= H - zoom_half:
            bx = (zoom_half + (bmu_x - center_x)) % zoom_size
            by = (zoom_half + (bmu_y - center_y)) % zoom_size
            ax.add_patch(Rectangle((bx, by), 1, 1, edgecolor='red', facecolor='none', linewidth=2))
            plt.text(bx + 0.5, by + 0.5, 'BMU', ha='center', va='center', fontsize=6, color='red', zorder=3)

    # 🔵 Torus 中心（如果也在视野内）
    dx_t = (torus_x - center_x + W) % W
    dy_t = (torus_y - center_y + H) % H
    if dx_t <= zoom_half or dx_t >= W - zoom_half:
        if dy_t <= zoom_half or dy_t >= H - zoom_half:
            tx = (zoom_half + (torus_x - center_x)) % zoom_size
            ty = (zoom_half + (torus_y - center_y)) % zoom_size
            plt.plot(tx + 0.5, ty + 0.5, 'o', color='blue', markersize=8, label='Torus Center', zorder=4)

    # 标题 + 设置
    plt.title(f"Torus-centered activation map for word '{word}'")
    plt.xlim(0, zoom_size)
    plt.ylim(0, zoom_size)
    plt.xticks([]); plt.yticks([])
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 打印中心坐标信息
    print(f"BMU:        ({bmu_x}, {bmu_y})")
    print(f"Torus ctr:  ({torus_x:.2f}, {torus_y:.2f})")
    print(f"Top-{topk_points} ctr: ({topk_x:.2f}, {topk_y:.2f}) — centered")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from collections import defaultdict

def visualize_activation_centered_on_topk_torus_with_words(
    word, vocab, vectors, lattice, mapped,
    topk_points=20, zoom_size=20, cmap="Oranges",
    max_words_per_cell=3, fontsize=30
):
    if word not in vocab:
        print(f"Word '{word}' not found.")
        return

    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape

    # === 激活值（-距离 + 归一化）===
    distances = np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    activations = -distances
    activations = (activations - activations.min()) / (activations.ptp() + 1e-8)

    # === Top-k 中心（Torus-aware）===
    H, W = activations.shape

    # 获取 Top-k 索引和权重
    flat_act = activations.ravel()
    top_indices = np.argpartition(flat_act, -topk_points)[-topk_points:]
    top_y, top_x = np.unravel_index(top_indices, activations.shape)
    top_weights = flat_act[top_indices]

    # 横轴转为角度再转复数（单位圆）
    theta_x = 2 * np.pi * top_x / W
    theta_y = 2 * np.pi * top_y / H
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)

    # 加权平均复数 → 平均角度 → 映射回坐标
    mean_x = np.angle(np.average(x_complex, weights=top_weights)) % (2 * np.pi)
    mean_y = np.angle(np.average(y_complex, weights=top_weights)) % (2 * np.pi)
    topk_x = mean_x * W / (2 * np.pi)
    topk_y = mean_y * H / (2 * np.pi)
    center_x = int(round(topk_x)) % W
    center_y = int(round(topk_y)) % H


    # === BMU ===
    bmu_y, bmu_x = np.unravel_index(np.argmax(activations), activations.shape)

    # === Torus 中心 ===
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    theta_x = 2 * np.pi * x_coords / W
    theta_y = 2 * np.pi * y_coords / H
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)
    total_weight = activations.sum()
    mean_x = (x_complex * activations).sum() / total_weight
    mean_y = (y_complex * activations).sum() / total_weight
    torus_x = (np.angle(mean_x) % (2 * np.pi)) * W / (2 * np.pi)
    torus_y = (np.angle(mean_y) % (2 * np.pi)) * H / (2 * np.pi)

    # === 建立 grid_map[(x,y)] -> word list
    grid_map = defaultdict(list)
    for (x, y), dist, w in mapped:
        if w != word:
            grid_map[(x, y)].append((dist, w))

    # === 构建视图 (zoom_size × zoom_size)，Torus 环绕采样 ===
    zoom_half = zoom_size // 2
    view = np.zeros((zoom_size, zoom_size))
    text_map = [[[] for _ in range(zoom_size)] for _ in range(zoom_size)]

    for i in range(zoom_size):
        for j in range(zoom_size):
            src_x = (center_x - zoom_half + i) % W
            src_y = (center_y - zoom_half + j) % H
            view[j, i] = activations[src_y, src_x]

            wordlist = sorted(grid_map.get((src_x, src_y), []))[:max_words_per_cell]
            text_map[j][i] = [w for _, w in wordlist]

    # === 可视化 ===
    plt.figure(figsize=(40, 40))
    ax = plt.gca()
    plt.imshow(view, origin='lower', cmap=cmap,
               extent=(0, zoom_size, 0, zoom_size),
               aspect='equal', zorder=0)

    # 显示词
    for j in range(zoom_size):
        for i in range(zoom_size):
            words = text_map[j][i]
            if words:
                label = "\n".join(words)
                word_count = len(words)
                scale = min(1.5, max(0.25, max_words_per_cell / max(1, word_count)))
                dynamic_fontsize = fontsize * scale

                plt.text(i + 0.5, j + 0.5, label,
                        fontsize=15, ha='center', va='center',
                        color='black', zorder=2)


    # ⭐ Top-k 中心（固定中心）
    plt.plot(zoom_half + 0.5, zoom_half + 0.5, '*', color='gold', markersize=12, label='Top-k Center', zorder=5)

    # 🔴 BMU（相对位置）
    dx = (bmu_x - center_x) % W
    dy = (bmu_y - center_y) % H
    if dx <= zoom_half or dx >= W - zoom_half:
        if dy <= zoom_half or dy >= H - zoom_half:
            bx = (zoom_half + (bmu_x - center_x)) % zoom_size
            by = (zoom_half + (bmu_y - center_y)) % zoom_size
            ax.add_patch(Rectangle((bx, by), 1, 1, edgecolor='red', facecolor='none', linewidth=2))
            plt.text(bx + 0.5, by + 0.5, 'BMU', ha='center', va='center', fontsize=6, color='red', zorder=3)

    # 🔵 Torus 中心（相对位置）
    dx_t = (torus_x - center_x + W) % W
    dy_t = (torus_y - center_y + H) % H
    if dx_t <= zoom_half or dx_t >= W - zoom_half:
        if dy_t <= zoom_half or dy_t >= H - zoom_half:
            tx = (zoom_half + (torus_x - center_x)) % zoom_size
            ty = (zoom_half + (torus_y - center_y)) % zoom_size
            plt.plot(tx + 0.5, ty + 0.5, 'o', color='blue', markersize=8, label='Torus Center', zorder=4)

    # 图设置
    plt.title(f"Torus-centered activation map for word '{word}'", fontsize=30)
    plt.xlim(0, zoom_size)
    plt.ylim(0, zoom_size)
    plt.xticks([]); plt.yticks([])
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"BMU:        ({bmu_x}, {bmu_y})")
    print(f"Torus ctr:  ({torus_x:.2f}, {torus_y:.2f})")
    print(f"Top-{topk_points} ctr: ({topk_x:.2f}, {topk_y:.2f}) — centered")

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from matplotlib.patches import Rectangle
import textwrap

def visualize_single_dimension_activation(
    dim, lattice, mapped,
    topk_points=20, zoom_size=20, cmap="Greens",
    max_words_per_cell=3, fontsize=30,
    id_dict=None, max_chars=40
):
    H, W, D = lattice.shape
    if not (0 <= dim < D):
        print(f"Dimension {dim} is out of bounds for lattice with depth {D}.")
        return

    # === 激活值 ===
    activations = lattice[..., dim]
    activations = (activations - activations.min()) / (activations.ptp() + 1e-8)

    # === Top-k 中心（Torus-aware）===
    flat_act = activations.ravel()
    top_indices = np.argpartition(flat_act, -topk_points)[-topk_points:]
    top_y, top_x = np.unravel_index(top_indices, activations.shape)
    top_weights = flat_act[top_indices]

    theta_x = 2 * np.pi * top_x / W
    theta_y = 2 * np.pi * top_y / H
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)

    mean_x = np.angle(np.average(x_complex, weights=top_weights)) % (2 * np.pi)
    mean_y = np.angle(np.average(y_complex, weights=top_weights)) % (2 * np.pi)
    topk_x = mean_x * W / (2 * np.pi)
    topk_y = mean_y * H / (2 * np.pi)
    center_x = int(round(topk_x)) % W
    center_y = int(round(topk_y)) % H

    # === BMU ===
    bmu_y, bmu_x = np.unravel_index(np.argmax(activations), activations.shape)

    # === Torus 中心 ===
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    theta_x = 2 * np.pi * x_coords / W
    theta_y = 2 * np.pi * y_coords / H
    x_complex = np.exp(1j * theta_x)
    y_complex = np.exp(1j * theta_y)
    total_weight = activations.sum()
    mean_x = (x_complex * activations).sum() / total_weight
    mean_y = (y_complex * activations).sum() / total_weight
    torus_x = (np.angle(mean_x) % (2 * np.pi)) * W / (2 * np.pi)
    torus_y = (np.angle(mean_y) % (2 * np.pi)) * H / (2 * np.pi)

    # === grid_map ===
    grid_map = defaultdict(list)
    for (x, y), dist, word in mapped:
        grid_map[(x, y)].append((dist, word))

    # === 构建视图 ===
    zoom_half = zoom_size // 2
    view = np.zeros((zoom_size, zoom_size))
    text_map = [[[] for _ in range(zoom_size)] for _ in range(zoom_size)]

    for i in range(zoom_size):
        for j in range(zoom_size):
            src_x = (center_x - zoom_half + i) % W
            src_y = (center_y - zoom_half + j) % H
            view[j, i] = activations[src_y, src_x]

            wordlist = sorted(grid_map.get((src_x, src_y), []))[:max_words_per_cell]
            text_map[j][i] = [w for _, w in wordlist]

    # === 可视化 ===
    plt.figure(figsize=(40, 40))
    ax = plt.gca()
    plt.imshow(view, origin='lower', cmap=cmap,
               extent=(0, zoom_size, 0, zoom_size),
               aspect='equal', zorder=0)

    for j in range(zoom_size):
        for i in range(zoom_size):
            words = text_map[j][i]
            if words:
                label = "\n".join(words)
                word_count = len(words)
                scale = min(1.5, max(0.25, max_words_per_cell / max(1, word_count)))
                dynamic_fontsize = fontsize * scale
                plt.text(i + 0.5, j + 0.5, label,
                         fontsize=15, ha='center', va='center',
                         color='black', zorder=2)

    # ⭐ Top-k 中心
    plt.plot(zoom_half + 0.5, zoom_half + 0.5, '*', color='gold', markersize=12, label='Top-k Center', zorder=5)

    # 🔴 BMU
    dx = (bmu_x - center_x) % W
    dy = (bmu_y - center_y) % H
    if dx <= zoom_half or dx >= W - zoom_half:
        if dy <= zoom_half or dy >= H - zoom_half:
            bx = (zoom_half + (bmu_x - center_x)) % zoom_size
            by = (zoom_half + (bmu_y - center_y)) % zoom_size
            ax.add_patch(Rectangle((bx, by), 1, 1, edgecolor='red', facecolor='none', linewidth=2))
            plt.text(bx + 0.5, by + 0.5, 'BMU', ha='center', va='center', fontsize=6, color='red', zorder=3)

    # 🔵 Torus 中心
    dx_t = (torus_x - center_x + W) % W
    dy_t = (torus_y - center_y + H) % H
    if dx_t <= zoom_half or dx_t >= W - zoom_half:
        if dy_t <= zoom_half or dy_t >= H - zoom_half:
            tx = (zoom_half + (torus_x - center_x)) % zoom_size
            ty = (zoom_half + (torus_y - center_y)) % zoom_size
            plt.plot(tx + 0.5, ty + 0.5, 'o', color='blue', markersize=8, label='Torus Center', zorder=4)

    # === 标题（从 id_dict 获取） ===
    if id_dict and dim in id_dict:
        raw_title = id_dict[dim]
        wrapped = textwrap.fill(raw_title, width=max_chars)
        title_str = f"Dim {dim}: {wrapped}"
    else:
        title_str = f"Dim {dim}"
    plt.title(title_str, fontsize=30)

    # === 图设置 ===
    plt.xlim(0, zoom_size)
    plt.ylim(0, zoom_size)
    plt.xticks([]); plt.yticks([])
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"BMU:        ({bmu_x}, {bmu_y})")
    print(f"Torus ctr:  ({torus_x:.2f}, {torus_y:.2f})")
    print(f"Top-{topk_points} ctr: ({topk_x:.2f}, {topk_y:.2f}) — centered")


import textwrap

def find_and_visualize_similar_dimensions(
    dim, lattice, mapped,
    topk_points=20, zoom_size=20, cmap="Purples",
    max_words_per_cell=3, fontsize=30, top_n=4,
    id_dict=None, max_chars=40
):
    H, W, D = lattice.shape
    if not (0 <= dim < D):
        print(f"Dimension {dim} is out of bounds.")
        return

    # === 标准化原始维度激活（用于相似度计算）===
    base = lattice[..., dim].ravel()
    base = (base - base.mean()) / (base.std() + 1e-8)

    # === 遍历所有其他维度计算相似度（余弦相似度）===
    similarities = []
    for d in range(D):
        if d == dim:
            continue
        other = lattice[..., d].ravel()
        other = (other - other.mean()) / (other.std() + 1e-8)
        sim = np.dot(base, other) / (np.linalg.norm(base) * np.linalg.norm(other) + 1e-8)
        similarities.append((sim, d))

    similarities.sort(reverse=True)
    top_dims = similarities[:top_n]

    # === 显示最相似的维度 ===
    print(f"\n🎯 Target dimension: {dim}")
    print(f"🔍 Top-{top_n} most similar dimensions:")
    for rank, (score, d) in enumerate(top_dims, 1):
        print(f"{rank}. Dimension {d} — Similarity: {score:.4f}")

    def get_title(d):
        if id_dict and d in id_dict:
            raw_title = id_dict[d]
            wrapped = textwrap.fill(raw_title, width=max_chars)
            return f"Dim {d}: {wrapped}"
        else:
            return f"Dim {d}"

    # === 可视化：原始维度 ===
    print(f"\n📌 Visualizing original dimension {dim} (target)")
    visualize_single_dimension_activation(
        dim=dim,
        lattice=lattice,
        mapped=mapped,
        topk_points=topk_points,
        zoom_size=zoom_size,
        cmap=cmap,
        max_words_per_cell=max_words_per_cell,
        fontsize=fontsize,
        id_dict=id_dict,             # ✅ 新加这行
        max_chars=max_chars          # ✅ 标题换行宽度
    )


    # === 可视化：相似维度 ===
    for rank, (score, d) in enumerate(top_dims, 1):
        print(f"\n📊 Visualizing dimension {d} (rank {rank}) — Similarity: {score:.4f}")
        visualize_single_dimension_activation(
            dim=d,
            lattice=lattice,
            mapped=mapped,
            topk_points=topk_points,
            zoom_size=zoom_size,
            cmap=cmap,
            max_words_per_cell=max_words_per_cell,
            fontsize=fontsize,
            id_dict=id_dict,
            max_chars=max_chars
        )

def find_and_visualize_similar_words_by_activation(
    word, vocab, vectors, lattice, mapped,
    top_n=4,
    som_size=(30, 30),
    cmap='Oranges',
    highlight_color='red',
    max_words_per_cell=3,
    fontsize=6,
    max_chars=40
):
    if word not in vocab:
        print(f"Word '{word}' not in vocab.")
        return

    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape

    # === 当前词的激活图 ===
    base_activation = -np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    base_activation = (base_activation - base_activation.mean()) / (base_activation.std() + 1e-8)
    base_flat = base_activation.ravel()

    # === 计算所有其他词向量的激活分布相似度（余弦）===
    similarities = []
    for i, other_vector in enumerate(vectors):
        if i == idx:
            continue
        other_activation = -np.linalg.norm(lattice - other_vector.reshape(1, 1, -1), axis=2)
        other_activation = (other_activation - other_activation.mean()) / (other_activation.std() + 1e-8)
        sim = np.dot(base_flat, other_activation.ravel()) / (np.linalg.norm(base_flat) * np.linalg.norm(other_activation.ravel()) + 1e-8)
        similarities.append((sim, i))

    similarities.sort(reverse=True)
    top_similar = similarities[:top_n]

    # === 打印最相似的单词 ===
    print(f"\n🎯 Target word: '{word}'")
    print(f"🔍 Top-{top_n} most similar activation maps:")
    for rank, (score, i) in enumerate(top_similar, 1):
        print(f"{rank}. {vocab[i]} — Similarity: {score:.4f}")

    # === 可视化自身激活图 ===
    print(f"\n📌 Visualizing original word '{word}'")
    visualize_activation_map_with_words_for_word_v3(
        word=word,
        vocab=vocab,
        vectors=vectors,
        lattice=lattice,
        mapped=mapped,
        som_size=som_size,
        cmap=cmap,
        highlight_color=highlight_color,
        max_words_per_cell=max_words_per_cell,
        fontsize=fontsize,
        max_chars=max_chars
    )

    # === 可视化相似单词激活图 ===
    for rank, (score, i) in enumerate(top_similar, 1):
        sim_word = vocab[i]
        print(f"\n📊 Visualizing word '{sim_word}' (rank {rank}) — Similarity: {score:.4f}")
        visualize_activation_map_with_words_for_word_v3(
            word=sim_word,
            vocab=vocab,
            vectors=vectors,
            lattice=lattice,
            mapped=mapped,
            som_size=som_size,
            cmap=cmap,
            highlight_color=highlight_color,
            max_words_per_cell=max_words_per_cell,
            fontsize=fontsize,
            max_chars=max_chars
        )


def find_top_similar_words_by_activation_exclude_gods(
    word, vocab, vectors, lattice, god_names, top_n=50
):
    if word not in vocab:
        print(f"Word '{word}' not found in vocab.")
        return []

    idx = vocab.index(word)
    vector = vectors[idx]
    H, W, D = lattice.shape

    # === 当前词的激活图（负欧氏距离）===
    base_activation = -np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)
    base_activation = (base_activation - base_activation.mean()) / (base_activation.std() + 1e-8)
    base_flat = base_activation.ravel()

    # === 相似度计算（激活图的余弦相似度）===
    similarities = []
    for i, other_vector in enumerate(vectors):
        other_word = vocab[i]
        normalized_god_names = set(w.strip().lower() for w in god_names)
        if other_word.lower() in normalized_god_names or other_word == word:
            continue

        other_activation = -np.linalg.norm(lattice - other_vector.reshape(1, 1, -1), axis=2)
        other_activation = (other_activation - other_activation.mean()) / (other_activation.std() + 1e-8)
        other_flat = other_activation.ravel()

        sim = np.dot(base_flat, other_flat) / (np.linalg.norm(base_flat) * np.linalg.norm(other_flat) + 1e-8)
        similarities.append((sim, other_word))

    # 排序并返回前 top_n 个
    similarities.sort(reverse=True)
    top_results = similarities[:top_n]

    return top_results

from tqdm import tqdm

def build_activation_map_cache(vocab, vectors, lattice, normalize=True, flatten=True, verbose=True):
    """
    为每个词构建其在 SOM 上的激活图缓存。

    参数：
    - vocab: 词表（list of str）
    - vectors: 词向量 (shape: [N, D])
    - lattice: SOM 网格 (shape: [H, W, D])
    - normalize: 是否对每张激活图进行标准化（均值为 0，方差为 1）
    - flatten: 是否将激活图 reshape 成一维数组
    - verbose: 是否显示进度条

    返回：
    - dict: { word: activation_vector (flattened or 2D) }
    """

    H, W, D = lattice.shape
    activation_cache = {}

    iterator = tqdm(zip(vocab, vectors), total=len(vocab), desc="Caching activations") if verbose else zip(vocab, vectors)

    for word, vector in iterator:
        activation = -np.linalg.norm(lattice - vector.reshape(1, 1, -1), axis=2)

        if normalize:
            activation = (activation - activation.mean()) / (activation.std() + 1e-8)

        if flatten:
            activation = activation.ravel()

        activation_cache[word] = activation

    return activation_cache

def find_similar_words_by_activation_from_cache_for_god_names(
    god_names, activation_cache, top_n=50
):
    """
    针对 god_names 中的每个词，查找激活图分布最相似的前 top_n 个词（不包含其它神名）

    参数：
    - god_names: List[str] — 原始神名词表（不论大小写）
    - activation_cache: dict[str, np.ndarray] — 缓存好的激活图（flattened）
    - top_n: 返回的相似词数量

    返回：
    - dict[str, List[(similarity, word)]]: 每个神名 → 相似词及相似度
    """

    # 标准化神名为小写
    god_names_lower = set(name.strip().lower() for name in god_names)
    vocab = list(activation_cache.keys())

    # 检查词是否存在于缓存中
    existing_gods = [w for w in vocab if w.lower() in god_names_lower]
    results = {}

    for god_word in existing_gods:
        base = activation_cache[god_word]
        norm_base = base / (np.linalg.norm(base) + 1e-8)

        similarities = []
        for other_word, other_activation in activation_cache.items():
            if other_word == god_word or other_word.lower() in god_names_lower:
                continue
            norm_other = other_activation / (np.linalg.norm(other_activation) + 1e-8)
            sim = np.dot(norm_base, norm_other)
            similarities.append((sim, other_word))

        similarities.sort(reverse=True)
        results[god_word] = similarities[:top_n]

    return results

def save_similarity_results_expanded_csv(similar_map, output_path='similar_words_expanded.csv', god_order=None):
    """
    保存相似词结果为：每行一个神名，其后交替列出相似词和相似度。
    支持按照指定的 god_name 顺序输出。

    参数：
    - similar_map: dict[str, List[(similarity: float, word: str)]]
    - output_path: 文件保存路径
    - god_order: Optional[List[str]] 指定神名输出顺序（不区分大小写）
    """
    with open(output_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # 可选：写入标题（最多支持 N 个相似词）
        max_len = max(len(sim_list) for sim_list in similar_map.values())
        header = ['god_name']
        for i in range(1, max_len + 1):
            header.extend([f'word_{i}', f'score_{i}'])
        writer.writerow(header)

        # 遍历顺序：来自原始列表，统一 lowercase 映射
        if god_order is None:
            god_order = list(similar_map.keys())

        # 建立小写映射字典
        lowercase_map = {k.lower(): k for k in similar_map.keys()}

        for raw_name in god_order:
            key = lowercase_map.get(raw_name.lower())
            if key is None:
                continue  # 忽略不在结果中的名字
            sim_list = similar_map[key]
            row = [key]
            for sim, word in sim_list:
                row.extend([word, round(sim, 4)])
            writer.writerow(row)

    print(f"✅ Saved expanded similarity results to: {output_path}")


import numpy as np
import pandas as pd
import csv

def print_most_similar_and_dissimilar_by_activation_cached(
    input, activation_cache, vocab=None, id_dict=None, god_names=None, top_n=5
):
    """
    使用已有的 activation_cache，打印与输入维度/词的最相似和最不相似的前 top_n 项。
    - input: 可以是词 (str)，也可以是维度索引 (int)
    - activation_cache: 词或维度 → 激活图（已 flatten 且 normalize）
    - vocab: 如果 input 是词，必须提供词表
    - id_dict: 如果 input 是维度，提供 title 映射
    - god_names: 可选，包含要排除的神名（不区分大小写）
    - top_n: 前几个相似 / 不相似的项
    """

    # 预处理 god_names（统一为小写 set）
    god_name_set = set(w.lower() for w in god_names) if god_names else set()

    if isinstance(input, int):  # 输入是维度
        if input not in activation_cache:
            print(f"Dimension {input} not found in cache.")
            return

        base = activation_cache[input]
        similarities = []

        for d, vec in activation_cache.items():
            if d == input or isinstance(d, str) and d.lower() in god_name_set:
                continue
            sim = np.dot(base, vec) / (np.linalg.norm(base) * np.linalg.norm(vec) + 1e-8)
            similarities.append((sim, d))

        similarities.sort(reverse=True)
        top_sim = similarities[:top_n]
        bottom_sim = similarities[-top_n:]

        print(f"\n🎯 Target dimension: {input}")
        if id_dict and input in id_dict:
            print(f"   Title: {id_dict[input]}")
        print(f"\n🔍 Top-{top_n} most similar dimensions (by activation distribution):")
        for rank, (score, d) in enumerate(top_sim, 1):
            title = id_dict[d] if id_dict and d in id_dict else "(no title)"
            print(f"{rank}. Dim {d} — Similarity: {score:.4f} — {title}")

        print(f"\n🔻 Top-{top_n} most dissimilar dimensions:")
        for rank, (score, d) in enumerate(bottom_sim, 1):
            title = id_dict[d] if id_dict and d in id_dict else "(no title)"
            print(f"{rank}. Dim {d} — Similarity: {score:.4f} — {title}")

    elif isinstance(input, str):  # 输入是词
        if input not in activation_cache:
            print(f"Word '{input}' not found in activation cache.")
            return
        if vocab is None:
            print("Vocab must be provided when input is a word.")
            return

        base = activation_cache[input]
        similarities = []

        for other_word, vec in activation_cache.items():
            if other_word == input:
                continue
            if isinstance(other_word, str) and other_word.lower() in god_name_set:
                continue
            sim = np.dot(base, vec) / (np.linalg.norm(base) * np.linalg.norm(vec) + 1e-8)
            similarities.append((sim, other_word))

        similarities.sort(reverse=True)
        top_sim = similarities[:top_n]
        bottom_sim = similarities[-top_n:]

        print(f"\n🎯 Target word: '{input}'")
        print(f"\n🔍 Top-{top_n} most similar words (by activation distribution):")
        for rank, (score, w) in enumerate(top_sim, 1):
            print(f"{rank}. {w} — Similarity: {score:.4f}")

        print(f"\n🔻 Top-{top_n} most dissimilar words:")
        for rank, (score, w) in enumerate(bottom_sim, 1):
            print(f"{rank}. {w} — Similarity: {score:.4f}")

    else:
        print("Input must be a word (str) or dimension index (int).")



from tqdm import tqdm

def build_dimension_activation_cache(lattice, normalize=True, flatten=True, verbose=True):
    """
    为每个维度构建其在 SOM 上的激活图缓存。

    参数：
    - lattice: SOM 网格，shape: [H, W, D]
    - normalize: 是否标准化（均值为 0，方差为 1）
    - flatten: 是否将激活图变为一维数组
    - verbose: 是否显示进度条

    返回：
    - dict: { dim_index: activation_vector }
    """
    H, W, D = lattice.shape
    dim_activation_cache = {}

    iterator = tqdm(range(D), desc="Caching dimension activations") if verbose else range(D)

    for d in iterator:
        activation = lattice[:, :, d]

        if normalize:
            activation = (activation - activation.mean()) / (activation.std() + 1e-8)

        if flatten:
            activation = activation.ravel()

        dim_activation_cache[d] = activation

    return dim_activation_cache

import numpy as np

def find_similar_and_dissimilar_gods_by_vector(
    word, vocab, vectors, god_names, top_n=5
):
    """
    返回输入词向量与 god_names 中的词最相似/最不相似的 top_n 个结果（基于原始向量余弦相似度）

    参数：
    - word: 输入词（str）
    - vocab: 所有词的列表
    - vectors: 所有词的向量（与 vocab 对应）
    - god_names: 要比对的神名词（列表，可大小写不敏感）
    - top_n: 返回前几个相似和不相似的

    返回：
    - top_similar: [(word, similarity)] 最相似的前 top_n 个神名
    - bottom_similar: [(word, similarity)] 最不相似的前 top_n 个神名
    """
    word_lower = word.lower()
    vocab_lower = [w.lower() for w in vocab]

    if word_lower not in vocab_lower:
        print(f"Word '{word}' not found in vocab.")
        return [], []

    idx = vocab_lower.index(word_lower)
    vec = vectors[idx]
    vec = vec / (np.linalg.norm(vec) + 1e-8)

    god_names_cleaned = [g.strip().lower() for g in god_names]
    similarities = []

    for i, w in enumerate(vocab):
        w_clean = w.lower()
        if w_clean == word_lower:
            continue
        if w_clean in god_names_cleaned:
            other_vec = vectors[i]
            other_vec = other_vec / (np.linalg.norm(other_vec) + 1e-8)
            sim = np.dot(vec, other_vec)
            similarities.append((w, sim))

    if not similarities:
        print("No god names matched in vocab.")
        return [], []

    similarities.sort(key=lambda x: -x[1])  # 降序排列
    top_similar = similarities[:top_n]
    bottom_similar = similarities[-top_n:]

    return top_similar, bottom_similar



def find_similar_and_dissimilar_gods_by_vector_filtered(
    word, vocab, vectors, god_names, top_n=5
):
    """
    返回输入词向量与 god_names 中的词最相似/最不相似的 top_n 个结果（排除相似度为 0 的）

    参数：
    - word: 输入词（str）
    - vocab: 所有词的列表
    - vectors: 所有词的向量（与 vocab 对应）
    - god_names: 要比对的神名词（列表，可大小写不敏感）
    - top_n: 返回前几个相似和不相似的

    返回：
    - top_similar: [(word, similarity)] 最相似的前 top_n 个神名
    - bottom_similar: [(word, similarity)] 最不相似的前 top_n 个神名（过滤掉相似度为 0）
    """
    word_lower = word.lower()
    vocab_lower = [w.lower() for w in vocab]

    if word_lower not in vocab_lower:
        print(f"❌ Word '{word}' not found in vocab.")
        return [], []

    idx = vocab_lower.index(word_lower)
    vec = vectors[idx]
    vec = vec / (np.linalg.norm(vec) + 1e-8)

    god_names_cleaned = [g.strip().lower() for g in god_names]
    similarities = []

    for i, w in enumerate(vocab):
        w_clean = w.lower()
        if w_clean == word_lower:
            continue
        if w_clean in god_names_cleaned:
            other_vec = vectors[i]
            other_vec = other_vec / (np.linalg.norm(other_vec) + 1e-8)
            sim = np.dot(vec, other_vec)
            if sim != 0.0:
                similarities.append((w, sim))

    if not similarities:
        print("⚠️ No matching god names with non-zero similarity found.")
        return [], []

    similarities.sort(key=lambda x: -x[1])  # 降序排列
    top_similar = similarities[:top_n]
    bottom_similar = similarities[-top_n:]

    return top_similar, bottom_similar
