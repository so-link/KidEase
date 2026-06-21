import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import numpy as np
import os

# 设置中文显示
plt.rcParams["font.family"] = ["AR PL UKai CN"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def plot_tsne(
    data, 
    labels=None, 
    perplexity=30, 
    n_components=2, 
    random_state=42, 
    title="t-SNE Visualization", 
    figsize=(10, 8), 
    colormap='viridis', 
    show_legend=True, 
    s=50, 
    alpha=0.8,
    vmin=None,
    vmax=None
):
    """
    绘制t-SNE降维后的可视化图，并返回画布对象
    
    参数:
        data: 输入数据，形状为(n_samples, n_features)的numpy数组
        labels: 每个样本的标签，用于着色，形状为(n_samples,)，默认为None（所有点同色）
        perplexity: t-SNE的perplexity参数，通常在5-50之间
        n_components: 降维后的维度，通常为2（便于可视化）
        random_state: 随机种子，保证结果可复现
        title: 图表标题
        figsize: 图表大小，元组(宽, 高)
        colormap: 颜色映射名称，参考matplotlib的colormap
        show_legend: 是否显示图例（对离散标签有效）
        s: 散点大小
        alpha: 散点透明度
        vmin: 颜色映射的最小值，对于0~1范围可设为0
        vmax: 颜色映射的最大值，对于0~1范围可设为1
        
    返回:
        fig: matplotlib的Figure对象
        tsne_results: 降维后的结果，形状为(n_samples, n_components)
    """
    # 数据预处理：标准化
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    # 执行t-SNE降维
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        init='pca',  # 使用PCA初始化，更稳定
        learning_rate='auto'
    )
    tsne_results = tsne.fit_transform(data_scaled)
    
    # 创建画布和轴对象
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制散点图
    scatter = None
    if labels is not None:
        # 有标签时，按标签着色
        if len(np.unique(labels)) > 10:  # 较多不同值时视为连续标签
            scatter = ax.scatter(
                tsne_results[:, 0], 
                tsne_results[:, 1],
                c=labels,
                s=s,
                alpha=alpha,
                cmap=colormap,
                vmin=vmin,
                vmax=vmax
            )
            # 为连续标签添加颜色条
            cbar = fig.colorbar(scatter, ax=ax)
            cbar.set_label('Value', fontsize=12)
            show_legend = False  # 连续标签不显示图例
        else:  # 较少不同值时视为离散标签
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = (labels == label)
                ax.scatter(
                    tsne_results[mask, 0], 
                    tsne_results[mask, 1],
                    label=str(label),
                    s=s,
                    alpha=alpha
                )
    
    else:
        # 无标签时，所有点同色
        scatter = ax.scatter(
            tsne_results[:, 0], 
            tsne_results[:, 1],
            s=s,
            alpha=alpha,
            cmap=colormap
        )
    
    # 设置标题和坐标轴
    ax.set_title(title, fontsize=15)
    ax.set_xlabel('t-SNE Component 1', fontsize=12)
    ax.set_ylabel('t-SNE Component 2', fontsize=12)
    ax.grid(alpha=0.3)
    
    # 显示图例（如果需要）
    if show_legend:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    
    # 返回画布对象和tsne结果
    return fig, tsne_results

def tsne_feat_y(feat, y, save_path):
    fig,_ = plot_tsne(
        data=feat,
        labels=y,
        title="t-SNE 疼痛——特征分布",
        colormap='coolwarm',  # 0~1范围适合用冷暖色映射，如coolwarm、viridis
        show_legend=False,    # 连续值o不需要图例
        vmin=0,
        vmax=1
    )
    fig.savefig(os.path.join(save_path, "tsne_raw_feat&y.jpg"))

def tsne_feat_cluster(feat, cluster_labels, save_path):
    fig,_ = plot_tsne(
        data=feat,
        labels=cluster_labels,
        title="t-SNE 聚类——原始特征分布",
    )
    fig.savefig(os.path.join(save_path, "tsne_raw_feat&cluster.jpg"))

def tsne_feat_protype(feat, cluster_labels, save_path):
    fig,_ = plot_tsne(
        data=feat,
        labels=cluster_labels,
        title="t-SNE 聚类——原型特征分布",
    )
    fig.savefig(os.path.join(save_path, "tsne_pro_feat&cluster.jpg"))