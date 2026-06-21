import torch
import numpy as np
from torch.utils.data import Sampler, Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

class IntervalDistributedSampler(DistributedSampler):
    def __init__(self, dataset, labels, num_bins=10, bin_range=(0.0, 1.0), 
                 num_replicas=None, rank=None, shuffle=True, seed=30, replacement=True):
        """
        基于标签区间的分布式重采样器
        
        Args:
            dataset: 数据集
            labels: 连续标签值列表
            num_bins: 区间数量（默认10个）
            bin_range: 区间范围（默认[0,1]）
            num_replicas: 分布式进程数
            rank: 当前进程ID
            shuffle: 是否打乱数据
            seed: 随机种子
            replacement: 是否允许重复采样
        """
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed)
        self.labels = np.array(labels)
        self.num_bins = num_bins
        self.bin_range = bin_range
        self.replacement = replacement
        
        # 计算每个样本的区间
        self.bins = np.linspace(bin_range[0], bin_range[1], num_bins + 1)
        self.bin_indices = np.digitize(self.labels, self.bins) - 1
        self.bin_indices = np.clip(self.bin_indices, 0, num_bins - 1)  # 处理边界情况
        
        # 计算每个区间的样本索引
        self.bin_samples = {i: [] for i in range(num_bins)}
        for idx, bin_idx in enumerate(self.bin_indices):
            self.bin_samples[bin_idx].append(idx)
            
        # 记录每个区间的样本数量
        self.bin_counts = {i: len(indices) for i, indices in self.bin_samples.items()}
        
    def __iter__(self):
        # 设置随机种子，确保不同epoch结果不同
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
            
        # 为当前进程分配数据
        if self.num_replicas > 1:
            # 如果数据集大小不能被进程数整除，则添加额外样本
            indices += indices[:(self.total_size - len(indices))]
            assert len(indices) == self.total_size
            
            # 分配给当前进程的样本
            indices = indices[self.rank:self.total_size:self.num_replicas]
            assert len(indices) == self.num_samples
        
        # 对当前进程的数据按区间进行重采样
        if self.replacement:
            # 计算每个区间的目标样本数
            samples_per_bin = max(self.bin_counts.values())
            
            # 对每个区间进行过采样
            resampled_indices = []
            for bin_idx in range(self.num_bins):
                bin_indices = [idx for idx in indices if self.bin_indices[idx] == bin_idx]
                
                if len(bin_indices) > 0:
                    # 有放回采样至目标数量
                    resampled = np.random.choice(
                        bin_indices, 
                        size=min(samples_per_bin, len(bin_indices)), 
                        replace=self.replacement
                    )
                    resampled_indices.extend(resampled)
            
            # 打乱重采样后的索引
            if self.shuffle:
                np.random.shuffle(resampled_indices)
                
            # 确保样本数量与原始分配相同
            if len(resampled_indices) > self.num_samples:
                resampled_indices = resampled_indices[:self.num_samples]
            elif len(resampled_indices) < self.num_samples:
                # 如果不足，从原始分配中补充
                for idx in indices:
                    if idx not in resampled_indices:
                        resampled_indices.append(idx)
                        if len(resampled_indices) >= self.num_samples:
                            break
            
            return iter(resampled_indices)
        else:
            # 无放回采样（保持原始数据分布，但在区间内平衡）
            return iter(indices)
    
    def __len__(self):
        return self.num_samples

# 使用示例
class ContinuousRegressionDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# 验证采样效果
def check_sampling_distribution(loader, sampler, bins=10, label_range=(0.0, 1.0)):
    """检查采样后的数据分布"""
    all_labels = []
    
    for _, labels in loader:
        all_labels.extend(labels.numpy())
    
    # 计算区间分布
    hist, _ = np.histogram(all_labels, bins=bins, range=label_range)
    print(f"原始区间分布: {[len(sampler.bin_samples[i]) for i in range(bins)]}")
    print(f"采样后区间分布: {hist.tolist()}")
    print(f"区间比例: {[round(h/sum(hist), 2) for h in hist]}")

if __name__ == "__main__":

    # 模拟数据（标签在[0,1]之间，但分布不均匀）
    X = torch.randn(1000, 10)
    y = torch.cat([
        torch.rand(400) * 0.1,      
        torch.rand(200) * 0.1 + 0.1,
        torch.rand(200) * 0.1 + 0.2,
        torch.rand(100) * 0.3 + 0.3,
        torch.rand(100) * 0.4 + 0.6
    ])

    dataset = ContinuousRegressionDataset(X, y)

    # 初始化分布式环境（实际使用时需要）
    world_size = 2  # 假设有2个进程
    rank = 0        # 当前进程ID

    # 创建区间分布式采样器
    sampler = IntervalDistributedSampler(
        dataset, 
        labels=y.numpy(), 
        num_bins=10, 
        bin_range=(0.0, 1.0),
        num_replicas=world_size, 
        rank=rank, 
        shuffle=True,
        replacement=True  # 允许重复采样以平衡区间
    )

    # 创建DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=32, 
        sampler=sampler,
        num_workers=4
    )
    # 在训练循环中调用
    for epoch in range(3):
        sampler.set_epoch(epoch)
        print(f"\nEpoch {epoch+1}:")
        check_sampling_distribution(dataloader, sampler)
        
        # 训练代码...

class RegressionGroupSampler(Sampler):
    """
    针对回归任务的分组权重采样器
    将连续标签按间隔分组，为每个组分配权重以平衡采样
    """
    def __init__(self, dataset, label_range=(0, 10), interval=1, replacement=True, 
                 num_samples=None, min_weight=0, max_weight=2.0):
        """
        Args:
            dataset: 数据集，每个样本返回 (数据, 标签)
            label_range: 标签范围 (min_label, max_label)
            interval: 分组间隔
            replacement: 是否允许重复采样
            num_samples: 采样的总样本数
            min_weight: 最小权重，用于样本数为0的组
            max_weight: 最大权重，防止权重过大
        """
        self.dataset = dataset
        self.replacement = replacement
        self.interval = interval
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.min_label, self.max_label = label_range
        
        # 计算组数和组边界
        self.num_groups = int((self.max_label - self.min_label) / self.interval) + 1
        self.group_bins = np.arange(self.min_label, self.max_label + self.interval, self.interval)
        
        # 获取所有样本的标签
        self.labels = []
        for i in range(len(dataset.data)):
            label = dataset.data[i]["label"]
            self.labels.append(label)
        self.labels = np.array(self.labels)
        
        # 确定每个样本所属的组
        self.group_indices = np.digitize(self.labels, self.group_bins) - 1
        
        # 计算每个组的样本数量
        self.group_counts = np.bincount(self.group_indices, minlength=self.num_groups)
        
        # 计算每个组的权重（改进版，处理样本数为0的情况）
        self.group_weights = self._calculate_weights()
        
        # 为每个样本分配权重
        self.weights = torch.tensor([
            self.group_weights[group_idx] for group_idx in self.group_indices
        ], dtype=torch.double)
        
        # 设置采样数量
        self.num_samples = len(self.dataset.data) if num_samples is None else num_samples
        
        # 打印分组信息
        self._print_group_info()

    def _calculate_weights(self):
        """计算组权重，处理样本数为0的情况"""
        group_weights = np.zeros(self.num_groups, dtype=np.float64)
        
        # 找出有样本的组
        non_zero_groups = self.group_counts > 0
        zero_groups = self.group_counts == 0
        
        if np.any(non_zero_groups):
            # 对有样本的组计算基础权重（与样本数量成反比）
            base_weights = len(self.dataset.data) / (self.num_groups * self.group_counts[non_zero_groups])
            
            # 限制权重范围，防止过大或过小
            base_weights = np.clip(base_weights, self.min_weight, self.max_weight)
            
            # 归一化权重（可选，使权重之和为1）
            base_weights = base_weights / np.sum(base_weights) * np.sum(non_zero_groups)
            
            # 赋值给有样本的组
            group_weights[non_zero_groups] = base_weights
        
        # 处理无样本的组
        if np.any(zero_groups):
            # 可以选择：
            # 1. 赋予最小权重（不采样这些组，因为它们本来就没有样本）
            # 2. 或者根据相邻组的权重进行插值
            group_weights[zero_groups] = self.min_weight
        
        return group_weights

    def _print_group_info(self):
        """打印分组信息，包括样本数和权重"""
        print(f"分组信息: 共 {self.num_groups} 组，间隔为 {self.interval}")
        for i in range(self.num_groups):
            count = self.group_counts[i]
            weight = self.group_weights[i]
            range_str = f"{self.group_bins[i]}~{self.group_bins[i+1] if i < len(self.group_bins)-1 else None}"
            if count == 0:
                print(f"组 {i} [{range_str}): 无样本，权重 {weight:.4f} (处理后)")
            else:
                print(f"组 {i} [{range_str}): {count} 个样本，权重 {weight:.4f}")

    def __iter__(self):
        # 根据权重进行随机采样
        indices = torch.multinomial(
            self.weights, 
            self.num_samples, 
            replacement=self.replacement
        ).tolist()
        return iter(indices)

    def __len__(self):
        return self.num_samples
