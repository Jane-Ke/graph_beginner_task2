# 节点分类

实现要求：基于现有模型框架(DGL, Pytorch_geometric)实现图上的链路预测
-使用Cora, Citeseer数据集
-测试GCN, GAT, GraphSAGE, GIN模型
-利用框架自带的Sampler采样子图进行训练，并与全图训练进行性能和运行时间的对比


## 数据预处理

与实验一中的相同，此处直接沿用

## 模型实现

任务要求实现GCN, GAT, GraphSAGE, GIN模型，在任务一中已经实现，此处直接沿用。

## 实验环境

本实验在个人笔记本上进行，所用的硬件和软件信息如下：

- 处理器：Intel® Core™ Ultra 9 275HX
- GPU：NVIDIA® GeForce® RTX™ 5070 Ti Laptop
- 操作系统：Ubuntu 25.04
- Python版本：3.10.18
- PyTorch版本： 2.7.1+cu128

## 模型训练

训练结果的对比图见pic文件夹下的图片，在Citeseer数据集上的对比结果如下：
![Citeseer数据集训练结果](pic/Citeseer_comparison.png)
在Cora数据集上的对比结果如下：
![Cora数据集训练结果](pic/Cora_comparison.png)  
可以看出，使用子图采样训练的方法在两个数据集的测试集上都取得了更高的准确率，但是运行时间却比全图训练更长。
我认为这可能是图规模较小的情况下，采样开销大于训练数据量减小所节约的开销。
下图是GraphSAGE模型在CiteSeer数据集上的损失函数曲线，其余曲线见pic文件夹下的图片:
![CiteSeer数据集GraphSAGE模型损失函数曲线](pic/Citeseer_GraphSAGE_training_curves.png)
从图中可以看出，在训练的100个epoch中，两种方法均收敛，但是子图采样的训练方法收敛速度更快，最终在测试集上的准确率也略高于全图训练方法。
# graph_beginner_task2
