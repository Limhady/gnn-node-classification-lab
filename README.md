# gnn-node-classification-lab

`gnn-node-classification-lab` is a lightweight teaching project for understanding the basic workflow of graph neural networks. It uses a small synthetic graph to demonstrate how Graph Convolutional Networks (GCNs) aggregate neighbor information for node classification.

The project is intentionally simple and does not depend on PyTorch Geometric. The GCN layer is implemented directly with PyTorch matrix operations, making the core idea easier to inspect and modify.

## 1. 项目简介

本项目用于演示图神经网络中的节点分类任务。学生可以通过一个小型合成图理解以下问题：

- 图结构如何表示为邻接矩阵；
- 节点特征如何与图结构共同参与训练；
- GCN 如何完成邻居信息聚合；
- 图结构扰动如何影响节点分类效果。

项目适合作为图机器学习、人工智能安全、数据挖掘、机器学习基础课程中的动手实验。

## 2. 教学目标

完成本实验后，学生应能够理解：

1. 图数据中的节点、边、特征、标签等基本概念；
2. 邻接矩阵归一化在 GCN 中的作用；
3. GCN 的基本传播形式；
4. 训练集、验证集、测试集在节点分类任务中的划分方式；
5. 随机增加噪声边或删除边对分类性能的影响。

## 3. 工程结构

```text
gnn-node-classification-lab/
├── README.md
├── requirements.txt
├── config.py
├── graph_data.py
├── gcn_layer.py
├── model.py
├── train.py
├── visualize.py
├── edge_perturbation_demo.py
├── results/
│   └── .gitkeep
├── figures/
│   └── .gitkeep
└── .gitignore
```

## 4. 快速开始

安装依赖：

```bash
pip install -r requirements.txt
```

运行基础节点分类实验：

```bash
python train.py
```

运行图结构扰动实验：

```bash
python edge_perturbation_demo.py
```

生成图结构可视化：

```bash
python visualize.py
```

运行后，实验结果会输出到 `results/`，图像会保存到 `figures/`。

## 5. 实验原理

GCN 的核心思想是将一个节点自身的特征与邻居节点的特征进行聚合。一个简化的两层 GCN 可表示为：

```text
H1 = ReLU(A_norm X W0)
Y  = softmax(A_norm H1 W1)
```

其中：

- `X` 表示节点特征矩阵；
- `A_norm` 表示归一化后的邻接矩阵；
- `W0` 和 `W1` 是可训练参数；
- `Y` 表示每个节点的类别预测结果。

本项目中，`gcn_layer.py` 直接实现了图卷积层，便于学生查看每一步矩阵计算。

## 6. 实验内容

本项目包含三个基础实验：

### 6.1 基础节点分类实验

运行：

```bash
python train.py
```

该实验会自动构造一个小型社区图，并训练一个两层 GCN 进行节点分类。

### 6.2 图结构可视化实验

运行：

```bash
python visualize.py
```

该实验会将合成图绘制出来，不同类别节点使用不同标记，便于观察图结构与节点标签之间的关系。

### 6.3 边扰动实验

运行：

```bash
python edge_perturbation_demo.py
```

该实验会比较原始图、随机删除边后的图、随机增加噪声边后的图在节点分类任务上的表现，帮助学生理解图结构质量对 GNN 的影响。

## 7. 适用范围与说明

本项目是教学演示工程，关注 GCN 节点分类的基础原理验证，不是生产级图学习框架。

为了便于教学，本项目做了如下简化：

- 使用合成小型图数据；
- 不依赖 PyTorch Geometric 等高级图学习框架；
- 不涉及大规模图采样、分布式训练或复杂图攻击防御；
- 边扰动实验仅用于直观观察，不代表完整图对抗攻击研究。

## 8. 项目声明

**Project Name:** gnn-node-classification-lab  
**Project Authors:** Zhi Li, Tianxin Liu, Bingbin Ye  
**Affiliation:** College of Cyber Security, Jinan University  
**作者单位：** 暨南大学网络空间安全学院

This project is developed as a lightweight teaching and hands-on learning tool for understanding the basic workflow of Graph Convolutional Networks in graph machine learning. It is intended for undergraduate and graduate students to conduct simple verification experiments on node classification and graph structure learning principles.
