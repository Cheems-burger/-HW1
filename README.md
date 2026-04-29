# -HW1 手工搭建三层神经网络
手工实现多层感知机（MLP），对 EuroSAT RGB 遥感图像进行 10 分类。 
实现了完整的训练、验证、测试流程，包含交叉熵损失、L2 正则化、SGD 优化器、学习率衰减、早停、网格搜索超参数调优，以及权重可视化、混淆矩阵、错例分析等功能。
## 环境依赖
- Python 3.8+
- numpy
- pillow
- scikit-learn
- matplotlib
- pandas
## 代码说明：
- data_loader.py	加载图像、归一化、展平、划分训练/验证/测试集
- mlp_model.py	MLP 模型定义（前向传播、反向传播、训练、保存/加载权重）
- hyperparam_search.py 网格搜索超参数
- train.py 使用最佳超参数训练最终模型，生成 best_model.npz 及训练历史
- visualize.py 实现可视化绘制损失曲线、准确率曲线、权重可视化、混淆矩阵、错例图
- 模型权重链接：https://drive.google.com/file/d/1zbdliBVQoLKAmSZnAj4nhRk10F-a-lQ7/view?usp=share_link
