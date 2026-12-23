# 深度学习与数学基础（DL & Math）

> 本专题用于长期沉淀跨方向通用的底层数学与深度学习工程知识：矩阵论、凸优化（ADMM / HQS / Proximal）、傅里叶与信号处理、PyTorch / CUDA 性能调优与数值计算细节。

## 规划中的常青主题
- 矩阵展开、Kronecker 积与张量分解速查表
- ADMM / HQS 交替优化框架推导与数值收敛性
- PyTorch 内存布局（contiguous / stride / einsum）与显存优化
- 2D-FFT 循环卷积与边界条件等价性验证

---

## 延伸参考博客与官方文档（精选）

<details class="il-fold">
<summary>点击展开：5 篇权威参考资源（按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与本专题的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Boyd et al. ADMM 经典专著（PDF）](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford | 凸优化、变量分裂与增广拉格朗日的权威基础读物 |
| 必读 | [Stanford Boyd 课程与讲义主页](https://stanford.edu/~boyd/) | Stephen Boyd | 检索 Convex Optimization 与 Proximal Algorithms 讲义 |
| 选读 | [CS231n 向量化求导与优化笔记](https://cs231n.github.io/) | Stanford | 用工程直觉连接矩阵微积分与神经网络反向传播 |
| 选读 | [SciPy fft2 与线性代数文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft2.html) | SciPy Docs | 傅里叶卷积定理与正交归一化的数值验证口径 |
| 选读 | [micrograd 自动微分极简实现](https://github.com/karpathy/micrograd) | Andrej Karpathy | 用 100 行代码把链式法则变成可运行直觉 |

</details>
