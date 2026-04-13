import numpy as np


class EGPSO:
    def __init__(self, func, dim, pop_size=30, max_iter=100, w=0.8, c1=0.5, c2=0.5):
        self.func = func  # 目标函数（如模型准确率）
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w, self.c1, self.c2 = w, c1, c2

        # 初始化位置和速度
        self.X = np.random.rand(pop_size, dim)
        self.V = np.random.rand(pop_size, dim)
        self.pbest = self.X.copy()
        self.pbest_fit = np.array([float('-inf')] * pop_size)
        self.gbest_fit = float('-inf')

    def optimize(self):
        for t in range(self.max_iter):
            fits = np.array([self.func(x) for x in self.X])

            # 更新个体最优
            for i in range(self.pop_size):
                if fits[i] > self.pbest_fit[i]:
                    self.pbest_fit[i] = fits[i]
                    self.pbest[i] = self.X[i].copy()

            # 选取适应度前1%的粒子组成精英组 G [cite: 165]
            elite_num = max(1, int(self.pop_size * 0.01))
            elite_indices = np.argsort(fits)[-elite_num:]
            G = self.X[elite_indices]

            for i in range(self.pop_size):
                # 随机抽取精英组中的一个粒子作为参考点 [cite: 165]
                grand = G[np.random.randint(0, elite_num)]

                # 速度和位置更新公式 [cite: 166, 167]
                r1, r2 = np.random.rand(), np.random.rand()
                self.V[i] = (self.w * self.V[i] +
                             self.c1 * r1 * (self.pbest[i] - self.X[i]) +
                             self.c2 * r2 * (grand - self.X[i]))
                self.X[i] += self.V[i]
        return self.X[np.argmax(fits)]  # 返回最优超参数