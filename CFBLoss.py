class CFBLoss(nn.Module):
    def __init__(self, num_samples_list, gamma=2.0, lambda_scale=1.0, epsilon=1e-7):
        super(CFBLoss, self).init__()
        # 基于样本数量计算类别权重 alpha [cite: 158]
        # num_samples_list: [neg_samples, pos_samples]
        weights = [lambda_scale / (n + epsilon) for n in num_samples_list]
        self.alpha = torch.tensor(weights)
        self.gamma = gamma

    def forward(self, inputs, targets):
        # inputs: logits, targets: 0 or 1
        p = torch.sigmoid(inputs)[cite: 152]
        pt = targets * p + (1 - targets) * (1 - p)  # 模型对真实类别的预测概率 [cite: 156]

        # 获取对应类别的 alpha
        alpha_t = self.alpha.to(inputs.device)[targets.long()]

        # Focal Loss 计算 [cite: 160]
        loss = -alpha_t * (1 - pt) ** self.gamma * torch.log(pt + 1e-8)
        return loss.mean()