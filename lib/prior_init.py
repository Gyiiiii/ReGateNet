import torch


def circular_moving_average(x: torch.Tensor, window: int = 5) -> torch.Tensor:
    """
    对长度为 steps_per_day 的 1D 向量做循环滑动平均，减小噪声。
    x: (steps_per_day,)
    """
    if window <= 1:
        return x
    assert window % 2 == 1, "window 必须是奇数"
    radius = window // 2
    x_pad = torch.cat([x[-radius:], x, x[:radius]], dim=0)  # 循环补边
    kernel = torch.ones(1, 1, window, dtype=x.dtype) / window
    y = torch.conv1d(x_pad.view(1, 1, -1), kernel).view(-1)
    return y


@torch.no_grad()
def compute_s2f_prior_from_loader(
    train_loader,
    steps_per_day: int,
    speed_idx: int = 1,
    flow_idx: int = 0,
    tod_idx: int = 2,
    target_mode: str = "mean",   # "first" or "mean"
    low: float = 0.1,
    high: float = 0.5,
    min_count: int = 50,
    eps: float = 1e-8,
    smooth_window: int = 5,
):
    """
    基于训练集计算 speed->flow 的时间先验初始化。
    
    思路：
    对每个时段 tau，统计：
      - 当前速度: x[:, -1, :, speed_idx]
      - 未来流量目标:
          target_mode == "first": y[:, 0, :, flow_idx]
          target_mode == "mean" : y[..., flow_idx].mean(dim=1)
    然后按 tau 分桶，计算 |corr(speed, future_flow)|，
    再归一化映射到 [low, high]，最后可选做平滑。

    返回:
      {
        "prior": (steps_per_day,) torch.Tensor,
        "corr":  (steps_per_day,) torch.Tensor,
        "count": (steps_per_day,) torch.Tensor
      }
    """

    speed_buckets = [[] for _ in range(steps_per_day)]
    flow_buckets = [[] for _ in range(steps_per_day)]

    for x_batch, y_batch in train_loader:
        # 放到 CPU 上做统计，避免占用 GPU
        x = x_batch.detach().cpu().float()
        y = y_batch.detach().cpu().float()

        # 当前速度：取输入窗口最后一个观测时刻
        # shape: (B, N)
        speed = x[:, -1, :, speed_idx]

        # 当前时刻所属 TOD slot
        # 假设 tod 已经归一化到 [0,1)
        tod = x[:, -1, :, tod_idx]
        slot = (tod * steps_per_day).long().clamp(0, steps_per_day - 1)

        # 未来流量目标
        if target_mode == "first":
            # 对应 speed_t vs flow_{t+1}
            future_flow = y[:, 0, :, flow_idx]
        elif target_mode == "mean":
            # 对应 speed_t vs mean(flow_{t+1:t+H})
            future_flow = y[..., flow_idx].mean(dim=1)
        else:
            raise ValueError("target_mode must be 'first' or 'mean'")

        # flatten
        speed = speed.reshape(-1)
        future_flow = future_flow.reshape(-1)
        slot = slot.reshape(-1)

        valid = torch.isfinite(speed) & torch.isfinite(future_flow)
        speed = speed[valid]
        future_flow = future_flow[valid]
        slot = slot[valid]

        unique_slots = slot.unique()
        for tau in unique_slots:
            tau = int(tau.item())
            mask = (slot == tau)
            speed_buckets[tau].append(speed[mask])
            flow_buckets[tau].append(future_flow[mask])

    corr = torch.full((steps_per_day,), float("nan"), dtype=torch.float32)
    count = torch.zeros((steps_per_day,), dtype=torch.long)

    for tau in range(steps_per_day):
        if len(speed_buckets[tau]) == 0:
            continue

        s = torch.cat(speed_buckets[tau], dim=0)
        f = torch.cat(flow_buckets[tau], dim=0)
        count[tau] = s.numel()

        # 样本太少或方差太小，不计算
        if s.numel() < min_count:
            continue
        if s.std(unbiased=False) < eps or f.std(unbiased=False) < eps:
            continue

        s_center = s - s.mean()
        f_center = f - f.mean()

        denom = (
            torch.sqrt((s_center ** 2).mean()) *
            torch.sqrt((f_center ** 2).mean()) + eps
        )
        r = (s_center * f_center).mean() / denom
        corr[tau] = r.abs()

    valid_mask = torch.isfinite(corr)

    # 如果所有时段都无效，退化成统一弱初始化
    if valid_mask.sum() == 0:
        prior = torch.full((steps_per_day,), (low + high) / 2.0, dtype=torch.float32)
        return {
            "prior": prior,
            "corr": corr,
            "count": count,
        }

    valid_corr = corr[valid_mask]
    rmin = valid_corr.min()
    rmax = valid_corr.max()

    prior = torch.empty((steps_per_day,), dtype=torch.float32)

    # 若所有有效相关都几乎一样，直接设为区间中值
    if (rmax - rmin) < eps:
        prior[valid_mask] = (low + high) / 2.0
    else:
        prior[valid_mask] = low + (high - low) * (corr[valid_mask] - rmin) / (rmax - rmin + eps)

    # 无效时段用有效时段均值填充
    prior_mean = prior[valid_mask].mean()
    prior[~valid_mask] = prior_mean

    # 可选平滑，减少时段噪声
    if smooth_window is not None and smooth_window > 1:
        prior = circular_moving_average(prior, window=smooth_window)

    # 再夹紧一下，保证数值稳定
    prior = prior.clamp(low, high)

    return {
        "prior": prior,
        "corr": corr,
        "count": count,
    }