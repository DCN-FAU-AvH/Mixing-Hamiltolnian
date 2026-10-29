import numpy as np
import torch

def initialize(L, N, T, M_t, M_v, device, u_init):
    """
    初始化计算所需的空间网格、时间离散点以及控制变量 u1, u2（采用向量化计算）。
    """
    # 定义空间网格
    x = torch.linspace(0, L, N + 1, device=device)
    y = torch.linspace(0, L, N + 1, device=device)
    Y, X = torch.meshgrid(y, x, indexing='ij')
    XY = torch.stack((X, Y), dim=0)

    # 定义时间离散点
    time = torch.linspace(0, T, M_t + 1, device=device)

    # 向量化计算 u1 和 u2（取前 M_v 个时间点）
    u1 = torch.ones(M_v, device=device)
    u2 = torch.ones(M_v, device=device)

    if u_init == 'init2':
        for i in range(M_v):
            u1[i] = torch.cos(np.pi * time[i] / T / 2)
            u2[i] = torch.sin(np.pi * time[i] / T / 2)
    
    return XY, time, u1, u2


def initialize_trig(L, N, T, M_t, M_v, device):
    """
    初始化计算所需的空间网格、时间离散点以及三角函数形式下的控制参数 u1, u2。
    u1 和 u2 均为3维向量，形式为 [amplitude, frequency, phase]，
    其中 u1[2] 和 u2[2] 默认置 0（可根据需要修改）。
    """
    x = torch.linspace(0, L, N + 1, device=device)
    y = torch.linspace(0, L, N + 1, device=device)
    Y, X = torch.meshgrid(y, x, indexing='ij')
    XY = torch.stack((X, Y), dim=0)

    time = torch.linspace(0, T, M_t + 1, device=device)

    # 对于 trig 形式的控制参数，明确初始化
    u1 = torch.tensor([1, torch.pi, 0], device=device, dtype=torch.float32)
    u2 = torch.tensor([1, torch.pi, 0], device=device, dtype=torch.float32)
    
    return XY, time, u1, u2


def v_combine(u1, u2, b1, b2):
    """
    计算 v(t) = u1(t)*b1 + u2(t)*b2，利用向量化实现，无需循环。
    假设 u1 和 u2 形状为 (M,)，b1、b2 的形状为 (2, H, W)，返回 v 的形状为 (M, 2, H, W)。
    """
    # 将 u1、u2 调整为 (M, 1, 1) 以便广播
    u1_exp = u1.view(-1, 1, 1)
    u2_exp = u2.view(-1, 1, 1)
    # 分别计算两个通道
    v0 = u1_exp * b1[0] + u2_exp * b2[0]
    v1 = u1_exp * b1[1] + u2_exp * b2[1]
    v = torch.stack((v0, v1), dim=1)
    return v


def grad_v_combine(time, u1, u2, grad_b1, grad_b2):
    """
    将给定时刻对应的 u1 和 u2 与 grad_b1 和 grad_b2 合成，生成 grad_v 张量。
    参数说明：
      - time: 时间序列，形状 (T,)
      - u1, u2: 控制信号，形状 (M,)
      - grad_b1, grad_b2: 张量形状 (2, 2, H, W)
    返回 grad_v 的形状为 (T, 2, 2, H, W)
    """
    T = time.shape[0]
    M = u1.shape[0]
    divide_num = T // M

    # 计算每个时间点对应的控制信号索引（最后索引上限为 M-1）
    indices = torch.div(torch.arange(T, device=time.device), divide_num, rounding_mode='floor')
    indices = torch.clamp(indices, max=M - 1)
    
    # 利用索引选取相应的 u1 和 u2，并调整维度以便广播
    u1_sel = u1[indices].view(T, 1, 1, 1, 1)
    u2_sel = u2[indices].view(T, 1, 1, 1, 1)
    
    # 扩展 grad_b1 与 grad_b2 的 time 维度
    grad_b1_exp = grad_b1.unsqueeze(0)
    grad_b2_exp = grad_b2.unsqueeze(0)
    
    grad_v = u1_sel * grad_b1_exp + u2_sel * grad_b2_exp
    return grad_v


def grad_v_combine_trig(time, u1, u2, grad_b1, grad_b2):
    """
    对于 trig 形式的控制参数：
      u1 与 u2 均为 3 维向量，形式为 [amplitude, frequency, phase]，
    计算 u1_v = u1[0]*cos(u1[1]*time + u1[2]) 以及
             u2_v = u2[0]*sin(u2[1]*time + u2[2])，
    并将它们分别与 grad_b1 和 grad_b2 结合，输出 grad_v。
    返回 grad_v 的形状为 (T, 2, 2, H, W)
    """
    u1_v = u1[0] * torch.cos(u1[1] * time + u1[2])
    u2_v = u2[0] * torch.sin(u2[1] * time + u2[2])
    T = time.shape[0]
    u1_sel = u1_v.view(T, 1, 1, 1, 1)
    u2_sel = u2_v.view(T, 1, 1, 1, 1)
    grad_b1_exp = grad_b1.unsqueeze(0)
    grad_b2_exp = grad_b2.unsqueeze(0)
    grad_v = u1_sel * grad_b1_exp + u2_sel * grad_b2_exp
    return grad_v


def b1b2(XY):
    """
    根据输入的空间网格 XY 定义 b1 和 b2（形状均为 (2, H, W)）。
    """
    b1x = -torch.pi * torch.sin(torch.pi * XY[0]) * torch.cos(torch.pi * XY[1])
    b1y = torch.pi * torch.cos(torch.pi * XY[0]) * torch.sin(torch.pi * XY[1])
    b2x = -2 * torch.pi * torch.sin(2 * torch.pi * XY[0]) * torch.cos(2 * torch.pi * XY[1])
    b2y = 2 * torch.pi * torch.cos(2 * torch.pi * XY[0]) * torch.sin(2 * torch.pi * XY[1])
    b1 = torch.stack((b1x, b1y), dim=0)
    b2 = torch.stack((b2x, b2y), dim=0)
    return b1, b2


def b1b2_grad(XY):
    """
    计算 b1 与 b2 的梯度，返回 grad_b1 和 grad_b2，形状均为 (2, 2, H, W)。
    """
    grad_b1x_x = -torch.pi**2 * torch.cos(torch.pi * XY[0]) * torch.cos(torch.pi * XY[1])
    grad_b1x_y = torch.pi**2 * torch.sin(torch.pi * XY[0]) * torch.sin(torch.pi * XY[1])
    grad_b1y_x = -torch.pi**2 * torch.sin(torch.pi * XY[0]) * torch.sin(torch.pi * XY[1])
    grad_b1y_y = torch.pi**2 * torch.cos(torch.pi * XY[0]) * torch.cos(torch.pi * XY[1])
    
    grad_b2x_x = -4 * torch.pi**2 * torch.cos(2 * torch.pi * XY[0]) * torch.cos(2 * torch.pi * XY[1])
    grad_b2x_y = 4 * torch.pi**2 * torch.sin(2 * torch.pi * XY[0]) * torch.sin(2 * torch.pi * XY[1])
    grad_b2y_x = -4 * torch.pi**2 * torch.sin(2 * torch.pi * XY[0]) * torch.sin(2 * torch.pi * XY[1])
    grad_b2y_y = 4 * torch.pi**2 * torch.cos(2 * torch.pi * XY[0]) * torch.cos(2 * torch.pi * XY[1])
    
    grad_b1 = torch.stack(
        (torch.stack((grad_b1x_x, grad_b1x_y), dim=0),
         torch.stack((grad_b1y_x, grad_b1y_y), dim=0)),
        dim=1
    )
    grad_b2 = torch.stack(
        (torch.stack((grad_b2x_x, grad_b2x_y), dim=0),
         torch.stack((grad_b2y_x, grad_b2y_y), dim=0)),
        dim=1
    )
    return grad_b1, grad_b2


def b1b2_laplace(XY):
    """
    计算 b1 与 b2 的 Laplace 算子值，并返回 laplace_b1 和 laplace_b2（形状均为 (2, H, W)）。
    """
    laplace_b1_x = -4 * torch.pi**5 * torch.sin(2 * torch.pi * XY[0]) * torch.cos(2 * torch.pi * XY[1])
    laplace_b1_y = 4 * torch.pi**5 * torch.cos(2 * torch.pi * XY[0]) * torch.sin(2 * torch.pi * XY[1])
    laplace_b2_x = -128 * torch.pi**5 * torch.sin(2 * torch.pi * XY[0]) * torch.cos(2 * torch.pi * XY[1])
    laplace_b2_y = 128 * torch.pi**5 * torch.cos(2 * torch.pi * XY[0]) * torch.sin(2 * torch.pi * XY[1])
    laplace_b1 = torch.stack((laplace_b1_x, laplace_b1_y), dim=0)
    laplace_b2 = torch.stack((laplace_b2_x, laplace_b2_y), dim=0)
    return laplace_b1, laplace_b2
