from model import common
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def make_model(args, parent=False):
    return MMISNET(args)

num=1


def visualize_and_save_color_with_colormap(z, save_path='output_image_color.png'):
    # 假设 z 的形状是 (batch_size, channels, height, width)
    batch_index = 0

    # 如果有64个通道，可以尝试计算某种组合
    z_combined = z[batch_index].mean(axis=0).detach().cpu().numpy()  # 将所有通道的平均值作为组合

    # 归一化整个结果来保持整体信息关系
    z_min, z_max = z_combined.min(), z_combined.max()
    if z_max > z_min:
        z_norm = (z_combined - z_min) / (z_max - z_min)
    else:
        z_norm = np.zeros_like(z_combined)

    # 使用 Matplotlib 映射到一个色彩图，比如 'viridis'
    plt.imshow(z_norm, cmap='rainbow')
    plt.axis('off')

    # 保存图像
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    # print(f"Enhanced color feature map saved to {save_path}")


def visualize_and_save(z, save_path='output_image.png'):
    # 假设 z 的形状是 (batch_size, channels, height, width)
    # 这里选择第一个 batch 和第一个通道进行可视化
    batch_index = 0
    channel_index = 0

    # 将张量移动到 CPU，并转化为 Numpy 数组
    z = z[batch_index, channel_index].detach().cpu().numpy()

    # 归一化数组，将值缩放到 0-255
    z_min, z_max = z.min(), z.max()
    norm_z = (z - z_min) / (z_max - z_min)  # 范围 0-1
    norm_z = (norm_z * 255).astype(np.uint8)  # 范围 0-255

    # 使用 PIL 库将 Numpy 数组转换为图像
    img = Image.fromarray(norm_z)

    # 保存图像
    img.save(save_path)
    # print(f"Image saved to {save_path}")


def visualize_and_save_color(z, save_path='output_image_color.png'):
    # 假设 z 的形状是 (batch_size, channels, height, width)
    # 选择第一个 batch 进行可视化
    batch_index = 0

    # 假设我们希望用 RGB 可视化（选择前三个通道）
    z = z[batch_index, :3, :, :].detach().cpu().numpy()  # 选择三个通道进行 RGB 显示

    # 初始化一个与 z 形状相同的 numpy 数组，用于存储归一化后的数据
    z_rgb = np.zeros_like(z, dtype=np.uint8)

    # 逐个通道进行归一化和类型转换
    for c in range(3):
        z_min, z_max = z[c].min(), z[c].max()
        if z_max > z_min:  # 防止除以零
            z_norm = (z[c] - z_min) / (z_max - z_min)  # 范围 0-1
            z_rgb[c] = (z_norm * 255).astype(np.uint8)  # 范围 0-255
        else:
            z_rgb[c] = 0  # 当该通道是常数时，转为全零

    # 转置数组以符合 (height, width, channels) 的图像格式
    z_rgb = np.transpose(z_rgb, (1, 2, 0))  # (height, width, channels)

    # 创建图像并保存
    img = Image.fromarray(z_rgb, 'RGB')
    img.save(save_path)
    # print(f"Color feature map saved to {save_path}")

# Original Self-integration Information Accumulation Module
class OSIA(nn.Module):
    def __init__(self, in_channels, inter_channels):
        super(OSIA, self).__init__()

        self.in_channels = in_channels
        self.inter_channels = inter_channels

        self.g = nn.Conv2d(in_channels=in_channels, out_channels=inter_channels,
                           kernel_size=1, stride=1, padding=0)
        self.W = nn.Conv2d(in_channels=inter_channels, out_channels=in_channels,
                           kernel_size=1, stride=1, padding=0)
        nn.init.constant_(self.W.weight, 0)
        nn.init.constant_(self.W.bias, 0)

        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                             kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                           kernel_size=1, stride=1, padding=0)

    def forward(self, x):

        batch_size = x.size(0)

        g_x = self.g(x).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)

        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        f = torch.matmul(theta_x, phi_x)

        f_div_C = F.softmax(f, dim=-1)

        f_add = torch.matmul(f_div_C, theta_x)

        y = torch.matmul(f_div_C, g_x)
        y = y + f_add
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])
        W_y = self.W(y)
        z = W_y + x

        # feature_map = z.squeeze(0)

        # visualize_and_save_color(z,  fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/OSIA-{i}.png')

        return z


# Multi-scale Original Self-integration Information Accumulation Module
class MOSIA(nn.Module):
    def __init__(self, in_channels, inter_channels):
        super(MOSIA, self).__init__()

        self.in_channels = in_channels
        self.inter_channels = inter_channels

        self.g = nn.Conv2d(in_channels=in_channels, out_channels=inter_channels,
                           kernel_size=1, stride=1, padding=0)
        self.W = nn.Conv2d(in_channels=inter_channels, out_channels=in_channels,
                           kernel_size=1, stride=1, padding=0)
        nn.init.constant_(self.W.weight, 0)
        nn.init.constant_(self.W.bias, 0)

        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                             kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels,
                           kernel_size=1, stride=1, padding=0)

    def forward(self, x0, x1, x2):

        batch_size = x0.size(0)

        g_x = self.g(x0).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        theta_x = self.theta(x1).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)

        phi_x = self.phi(x2).view(batch_size, self.inter_channels, -1)
        f1 = torch.matmul(theta_x, phi_x)
        f2 = torch.matmul(g_x, phi_x)

        # use embedding gaussian
        f_div_C1 = F.softmax(f1, dim=-1)
        f_div_C2 = F.softmax(f2, dim=-1)

        y1 = torch.matmul(f_div_C1, theta_x)
        y2 = torch.matmul(f_div_C2, g_x)
        y = y1 +y2

        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x0.size()[2:])
        W_y = self.W(y)
        z = W_y + x0

        # visualize_and_save_color_with_colormap(z,  fr'F:\python_code\Super_Resolution\MMISNet\codes\feature_map\MOSIA-{num}.png')

        return z


# mingle-scale information multi-supervision module
class MIMS(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 bn=False, act=nn.ReLU(True)):
        super(MIMS, self).__init__()

        self.conv1x1 = nn.Conv2d(n_feats * 3, n_feats, kernel_size=1)

        base_scale = []
        base_scale.append(DIMS(conv, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        down_scale = []
        down_scale.append(DIMS(conv, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        mid_scale = []
        mid_scale.append(DIMS(conv, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        tail = []
        tail.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        self.NonLocal_base = MOSIA(n_feats, n_feats // 2)

        self.base_scale = nn.Sequential(*base_scale)
        self.down_scale = nn.Sequential(*down_scale)
        self.mid_scale = nn.Sequential(*mid_scale)
        self.tail = nn.Sequential(*tail)

    def forward(self, x):

        # visualize_and_save_color_with_colormap(x, fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/in-{num}.png')

        add_out = x

        # base scale
        x_base, osia_b = self.base_scale(x)
        visualize_and_save_color_with_colormap(osia_b,
                                 fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/OSIA-base-{num}.png')
        visualize_and_save_color_with_colormap(x_base,
                                 fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/DIMS-base-{num}.png')

        # 1/2 scale
        x_down = F.interpolate(x, scale_factor=0.5, mode='bilinear')
        x_down, osia_d = self.down_scale(x_down)
        x_down = F.interpolate(x_down, size=(x_base.shape[2], x_base.shape[3]),
                               mode='bilinear')
        osia_d = F.interpolate(osia_d, size=(x_base.shape[2], x_base.shape[3]),
                               mode='bilinear')
        visualize_and_save_color_with_colormap(osia_d,
                                 fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/OSIA-down-{num}.png')
        visualize_and_save_color_with_colormap(x_down,
                                 fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/DIMS-down-{num}.png')

        x_mid = x_base + x_down
        x_mid, osia_m = self.mid_scale(x_mid)
        visualize_and_save_color_with_colormap(osia_m,
                                 fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/OSIA-mid-{num}.png')
        visualize_and_save_color_with_colormap(x_mid,
                                 fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/DIMS-mid-{num}.png')
        x_mid = torch.cat([x_mid, x_down, x_base],dim=1)
        x_mid = self.conv1x1(x_mid)


        # fusion x_base x_mid and x_down
        ms = self.NonLocal_base(x_base, x_down, x_mid)
        ms = self.tail(ms)

        add_out = add_out + ms

        visualize_and_save_color_with_colormap(add_out,  fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/MIMS-{num}.png')

        return add_out


# double-way information mutual supervision module
class DIMS(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 bn=False, act=nn.ReLU(True)):
        super(DIMS, self).__init__()

        self.conv1x1 = nn.Conv2d(n_feats * 2, n_feats, kernel_size=1)

        head = []
        head.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn))

        MB = [] # main branch
        MB.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn))
        MB.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn))

        AB = []  # attention branch
        AB.append(OSIA(n_feats, n_feats//2))
        AB.append(nn.Conv2d(n_feats, n_feats, 1, padding=0, bias=True))

        sigmoid = []
        sigmoid.append(nn.Sigmoid())

        tail = []
        tail.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn))

        self.head = nn.Sequential(*head)
        self.MB = nn.Sequential(*MB)
        self.AB = nn.Sequential(*AB)
        self.sigmoid = nn.Sequential(*sigmoid)
        self.tail = nn.Sequential(*tail)

    def forward(self, x):

        add_out = x
        x_head = self.head(x)

        x_MB = self.MB(x_head)

        x_AB = self.AB(x_head)
        x_AB = self.sigmoid(x_AB)

        x = torch.cat([x_MB, x_AB], dim=1)
        x = self.conv1x1(x)

        x_MB_mul = x_MB * x
        x_AB_mul = x_AB * x

        x_MB_AB = torch.cat([x_AB_mul, x_MB_mul],dim=1)
        x_MB_AB = self.conv1x1(x_MB_AB)

        x_tail = self.tail(x_MB_AB)

        add_out = add_out + x_tail

        visualize_and_save_color(add_out,  f'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/DIMS-{num}.png')

        return add_out, x_AB


# multi-scale self-similarity block
class BasicModule(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 bn=False, act=nn.ReLU(True)):
        super(BasicModule, self).__init__()

        head = [
            common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act)
            for _ in range(2)
        ]

        body = []
        body.append(MIMS(conv, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        tail = [
            common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act)
            for _ in range(2)
        ]

        self.head = nn.Sequential(*head)
        self.body = nn.Sequential(*body)
        self.tail = nn.Sequential(*tail)

    def forward(self, x):

        add_out = x

        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)

        add_out = add_out + x

        return add_out

# Mingle-Scale multi-channel information supervision
class MMISNET(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(MMISNET, self).__init__()

        n_feats = args.n_feats
        kernel_size = 3
        scale = args.scale[0]
        act = nn.ReLU(True)

        self.n_BMs = args.n_basic_modules

        rgb_mean = (0.4841251, 0.48999637, 0.4502248)
        rgb_std = (0.17328167, 0.16327079, 0.1552443)
        self.sub_mean = common.MeanShift(args.rgb_range, rgb_mean, rgb_std)

        # define head body
        m_head = [conv(args.n_colors, n_feats, kernel_size)]

        # define main body
        self.body_modulist = nn.ModuleList([
            BasicModule(conv, n_feats, kernel_size, act=act)
            for _ in range(self.n_BMs)
        ])

        # define tail body
        m_tail = [
            common.Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, args.n_colors, kernel_size)
        ]

        self.add_mean = common.MeanShift(args.rgb_range, rgb_mean, rgb_std, 1)
        self.head = nn.Sequential(*m_head)
        self.tail = nn.Sequential(*m_tail)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)
        visualize_and_save_color_with_colormap(x,
                                               fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/BM.png')
        # main body
        add_out = x

        for i in range(self.n_BMs):
            x = self.body_modulist[i](x)
            visualize_and_save_color_with_colormap(x,
                                                   fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/BM-{i}.png')
        add_out = add_out + x

        visualize_and_save_color_with_colormap(add_out, fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/out-{num}.png')

        x = self.tail(add_out)

        visualize_and_save_color_with_colormap(add_out, fr'F:/python_code/Super_Resolution/MMISNet/codes/feature_map/SR-{num}.png')

        return x

    def load_state_dict(self, state_dict, strict=True):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find('tail') == -1:
                        raise RuntimeError('While copying the parameter named {}, '
                                           'whose dimensions in the model are {} and '
                                           'whose dimensions in the checkpoint are {}.'
                                           .format(name, own_state[name].size(), param.size()))
            elif strict:
                if name.find('tail') == -1:
                    raise KeyError('unexpected key "{}" in state_dict'
                                   .format(name))
