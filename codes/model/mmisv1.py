from model import common
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_model(args, parent=False):
    return MMISv1(args)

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

        return z


# mingle-scale information multi-supervision module
class MIMS(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 bn=False, act=nn.ReLU(True)):
        super(MIMS, self).__init__()

        self.conv1x1 = nn.Conv2d(n_feats * 3, n_feats, kernel_size=1)

        base_scale = []
        base_scale.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        down_scale = []
        down_scale.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        mid_scale = []
        mid_scale.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        tail = []
        tail.append(common.BasicBlock(conv, n_feats, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        # self.NonLocal_base = MOSIA(n_feats, n_feats // 2)

        self.base_scale = nn.Sequential(*base_scale)
        self.down_scale = nn.Sequential(*down_scale)
        self.mid_scale = nn.Sequential(*mid_scale)
        self.tail = nn.Sequential(*tail)

    def forward(self, x):

        add_out = x

        # base scale
        x_base = self.base_scale(x)

        # 1/2 scale
        x_down = F.interpolate(x, scale_factor=0.5, mode='bilinear')
        x_down = self.down_scale(x_down)
        x_down = F.interpolate(x_down, size=(x_base.shape[2], x_base.shape[3]),
                               mode='bilinear')

        x_mid = x_base + x_down
        x_mid = self.mid_scale(x_mid)
        x_mid = torch.cat([x_mid, x_down, x_base],dim=1)
        x_mid = self.conv1x1(x_mid)

        # fusion x_base x_mid and x_down
        ms = torch.cat([x_base, x_down, x_mid], dim=1)
        ms = self.conv1x1(ms)
        ms = self.tail(ms)

        add_out = add_out + ms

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
        return add_out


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
class MMISv1(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(MMISv1, self).__init__()

        n_feats = args.n_feats
        kernel_size = 3
        scale = args.scale[0]
        act = nn.ReLU(True)

        self.n_BMs = args.n_basic_modules

        rgb_mean = (0.4841251, 0.48999637, 0.4502248)  # UCMerced data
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

        # main body
        add_out = x

        for i in range(self.n_BMs):
            x = self.body_modulist[i](x)
        add_out = add_out + x

        x = self.tail(add_out)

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
