from model import common
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_model(args, parent=False):
    return DMS(args)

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

class BasicModule(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 bn=False, act=nn.ReLU(True)):
        super(BasicModule, self).__init__()


        body = []
        body.append(DIMS(conv, n_feats, kernel_size, bias=bias, bn=bn, act=act))

        self.body = nn.Sequential(*body)




    def forward(self, x):

        x = self.body(x)

        return x




class DMS(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(DMS, self).__init__()

        n_feats = args.n_feats
        kernel_size = 3
        scale = args.scale[0]
        act = nn.ReLU(True)

        self.n_BMs = args.n_basic_modules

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

        self.head = nn.Sequential(*m_head)
        self.tail = nn.Sequential(*m_tail)


    def forward(self, x):
        # main body
        x = self.head(x)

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