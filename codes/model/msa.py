from model import common
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_model(args, parent=False):
    return MSA(args)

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

    def forward(self, x):

        batch_size = x.size(0)

        g_x = self.g(x).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)

        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        f1 = torch.matmul(theta_x, phi_x)
        f2 = torch.matmul(g_x, phi_x)

        # use embedding gaussian
        f_div_C1 = F.softmax(f1, dim=-1)
        f_div_C2 = F.softmax(f2, dim=-1)

        y1 = torch.matmul(f_div_C1, theta_x)
        y2 = torch.matmul(f_div_C2, g_x)
        y = y1 +y2

        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])
        W_y = self.W(y)
        z = W_y + x

        return z

class BasicModule(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 bn=False, act=nn.ReLU(True)):
        super(BasicModule, self).__init__()


        body = []
        body.append(MOSIA(n_feats, n_feats//2))

        self.body = nn.Sequential(*body)




    def forward(self, x):

        x = self.body(x)

        return x

class MSA(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(MSA, self).__init__()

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