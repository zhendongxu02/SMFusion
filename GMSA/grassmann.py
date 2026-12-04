import math
import torch
from torch import nn
from torch.autograd import Function

dtype = torch.double
# 删除硬编码设备设置：device = torch.device('cpu')


def calcuK(S):
    b, c, h = S.shape
    Sr = S.reshape(b, c, 1, h)
    Sc = S.reshape(b, c, h, 1)
    K = Sc - Sr
    K = 1.0 / K
    K[torch.isinf(K)] = 0
    K[torch.isnan(K)] = 0
    return K

def calcuK2(S):
    b, c, c2, h = S.shape
    Sr = S.reshape(b, c, c2, 1, h)
    Sc = S.reshape(b, c, c2, h, 1)
    K = Sc - Sr
    K = 1.0 / K
    K[torch.isinf(K)] = 0
    K[torch.isnan(K)] = 0
    return K


class FRMap(nn.Module):
    def __init__(self, input_size, output_size):
        super(FRMap, self).__init__()
        self.weight = nn.Parameter(torch.rand(input_size, output_size, dtype=torch.double) * 2 - 1.0)

    def forward(self, x):
        # 修复：使用 torch.linalg.qr
        weight, _ = torch.linalg.qr(self.weight, mode='reduced')
        output = torch.matmul(weight.transpose(-1, -2), x)
        return output


class QR(nn.Module):
    def __init__(self):
        super(QR, self).__init__()

    def forward(self, x):
        # 修复：使用 torch.linalg.qr
        Q, R = torch.linalg.qr(x, mode='reduced')
        return Q

class QRComposition(nn.Module):
    def __init__(self):
        super(QRComposition, self).__init__()

    def forward(self, x):
        # 修复：使用 torch.linalg.qr
        Q, R = torch.linalg.qr(x, mode='reduced')
        output = torch.matmul(Q, torch.diag_embed(torch.sign(torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)) + 0.5)))
        return output


class Projmap(nn.Module):
    def __init__(self):
        super(Projmap, self).__init__()

    def forward(self, x):
        return torch.matmul(x, x.transpose(-1, -2))


class Orthmap(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return OrthmapFunction.apply(x, self.p)


class Orthmap2(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return OrthmapFunction2.apply(x, self.p)


class OrthmapFunction(Function):
    @staticmethod
    def forward(ctx, x, p):
        # 修复：使用 torch.linalg.svd
        U, S, Vh = torch.linalg.svd(x, full_matrices=False)
        ctx.save_for_backward(U, S)
        res = U[..., :p]
        return res

    @staticmethod
    def backward(ctx, grad_output):
        U, S = ctx.saved_tensors
        b, c, h, w = grad_output.shape
        p = h - w
        # 修复：使用与grad_output相同的设备
        pad_zero = torch.zeros(b, c, h, p,
                               device=grad_output.device,
                               dtype=grad_output.dtype)
        grad_output = torch.cat((grad_output, pad_zero), 3)
        Ut = U.transpose(-1, -2)
        K = calcuK(S)
        mid_1 = K.transpose(-1, -2) * torch.matmul(Ut, grad_output)
        mid_2 = torch.matmul(U, mid_1)
        return torch.matmul(mid_2, Ut), None


class OrthmapFunction2(Function):
    @staticmethod
    def forward(ctx, x, p):
        # 修复：使用 torch.linalg.svd
        U, S, Vh = torch.linalg.svd(x, full_matrices=False)
        ctx.save_for_backward(U, S)
        res = U[..., :p]
        return res

    @staticmethod
    def backward(ctx, grad_output):
        U, S = ctx.saved_tensors
        b, c, c2, h, w = grad_output.shape
        p = h - w
        # 修复：使用与grad_output相同的设备
        pad_zero = torch.zeros(b, c, c2, h, p,
                               device=grad_output.device,
                               dtype=grad_output.dtype)
        grad_output = torch.cat((grad_output, pad_zero), 4)
        Ut = U.transpose(-1, -2)
        K = calcuK2(S)
        mid_1 = K.transpose(-1, -2) * torch.matmul(Ut, grad_output)
        mid_2 = torch.matmul(U, mid_1)
        return torch.matmul(mid_2, Ut), None


class ProjPoolLayer_A(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n=4):
        b, c, h, w = x.shape
        ctx.save_for_backward(torch.tensor(n))
        new_c = int(math.ceil(c / n))
        new_x = [x[:, i:i + n].mean(1) for i in range(0, c, n)]
        return torch.cat(new_x, 1).reshape(b, new_c, h, w)

    @staticmethod
    def backward(ctx, grad_output):
        n = ctx.saved_tensors[0].item()
        return torch.repeat_interleave(grad_output / n, n, 1), None


class ProjPoolLayer(nn.Module):
    """ W-ProjPooling"""

    def __init__(self, n=4):
        super().__init__()
        self.n = n

    def forward(self, x):
        avgpool = torch.nn.AvgPool2d(int(math.sqrt(self.n)))
        return avgpool(x)