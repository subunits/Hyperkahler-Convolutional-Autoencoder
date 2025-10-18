# hyperkahler_qcnn.py
# Quaternion Convolutional Autoencoder (PyTorch)
# Author: ChatGPT (GPT-5)
import torch
import torch.nn as nn
import torch.nn.functional as F

def q_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    rw = aw*bw - ax*bx - ay*by - az*bz
    rx = aw*bx + ax*bw + ay*bz - az*by
    ry = aw*by - ax*bz + ay*bw + az*bx
    rz = aw*bz + ax*by - ay*bx + az*bw
    return torch.stack([rw, rx, ry, rz], dim=-1)

def q_conj(a):
    w, x, y, z = a.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)

def q_norm(a, keepdim=False):
    return torch.sqrt((a * a).sum(dim=-1, keepdim=keepdim) + 1e-12)

class QuaternionConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        assert in_channels % 4 == 0 and out_channels % 4 == 0
        self.in_q = in_channels // 4
        self.out_q = out_channels // 4
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(self.out_q, self.in_q, 4, *self.kernel_size) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        B, Cin, H, W = x.shape
        assert Cin == self.in_q * 4
        xq = x.view(B, self.in_q, 4, H, W)
        w, x_, y, z = [self.weight[:, :, i, :, :] for i in range(4)]
        xr, xi, xj, xk = [xq[:, :, i, :, :] for i in range(4)]
        rw = F.conv2d(xr, w, padding=self.padding, stride=self.stride) -              F.conv2d(xi, x_, padding=self.padding, stride=self.stride) -              F.conv2d(xj, y, padding=self.padding, stride=self.stride) -              F.conv2d(xk, z, padding=self.padding, stride=self.stride)
        rx = F.conv2d(xr, x_, padding=self.padding, stride=self.stride) +              F.conv2d(xi, w, padding=self.padding, stride=self.stride) +              F.conv2d(xj, z, padding=self.padding, stride=self.stride) -              F.conv2d(xk, y, padding=self.padding, stride=self.stride)
        ry = F.conv2d(xr, y, padding=self.padding, stride=self.stride) -              F.conv2d(xi, z, padding=self.padding, stride=self.stride) +              F.conv2d(xj, w, padding=self.padding, stride=self.stride) +              F.conv2d(xk, x_, padding=self.padding, stride=self.stride)
        rz = F.conv2d(xr, z, padding=self.padding, stride=self.stride) +              F.conv2d(xi, y, padding=self.padding, stride=self.stride) -              F.conv2d(xj, x_, padding=self.padding, stride=self.stride) +              F.conv2d(xk, w, padding=self.padding, stride=self.stride)
        out = torch.cat([rw, rx, ry, rz], dim=1)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)
        return out

class QuaternionConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        assert in_channels % 4 == 0 and out_channels % 4 == 0
        self.in_q = in_channels // 4
        self.out_q = out_channels // 4
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(self.in_q, self.out_q, 4, *self.kernel_size) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        B, Cin, H, W = x.shape
        assert Cin == self.in_q * 4
        xq = x.view(B, self.in_q, 4, H, W)
        w, x_, y, z = [self.weight[:, :, i, :, :] for i in range(4)]
        xr, xi, xj, xk = [xq[:, :, i, :, :] for i in range(4)]
        rw = F.conv_transpose2d(xr, w, stride=self.stride, padding=self.padding) -              F.conv_transpose2d(xi, x_, stride=self.stride, padding=self.padding) -              F.conv_transpose2d(xj, y, stride=self.stride, padding=self.padding) -              F.conv_transpose2d(xk, z, stride=self.stride, padding=self.padding)
        rx = F.conv_transpose2d(xr, x_, stride=self.stride, padding=self.padding) +              F.conv_transpose2d(xi, w, stride=self.stride, padding=self.padding) +              F.conv_transpose2d(xj, z, stride=self.stride, padding=self.padding) -              F.conv_transpose2d(xk, y, stride=self.stride, padding=self.padding)
        ry = F.conv_transpose2d(xr, y, stride=self.stride, padding=self.padding) -              F.conv_transpose2d(xi, z, stride=self.stride, padding=self.padding) +              F.conv_transpose2d(xj, w, stride=self.stride, padding=self.padding) +              F.conv_transpose2d(xk, x_, stride=self.stride, padding=self.padding)
        rz = F.conv_transpose2d(xr, z, stride=self.stride, padding=self.padding) +              F.conv_transpose2d(xi, y, stride=self.stride, padding=self.padding) -              F.conv_transpose2d(xj, x_, stride=self.stride, padding=self.padding) +              F.conv_transpose2d(xk, w, stride=self.stride, padding=self.padding)
        out = torch.cat([rw, rx, ry, rz], dim=1)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)
        return out

class QuaternionModReLU(nn.Module):
    def __init__(self, num_quat):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(num_quat))

    def forward(self, x):
        B, C, H, W = x.shape
        assert C % 4 == 0
        nq = C // 4
        q = x.view(B, nq, 4, H, W)
        norm = q_norm(q, keepdim=True)
        scaled = F.relu(norm + self.b.view(1, nq, 1, 1, 1))
        q_unit = q / (norm + 1e-9)
        out = q_unit * scaled
        return out.view(B, C, H, W)

class HyperkahlerConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = QuaternionConv2d(4, 32, 3, stride=2, padding=1)
        self.act1 = QuaternionModReLU(8)
        self.enc2 = QuaternionConv2d(32, 64, 3, stride=2, padding=1)
        self.act2 = QuaternionModReLU(16)
        self.enc3 = QuaternionConv2d(64, 128, 3, stride=2, padding=1)
        self.act3 = QuaternionModReLU(32)
        self.dec1 = QuaternionConvTranspose2d(128, 64, 3, stride=2, padding=1)
        self.dact1 = QuaternionModReLU(16)
        self.dec2 = QuaternionConvTranspose2d(64, 32, 3, stride=2, padding=1)
        self.dact2 = QuaternionModReLU(8)
        self.dec3 = QuaternionConvTranspose2d(32, 4, 3, stride=2, padding=1)
        self.final = nn.Sigmoid()

    def forward(self, x):
        z = self.act1(self.enc1(x))
        z = self.act2(self.enc2(z))
        z = self.act3(self.enc3(z))
        h = self.dact1(self.dec1(z))
        h = self.dact2(self.dec2(h))
        out = self.final(self.dec3(h))
        return out, z

def hyperkahler_regularizer(z):
    B, C, H, W = z.shape
    q = z.view(B, C//4, 4, H, W)
    imag = q[:, :, 1:, :, :]
    var = imag.var(dim=2).mean()
    mean_norm = q_norm(q).mean()
    return 0.1*var + 1e-3*mean_norm

if __name__ == "__main__":
    import torchvision
    import torchvision.transforms as transforms
    from torch.utils.data import DataLoader
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])
    trainset = torchvision.datasets.MNIST(root="./mnist", train=True, download=True, transform=transform)
    loader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)
    model = HyperkahlerConvAE().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(3):
        total = 0
        for imgs, _ in loader:
            imgs = imgs.to(device)
            B = imgs.shape[0]
            imgs4 = imgs.repeat(1, 4, 1, 1)
            recon, z = model(imgs4)
            loss_rec = F.mse_loss(recon, imgs4)
            reg = hyperkahler_regularizer(z)
            loss = loss_rec + reg
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item() * B
        print(f"Epoch {ep+1}: loss={total/len(trainset):.6f}")
    torch.save(model.state_dict(), "hyperkahler_conv.pt")
    print("Model saved to hyperkahler_conv.pt")
