import torch


def freq_mix_batch(x, ratio=0.1, lam=0.5, perm=None):
    """批内频域幅度混合（单源域，不跨数据集）。

    对 batch 内每个样本，用同 batch 中随机另一张图的**低频幅度**替换自己
    低频幅度，保留自身相位。用于跨中心域泛化的训练期风格随机化。
    x: (B, C, H, W)；ratio 为低频块边长占比；lam 为混合强度。
    """
    if x.shape[0] < 2 or lam <= 0 or ratio <= 0:
        return x
    B, C, H, W = x.shape
    X = torch.fft.fftshift(torch.fft.fftn(x, dim=(-2, -1)), dim=(-2, -1))
    A = torch.abs(X)
    P = torch.angle(X)
    if perm is None:
        perm = torch.randperm(B, device=x.device)
    A_ref = A[perm]
    h = max(1, int(round(H * ratio)))
    w = max(1, int(round(W * ratio)))
    mask = torch.zeros(H, W, device=x.device, dtype=x.dtype)
    y0 = (H - h) // 2
    x0 = (W - w) // 2
    mask[y0:y0 + h, x0:x0 + w] = 1.0
    A_mix = A * (1.0 - lam * mask) + A_ref * (lam * mask)
    X_mix = torch.complex(A_mix * torch.cos(P), A_mix * torch.sin(P))
    return torch.fft.ifftn(torch.fft.ifftshift(X_mix, dim=(-2, -1)), dim=(-2, -1)).real


if __name__ == '__main__':
    torch.manual_seed(0)
    x = torch.randn(4, 1, 224, 224)
    y = freq_mix_batch(x, 0.1, 0.5)
    assert y.shape == x.shape and torch.isfinite(y).all()
    z = freq_mix_batch(x, 0.1, 0.0)
    assert torch.allclose(x, z, atol=1e-5), (x - z).abs().max().item()
    print('freqmix smoke OK', float(y.mean()), float(y.std()))
