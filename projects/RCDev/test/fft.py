import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


class FourierConv1d(nn.Module):
    def __init__(self, signal_length):
        super(FourierConv1d, self).__init__()

        self.signal_length = signal_length

        self.real_kernel = self._create_kernel(is_real=True)
        self.imag_kernel = self._create_kernel(is_real=False)

    def _create_kernel(self, is_real):
        n = torch.arange(self.signal_length).float()
        k = torch.arange(self.signal_length).float()

        if is_real:
            # 实部：cos(2*pi*k*n / N)
            kernel = torch.cos(2 * np.pi * k[:, None] * n[None, :] / self.signal_length)  # (K, N)
        else:
            # 虚部：-sin(2*pi*k*n / N)
            kernel = -torch.sin(2 * np.pi * k[:, None] * n[None, :] / self.signal_length)  # (K, N)

        kernel = kernel.unsqueeze(1)  # (K, 1, N)

        return nn.Parameter(kernel)

    def forward(self, x):
        # x shape: (batch_size, signal_length) or (signal_length,)
        shape = x.shape
        if x.dim() == 1:
            x = x.unsqueeze(0)  # (batch_size, signal_length)
        x = x.unsqueeze(1)  # (batch_size, 1, signal_length)

        # 实部卷积
        real_part = F.conv1d(x, self.real_kernel)  # (batch_size, K, 1)
        # 虚部卷积
        imag_part = F.conv1d(x, self.imag_kernel)  # (batch_size, K, 1)

        return real_part.view(shape), imag_part.view(shape)


def dft(x):
    N = x.size(0)  # Length of the input signal
    n = torch.arange(N, dtype=torch.float32).to(x.device)  # Indices for the input signal
    k = n.view(-1, 1)  # Row vector for frequency components
    omega = torch.exp(-2j * torch.pi * k * n / N)  # DFT matrix (complex exponentials)
    x_complex = torch.complex(x, torch.zeros_like(x))
    X = torch.matmul(omega, x_complex)
    return X


class FourierLinear(nn.Module):
    def __init__(self, signal_length):
        super(FourierLinear, self).__init__()
        self.signal_length = signal_length
        self.real_fc = nn.Linear(signal_length, signal_length, bias=False)
        self.imag_fc = nn.Linear(signal_length, signal_length, bias=False)
        self._init_weights()

    def _init_weights(self):
        n = torch.arange(self.signal_length).float()
        k = torch.arange(self.signal_length).float()

        # 初始化实部权重为 cos(2*pi*k*n / N)
        real_weights = torch.cos(2 * np.pi * k[:, None] * n[None, :] / self.signal_length)
        self.real_fc.weight.data = real_weights

        # 初始化虚部权重为 -sin(2*pi*k*n / N)
        imag_weights = -torch.sin(2 * np.pi * k[:, None] * n[None, :] / self.signal_length)
        self.imag_fc.weight.data = imag_weights

    def forward(self, x):
        # x shape: (batch_size, signal_length) or (signal_length,)
        shape = x.shape
        if x.dim() == 1:
            x = x.unsqueeze(0)  # (batch_size, signal_length)

        # 实部全连接
        real_part = self.real_fc(x)
        # 虚部全连接
        imag_part = self.imag_fc(x)

        return real_part.view(shape), imag_part.view(shape)


def main():
    fs = 50  # 采样频率
    f = 2  # 信号频率
    window = 1  # 窗口长度

    T = 1 / fs  # 采样周期
    n = int(fs * window)  # 窗口内的采样点数

    t = torch.arange(0, window, T)  # 时间向量，window秒钟的数据
    x = torch.cos(2 * torch.pi * f * t)  # 生成一个信号

    X = torch.fft.fft(x)  # 对信号 x 进行 FFT
    X = torch.fft.fftshift(X)
    freq = torch.fft.fftfreq(n, T)  # 计算频率向量
    freq = torch.fft.fftshift(freq)

    X_dft = dft(x)
    X_dft = torch.fft.fftshift(X_dft)
    print((X.real - X_dft.real).abs().max())  # 检查实部误差
    print((X.imag - X_dft.imag).abs().max())  # 检查虚部误差

    modelCNN = FourierConv1d(signal_length=n)
    real_part_CNN, imag_part_CNN = modelCNN(x)
    real_part_CNN = torch.fft.fftshift(real_part_CNN)
    imag_part_CNN = torch.fft.fftshift(imag_part_CNN)
    print((X.real - real_part_CNN).abs().max())  # 检查实部误差
    print((X.imag - imag_part_CNN).abs().max())  # 检查虚部误差

    modelLinear = FourierLinear(signal_length=n)
    real_part_Linear, imag_part_Linear = modelLinear(x)
    real_part_Linear = torch.fft.fftshift(real_part_Linear)
    imag_part_Linear = torch.fft.fftshift(imag_part_Linear)
    print((X.real - real_part_Linear).abs().max())  # 检查实部误差
    print((X.imag - imag_part_Linear).abs().max())  # 检查虚部误差

    # 绘制时域信号和频域信号
    plt.figure(figsize=(12, 12))

    # 时域信号
    plt.subplot(4, 1, 1)
    plt.plot(t.numpy(), x.numpy())
    plt.title('Time Domain Signal')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')

    # 频域信号
    plt.subplot(4, 1, 2)
    plt.plot(freq.numpy(), torch.abs(X).numpy())  # 画出 FFT 的幅度谱
    plt.title('Frequency Domain Signal')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Magnitude')

    plt.subplot(4, 1, 3)
    plt.plot(freq.numpy(), X.real.numpy())
    plt.plot(freq.numpy(), X_dft.real.numpy())
    plt.plot(freq.numpy(), real_part_CNN.detach().numpy())
    plt.plot(freq.numpy(), real_part_Linear.detach().numpy())
    plt.title('Real Part')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Real Part Amplitude')

    plt.subplot(4, 1, 4)
    plt.plot(freq.numpy(), X.imag.numpy())
    plt.plot(freq.numpy(), X_dft.imag.numpy())
    plt.plot(freq.numpy(), imag_part_CNN.detach().numpy())
    plt.plot(freq.numpy(), imag_part_Linear.detach().numpy())
    plt.title('Imaginary Part')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Imaginary Part Amplitude')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
