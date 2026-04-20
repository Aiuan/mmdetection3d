import numpy as np
import matplotlib.pyplot as plt


def generate_radar_data(num_chirps=128, num_samples=256):
    """
    生成模拟的FMCW雷达原始数据 (Raw ADC Data)
    假设有一个目标：
    - 特定距离 (产生 Beat Frequency)
    - 特定速度 (产生 Doppler Phase Shift)
    """
    t = np.arange(num_samples)
    c = np.arange(num_chirps)

    # 目标参数
    freq_range = 20.0  # 距离带来的频率分量
    freq_doppler = 5.0  # 速度带来的多普勒频率分量 (跨chirp相位变化)

    # 生成 Radar Data Cube (Chirps x Samples)
    # 维度 0: Chirp index (慢时间)
    # 维度 1: Sample index (快时间)
    grid_c, grid_t = np.meshgrid(c, t, indexing='ij')

    # 信号模型: exp(j * (Range_Freq * t + Doppler_Freq * c))
    # 加上一些随机噪声
    signal = np.exp(1j * 2 * np.pi * (freq_range * grid_t / num_samples + freq_doppler * grid_c / num_chirps))
    noise = (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)) * 0.1

    return signal + noise


def run_comparison():
    # 1. 生成数据
    N_chirps = 64
    N_samples = 128
    raw_data = generate_radar_data(N_chirps, N_samples)

    print(f"数据维度: {raw_data.shape} (Chirps x Samples)")

    # ---------------------------------------------------------
    # 方法 A: 分步进行 (Sequential 1D FFTs)
    # ---------------------------------------------------------
    # 步骤 1: Range FFT (沿着 Fast Time / Samples 维度, axis=1)
    range_profile = np.fft.fft(raw_data, axis=1)

    # (可选步骤: 这里通常会进行 MTI 杂波滤除)

    # 步骤 2: Doppler FFT (沿着 Slow Time / Chirps 维度, axis=0)
    # 注意：通常需要 fftshift 将零速移到中间
    rd_map_sequential = np.fft.fftshift(np.fft.fft(range_profile, axis=0), axes=0)

    # ---------------------------------------------------------
    # 方法 B: 同时进行 (Simultaneous 2D FFT)
    # ---------------------------------------------------------
    # 直接对 2D 矩阵进行 FFT2
    # 注意：fft2 默认也是先对行做，再对列做（或者反之，顺序不影响线性系统的结果）
    rd_map_simultaneous = np.fft.fftshift(np.fft.fft2(raw_data), axes=0)

    # ---------------------------------------------------------
    # 验证结果差异
    # ---------------------------------------------------------
    difference = np.abs(rd_map_sequential - rd_map_simultaneous)
    max_diff = np.max(difference)

    print(f"两种方法的最大误差值: {max_diff:.10e}")
    if max_diff < 1e-9:
        print("结论: 两种方法结果一致 (数学等价)。")
    else:
        print("结论: 结果存在显著差异。")

    # ---------------------------------------------------------
    # 可视化
    # ---------------------------------------------------------
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.title("Method A: Sequential (Range -> Doppler)")
    plt.imshow(20 * np.log10(np.abs(rd_map_sequential)), aspect='auto', cmap='jet')
    plt.xlabel("Range Bins")
    plt.ylabel("Doppler Bins")
    plt.colorbar(label="Power (dB)")

    plt.subplot(1, 2, 2)
    plt.title("Method B: Simultaneous 2D FFT")
    plt.imshow(20 * np.log10(np.abs(rd_map_simultaneous)), aspect='auto', cmap='jet')
    plt.xlabel("Range Bins")
    plt.ylabel("Doppler Bins")
    plt.colorbar(label="Power (dB)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_comparison()