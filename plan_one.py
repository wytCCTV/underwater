from fractions import Fraction
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from uwa_channels import noisegen, replay


# ==========================================
# 1. Physical parameters and OFDM settings
# ==========================================
fc = 13000
B = 10000
fs = 48000

N = 1024
CP = 256

pilot_spacing = 8
pilot_indices = np.arange(0, N, pilot_spacing)
data_indices = np.setdiff1d(np.arange(N), pilot_indices)
pilot_symbols = np.ones(len(pilot_indices), dtype=complex)

T_preamble = 0.05
gap_duration = 0.05

array_index = (0,)
random_seed = 20260423
frames_per_snr = 20

# Adaptive timing search is centered around the old fixed boundary (-5 samples),
# but the final timing point is chosen by a normalized CP-consistency metric.
timing_search_radius = 32
default_guard_margin = 5

# The equalizer is now truly configurable.
equalizer_mode = "MMSE"  # valid options: "ZF", "MMSE"

base_dir = Path(__file__).resolve().parent
channel_file = base_dir / "uwa_channels" / "blue" / "blue_1.mat"
noise_file = base_dir / "uwa_channels" / "blue" / "blue_1_noise.mat"
ber_figure_file = base_dir / "stage1_ber_curve.png"
result_file = base_dir / "stage1_results.npz"


def qpsk_modulate(bits):
    """Map two bits to one QPSK symbol."""
    return (2 * bits[:, 0] - 1) + 1j * (2 * bits[:, 1] - 1)


def qpsk_demodulate(symbols):
    """Hard-decision QPSK demodulation."""
    return np.stack(
        [
            (symbols.real > 0).astype(int),
            (symbols.imag > 0).astype(int),
        ],
        axis=1,
    )


def generate_legacy_noise(input_shape, fs_hz, sensor_indices, noise):
    """Adapt legacy uwa-channels noise files with Fs/h/sigma fields."""
    noise_fs = float(np.asarray(noise["Fs"])[0, 0])
    noise_filter = np.asarray(noise["h"])
    sigma = np.asarray(noise["sigma"])

    sample_count = int(np.ceil(input_shape[0] / fs_hz * noise_fs))
    white_noise = np.random.randn(sample_count, sigma.shape[0])
    correlated_noise = white_noise @ np.linalg.cholesky(sigma).T

    selected_noise = np.zeros((sample_count, len(sensor_indices)))
    for out_idx, sensor_idx in enumerate(sensor_indices):
        selected_noise[:, out_idx] = signal.fftconvolve(
            correlated_noise[:, sensor_idx],
            noise_filter[sensor_idx, :],
            mode="same",
        )

    resample_ratio = Fraction(fs_hz / noise_fs).limit_denominator()
    return signal.resample_poly(
        selected_noise,
        resample_ratio.numerator,
        resample_ratio.denominator,
        axis=0,
    )[: input_shape[0], :]

# ==========================================
#随机比特
 #→ QPSK调制
 #→ 频域OFDM符号
 #→ IFFT（变成时域）
 #→ 加循环前缀（CP）
 #→ 拼接前导（LFM）+保护间隔
 #→ 重采样
 #→ 上变频（变成真实发射信号）
# ==========================================
def build_ofdm_frame():
    """Build one passband OFDM frame with pilots, LFM preamble, and guard interval."""
    tx_data_bits = np.random.randint(0, 2, size=(len(data_indices), 2))

    tx_symbols_freq = np.zeros(N, dtype=complex)
    tx_symbols_freq[data_indices] = qpsk_modulate(tx_data_bits)
    tx_symbols_freq[pilot_indices] = pilot_symbols

    tx_symbols_time = np.fft.ifft(tx_symbols_freq) * np.sqrt(N)
    ofdm_baseband = np.concatenate([tx_symbols_time[-CP:], tx_symbols_time])

    t_pre = np.arange(0, T_preamble, 1 / B)
    k_chirp = B / T_preamble
    preamble_tx = np.exp(1j * 2 * np.pi * (-B / 2 * t_pre + 0.5 * k_chirp * t_pre**2))

    gap = np.zeros(int(gap_duration * B))
    baseband_tx_frame = np.concatenate([preamble_tx, gap, ofdm_baseband])

    baseband_tx_resampled = signal.resample_poly(baseband_tx_frame, up=24, down=5)
    t_tx = np.arange(len(baseband_tx_resampled)) / fs
    passband_tx = np.real(baseband_tx_resampled * np.exp(1j * 2 * np.pi * fc * t_tx))

    return passband_tx, preamble_tx, gap, tx_symbols_freq, tx_data_bits

# ==========================================
# 频带发射信号 (passband_tx)
# → 验证并读取实测 HDF5/MAT 数据文件 (信道与噪声数据)
# → 实测水声信道回放 (与多径信道冲激响应卷积，引入多普勒/时延扩展)
# → 阵列维度压缩 (np.squeeze 扁平化处理)
# → 真实海洋噪声生成及匹配 (基于给定 fs 和 array_index)
#    ├── 新格式数据: 调用 noisegen() 直接生成
#    └── 旧格式数据: 调用 generate_legacy_noise() (白噪声 → 注入空间相关性 → 频域着色 → 重采样)
# → 输出：畸变后的接收信号 (channel_output) + 匹配的海洋有色噪声 (noise_output)
# ==========================================

def replay_channel_and_noise(passband_tx):
    """Replay the passband signal through the measured channel and generate matched noise."""
    if not channel_file.exists():
        raise FileNotFoundError(f"Channel file not found: {channel_file}")
    if not noise_file.exists():
        raise FileNotFoundError(f"Noise file not found: {noise_file}")

    with h5py.File(str(channel_file), "r") as channel, h5py.File(str(noise_file), "r") as noise:
        channel_output = replay(passband_tx, fs, array_index=array_index, channel=channel)
        channel_output = np.squeeze(channel_output)

        if "beta" in noise:
            noise_output = noisegen(
                (channel_output.shape[0], 1),
                fs,
                array_index=array_index,
                noise=noise,
            )
        else:
            noise_output = generate_legacy_noise(
                (channel_output.shape[0], 1),
                fs,
                sensor_indices=array_index,
                noise=noise,
            )

    return channel_output, np.squeeze(noise_output)

# ==========================================
# 接收端频带信号 (passband_rx)
# → 生成时间向量 (t_rx)
# → 数字混频/下变频 (乘 e^(-j*2*pi*fc*t)，将频谱从 fc 搬移到 0 Hz 基带)
# → 设计低通滤波器 (4阶 Butterworth，截止频率为 B/2)
# → 零相移低通滤波 (滤除 -2fc 处的高频镜像和带外海洋噪声，保证不破坏相位)
# → 多相重采样/抽取 (按 5/24 比例降低采样率，丢弃冗余数据，减轻后续算力负担)
# → 输出：基带复信号 (Baseband Signal)
# ==========================================
def passband_to_baseband(passband_rx):
    """Downconvert, low-pass filter, and decimate the received passband signal."""
    t_rx = np.arange(len(passband_rx)) / fs
    baseband_rx_raw = passband_rx * np.exp(-1j * 2 * np.pi * fc * t_rx)

    b, a = signal.butter(4, (B / 2) / (fs / 2), "low")
    baseband_rx_filtered = signal.filtfilt(b, a, baseband_rx_raw)
    return signal.resample_poly(baseband_rx_filtered, up=5, down=24)

# ==========================================
# 接收信号时间轴定位
# → 起点: 帧同步峰值位置 (sync_idx)
# → 跳过前导信号 (len(preamble_tx): 越过 LFM 波形本身)
# → 跳过保护间隔 (len(gap): 等待前导信号的水下多径“回音”彻底消散)
# → 加上时延微调 (timing_offset: 硬件收发延迟补偿 / 最强多径对齐微调)
# ================= 此时到达 start_idx (OFDM 符号的绝对起点) =================
# → 跳过循环前缀 (CP: 越过吸收了多径干扰的 CP 段，这部分数据不参与解调)
# ================= 此时到达 payload_start (有效数据窗口起点) =================
# → 加上 FFT 窗口长度 (N: OFDM 的子载波/有效数据点数)
# ================= 此时到达 payload_end (有效数据窗口终点) =================
# → 输出：OFDM 整体起点 (start_idx), 有效数据起点 (payload_start), 终点 (payload_end)
# ==========================================
def estimate_sync_index(baseband_rx, preamble_tx):
    """Estimate the frame start by correlating the received signal with the LFM preamble."""
    correlation = signal.correlate(baseband_rx, preamble_tx, mode="valid")
    sync_idx = int(np.argmax(np.abs(correlation)))
    sync_peak = float(np.max(np.abs(correlation)))
    return sync_idx, sync_peak

# ==========================================
# 接收信号时间轴定位 (基于基带采样点索引)
# → 起点: 帧同步峰值位置 (sync_idx)
# → 跳过前导信号 (len(preamble_tx): 越过 LFM 波形本身)
# → 跳过保护间隔 (len(gap): 等待水下多径“回音”彻底消散)
# → 加上时延微调 (timing_offset: 硬件收发延迟补偿 / 多径对齐微调)
# ================= 此时到达 start_idx (OFDM 整体结构的绝对起点) =================
# → 跳过循环前缀 (CP: 越过吸收了多径干扰的 CP 段，这部分不参与解调)
# ================= 此时到达 payload_start (有效数据窗口起点) =================
# → 加上 FFT 窗口长度 (N: OFDM 的核心数据点数)
# ================= 此时到达 payload_end (有效数据窗口终点) =================
# → 输出：OFDM 整体起点(start_idx), 数据起点(payload_start), 数据终点(payload_end)
# ==========================================
def get_payload_bounds(preamble_tx, gap, sync_idx, timing_offset):
    """Return OFDM payload boundaries in baseband sample indices."""
    start_idx = sync_idx + len(preamble_tx) + len(gap) + timing_offset
    payload_start = start_idx + CP
    payload_end = payload_start + N
    return start_idx, payload_start, payload_end

# ==========================================
# 接收基带信号 (baseband_rx) & 候选时延微调量 (timing_offset)
# → 调用 get_payload_bounds() 计算出目标提取边界
# → 边界安全性校验 (越界检测)
#    ├── 起点 < 0 ? (可能是假同步点，或者录音文件截取偏了)
#    ├── 终点 > 总长度 ? (说明 OFDM 数据帧的尾巴被截断了，数据不完整)
#    └── 若越界：返回 None (丢弃该无效帧，防止程序崩溃)
# → 数组切片：截取 [payload_start : payload_end]
# → 输出：长度严格等于 N 的纯净时域 OFDM 数据段 (复数矩阵)
# ==========================================
def extract_payload(baseband_rx, preamble_tx, gap, sync_idx, timing_offset):
    """Extract one OFDM payload after applying a candidate timing offset."""
    _, payload_start, payload_end = get_payload_bounds(preamble_tx, gap, sync_idx, timing_offset)

    if payload_start < 0 or payload_end > len(baseband_rx):
        return None

    return baseband_rx[payload_start:payload_end]
# ==========================================
# 计算循环前缀 (CP) 与数据尾部 (Tail) 的一致性 (用于精同步)
# → 调用 get_payload_bounds() 获取绝对起点 start_idx
# → 定位前端 CP 区间：[start_idx : start_idx + CP]
# → 定位尾部 Tail 区间：[start_idx + N : start_idx + N + CP] (即有效数据 N 的最后那一段)
# → 边界安全性校验 (越界则返回 None，容错处理)
# → 切片提取 cp_part (接收到的 CP) 和 tail_part (接收到的数据尾部)
# → 计算分子 (Numerator)：CP 与 Tail 之间的均方误差 (两段波形长得多不像)
# → 计算分母 (Denominator)：两段波形的平均能量之和 (加上 1e-12 防止除以零崩溃)
# → 输出：归一化的失配度量值 (范围通常在 0~1，值越小说明对齐得越准)
# ==========================================
def cp_consistency_metric(baseband_rx, preamble_tx, gap, sync_idx, timing_offset):
    """Normalized CP-tail mismatch metric. Lower is better."""
    start_idx, _, _ = get_payload_bounds(preamble_tx, gap, sync_idx, timing_offset)
    cp_start = start_idx
    cp_end = cp_start + CP
    tail_start = start_idx + N
    tail_end = tail_start + CP

    if cp_start < 0 or tail_end > len(baseband_rx):
        return None

    cp_part = baseband_rx[cp_start:cp_end]
    tail_part = baseband_rx[tail_start:tail_end]
    numerator = np.mean(np.abs(cp_part - tail_part) ** 2)
    denominator = np.mean(np.abs(cp_part) ** 2) + np.mean(np.abs(tail_part) ** 2) + 1e-12
    return float(numerator / denominator)

# ==========================================
# 频域信道估计 (基于最小二乘 LS 与 线性插值)
# → 提取导频位置的接收信号 (rx_symbols_freq[pilot_indices])
# → 最小二乘 (LS) 估计 (接收导频 ÷ 已知发送导频，得到导频处的信道响应 h_pilot)
# → 实部与虚部分离 (复数无法直接进行标准的 1D 线性插值)
# → 频域一维线性插值 (np.interp):
#    ├── 对实部进行全频带 (0 到 N-1) 插值
#    └── 对虚部进行全频带 (0 到 N-1) 插值
# → 实部虚部重新重组 (形成全频带复数信道响应 h_full_ls)
# → 输出：导频处信道估计 (h_pilot_ls) + 全频带信道估计 (h_full_ls)
# ==========================================
def estimate_channel_from_pilots(rx_symbols_freq):
    """Estimate full-band channel response by LS on pilots plus complex interpolation."""
    h_pilot_ls = rx_symbols_freq[pilot_indices] / pilot_symbols
    h_full_ls = np.interp(np.arange(N), pilot_indices, h_pilot_ls.real) + 1j * np.interp(
        np.arange(N),
        pilot_indices,
        h_pilot_ls.imag,
    )
    return h_pilot_ls, h_full_ls

# ==========================================
# 基于 CP 一致性的自适应精同步搜索 (取代固定的经验时延)
# → 划定搜索范围 (candidate_offsets: 在粗同步点附近划定一个滑动窗口)
# → 遍历每个候选偏移量 (开始逐一试错)：
#    ├── [1] 算误差：计算当前偏移量下的 CP 失配度 (cp_metric)
#    ├── [2] 切数据：按当前偏移量提取 N 个有效 OFDM 数据 (rx_payload)
#    ├── [3] 转频域：执行 FFT 将时域信号转换为频域符号 (除以 sqrt(N) 保证能量守恒)
#    ├── [4] 估信道：基于频域符号进行初步的 LS 信道估计 (h_full_ls)
#    └── [5] 竞标赛：如果当前 CP 误差比之前的都小，则把当前这一套结果“供起来” (存入 best_result)
# → 容错检测：如果一圈找下来都没有合法数据，则抛出异常
# → 输出：最优的一组解 (包含：最准的偏移量、最小的误差、解调后的频域数据、估计出的信道)
# ==========================================
def choose_timing_by_cp_consistency(baseband_rx, preamble_tx, gap, sync_idx):
    """Replace fixed guard_margin=5 with normalized CP-consistency search."""
    candidate_offsets = -default_guard_margin + np.arange(
        -timing_search_radius,
        timing_search_radius + 1,
    )
    best_result = None

    for timing_offset in candidate_offsets:
        cp_metric = cp_consistency_metric(baseband_rx, preamble_tx, gap, sync_idx, timing_offset)
        if cp_metric is None:
            continue

        rx_payload = extract_payload(baseband_rx, preamble_tx, gap, sync_idx, timing_offset)
        if rx_payload is None:
            continue

        rx_symbols_freq = np.fft.fft(rx_payload) / np.sqrt(N)
        _, h_full_ls = estimate_channel_from_pilots(rx_symbols_freq)

        if best_result is None or cp_metric < best_result["cp_metric"]:
            best_result = {
                "timing_offset": int(timing_offset),
                "cp_metric": cp_metric,
                "rx_symbols_freq": rx_symbols_freq,
                "h_full_ls": h_full_ls,
            }

    if best_result is None:
        raise ValueError("No valid OFDM payload found during adaptive timing search.")

    return best_result

# ==========================================
# 水声 OFDM 接收机主流程 (端到端物理层前端)
# → [1] 信号下变频: 频带接收信号 (passband_rx) -> 基带复信号 (baseband_rx)
# → [2] 帧粗同步 (捕获): 利用 LFM 前导做互相关，找到粗略起始点 (sync_idx) 和 置信度 (sync_peak)
# → [3] 自适应精同步与解调 (核心枢纽): 
#       基于 CP 一致性在 sync_idx 附近搜索最佳对齐点，
#       提取纯净 OFDM 数据并执行 FFT 转换到频域 (rx_symbols_freq)，
#       完成基准的 LS 全频带信道估计 (h_full_ls)。
# → 输出诊断级全量数据：(供后续解调、误码率分析或深度学习网络使用)
#    ├── 基带波形 (baseband_rx)
#    ├── 频域数据符号 (rx_symbols_freq)
#    ├── LS 信道估计响应 (h_full_ls)
#    ├── 粗同步位置及峰值 (sync_idx, sync_peak)
#    └── 精同步偏移及误差 (timing_offset, cp_metric)
# ==========================================
def receive_ofdm(passband_rx, preamble_tx, gap):
    """Recover one frequency-domain OFDM symbol using adaptive timing search."""
    baseband_rx = passband_to_baseband(passband_rx)
    sync_idx, sync_peak = estimate_sync_index(baseband_rx, preamble_tx)
    timing_result = choose_timing_by_cp_consistency(baseband_rx, preamble_tx, gap, sync_idx)

    return (
        baseband_rx,
        timing_result["rx_symbols_freq"],
        timing_result["h_full_ls"],
        sync_idx,
        sync_peak,
        timing_result["timing_offset"],
        timing_result["cp_metric"],
    )

# ==========================================
# 频域有效噪声方差估计 (用于后续 MMSE 均衡或软判决译码)
# → [1] 噪声下变频: 纯环境噪声 (passband_noise) -> 基带噪声 (baseband_noise)
# → [2] 截取等效窗口: 严格使用与信号相同的同步参数 (sync_idx, offset)，切出同位置的 N 个纯噪声点
# → [3] FFT 变换: 转入频域，并除以 sqrt(N) 保证能量守恒 (noise_symbols_freq)
# → [4] 提取有效子载波: 剔除边缘带外的虚拟子载波，仅取出数据承载位置 (data_indices) 的频域噪声
# → [5] 功率平均: 计算这些有效频域噪声复数样本的均方值 (即平均功率/方差 σ²)
# → 输出：等效频域噪声方差 (noise_variance_freq)
# ==========================================
def estimate_frequency_domain_noise_variance(passband_noise, preamble_tx, gap, sync_idx, timing_offset):
    """Estimate the effective noise variance after the full receiver chain in the FFT domain."""
    baseband_noise = passband_to_baseband(passband_noise)
    noise_payload = extract_payload(baseband_noise, preamble_tx, gap, sync_idx, timing_offset)

    if noise_payload is None:
        raise ValueError("Noise-only payload extraction failed when estimating FFT-domain variance.")

    noise_symbols_freq = np.fft.fft(noise_payload) / np.sqrt(N)
    noise_variance_freq = float(np.mean(np.abs(noise_symbols_freq[data_indices]) ** 2))
    return noise_variance_freq

# ==========================================
# 迫零均衡 (Zero-Forcing Equalization) - 通常用于基线对比或消融实验
# → 提取业务信道: 仅从全频带信道响应 (h_full_ls) 中挑出承载数据的子载波 (h_data)
# → 提取业务数据: 仅从接收到的频域符号 (rx_symbols_freq) 中挑出对应位置的数据 (y_data)
# → 逆向强行消除: 用接收数据除以信道响应 (Y / H)。(加上 1e-12 微小常量，防止由于深度衰落导致除以零崩溃)
# → 输出：恢复出的发送符号估计值，随后可直接送入星座图进行解映射判决
# ==========================================
def zf_equalize(rx_symbols_freq, h_full_ls):
    """ZF equalization for comparison or ablation."""
    h_data = h_full_ls[data_indices]
    y_data = rx_symbols_freq[data_indices]
    return y_data / (h_data + 1e-12)

# ==========================================
# 最小均方误差 (MMSE) 均衡 (克服水声信道频率选择性衰落的核心算法)
# → 提取业务信道: 仅从全频带信道响应中取出数据子载波分量 (h_data)
# → 提取业务数据: 仅从接收频域符号中取出对应数据 (y_data)
# → 计算 MMSE 均衡权重 (mmse_weight): 公式为 H* / (|H|^2 + σ²)
#    ├── 分子 (np.conj(h_data)): 对信道做共轭，完美消除多径带来的相位旋转
#    └── 分母 (|H|^2 + σ²): 信道能量加上噪声方差。σ² 作为正则化惩罚项，
#        防止在信道深衰落处 (|H| 接近 0) 因除以极小数而导致的噪声爆炸放大。
# → 信号补偿: 将权重矩阵乘以接收数据 (mmse_weight * y_data)
# → 输出：抑制了噪声放大效应、信噪比最优的复数发送符号估计值
# ==========================================
def mmse_equalize(rx_symbols_freq, h_full_ls, noise_variance_freq):
    """MMSE equalization using FFT-domain noise variance."""
    h_data = h_full_ls[data_indices]
    y_data = rx_symbols_freq[data_indices]
    mmse_weight = np.conj(h_data) / (np.abs(h_data) ** 2 + noise_variance_freq)
    return mmse_weight * y_data

# ==========================================
# 均衡器路由分发 (Equalizer Dispatcher) - 面向消融实验与基线对比
# → 读取配置: 获取当前系统设定的均衡模式 (转换为大写，防止大小写引起的 Bug)
# → 策略路由 (Strategy Routing):
#    ├── 命中 "ZF": 执行迫零均衡 (提供最基础的无偏差但在深衰落处会崩溃的性能基线)
#    └── 命中 "MMSE": 执行最小均方误差均衡 (结合噪声方差，提供传统算法的最优性能基线)
# → 安全兜底 (Fail-safe): 如果配置文件写错 (如 "ZF_MMSE" 或拼写错误)，立刻抛出崩溃异常，防止静默运行产生废数据
# → 输出：经过指定策略均衡后的复数数据符号，供后续 QPSK/QAM 解映射使用
# ==========================================
def equalize_symbols(rx_symbols_freq, h_full_ls, noise_variance_freq):
    """Dispatch the selected equalizer mode."""
    mode = equalizer_mode.upper()
    if mode == "ZF":
        return zf_equalize(rx_symbols_freq, h_full_ls)
    if mode == "MMSE":
        return mmse_equalize(rx_symbols_freq, h_full_ls, noise_variance_freq)
    raise ValueError(f"Unsupported equalizer_mode: {equalizer_mode}")

# ==========================================
# 最终判决与误码率计算 (BER Calculation)
# → 接收基带符号 (rx_equalized): 经过 ZF 或 MMSE 均衡后，尽力恢复出的复数符号
# → QPSK 解映射 (qpsk_demodulate): 根据复平面四大象限的边界，将复数“硬切”回 00/01/10/11 比特流
# → 错误统计 (np.sum !=): 逐位(Bit-by-Bit)比对接收比特与发送侧的黄金标准 (tx_data_bits)
# → 获取基数 (total_bits): 当前 OFDM 数据帧承载的总有效比特数
# → 计算终极 KPI (BER): 错误比特数 / 总比特数 (如 10^-3 代表每一千个比特错一个)
# → 输出：误码率比值, 错误总数, 总比特数, 以及解调出的完整 0/1 序列
# ==========================================
def calculate_ber(rx_equalized, tx_data_bits):
    """Hard-decision QPSK demodulation and BER calculation for one frame."""
    rx_bits = qpsk_demodulate(rx_equalized)
    bit_errors = int(np.sum(rx_bits != tx_data_bits))
    total_bits = int(tx_data_bits.size)
    return bit_errors / total_bits, bit_errors, total_bits, rx_bits

# ==========================================
# 目标信噪比(SNR)精确噪声注入模块
# → 计算信号功率 (signal_power): 提取经过水声多径信道后的纯信号平均能量 (均方值)
# → 计算原始噪声功率 (noise_power): 提取实测海洋环境噪声的平均能量
# → 推导目标噪声功率 (target_noise_power): 根据 dB 公式反推，目标噪声能量 = 信号能量 / (10^(SNR/10))
# → 计算幅度缩放因子 (noise_scale): 功率的比例开根号，得到时域幅度的乘法系数
# → 施加缩放 (scaled_noise): 将原始环境噪声波形按比例精准放大或缩小
# → 物理混合: 将多径信号与缩放后的噪声在时域上直接叠加
# → 输出：指定 SNR 下的混合接收信号, 最终叠加的噪声波形, 噪声幅度缩放系数
# ==========================================
def add_noise_at_snr(channel_output, noise_output, snr_db):
    """Scale measured noise to a target SNR."""
    signal_power = np.mean(np.abs(channel_output) ** 2)
    noise_power = np.mean(np.abs(noise_output) ** 2)
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    noise_scale = np.sqrt(target_noise_power / (noise_power + 1e-12))
    scaled_noise = noise_scale * noise_output
    return channel_output + scaled_noise, scaled_noise, noise_scale

# ==========================================
# 单帧水声 OFDM 物理层全链路仿真 (系统大管家)
# → [1] 发射端 (Tx): 打包生成包含前导(LFM)、导频和数据的完整 OFDM 频带发射帧
# → [2] 信道演化 (Channel): 信号穿过真实水声多径信道，获取干净的衰落信号与原始环境噪声
# → [3] 噪声注入 (Noise): 根据目标信噪比 (snr_db) 精确缩放噪声，并与衰落信号物理叠加
# → [4] 接收端前端 (Rx Front): 依次执行下变频、帧同步、提取截断、FFT 变换，以及初步的 LS 信道估计
# → [5] 噪声测量 (Noise Est.): 在频域精准测算落入有效数据子载波的等效噪声方差
# → [6] 信道均衡 (Equalization): 结合信道响应与噪声方差，执行 MMSE/ZF 均衡，对抗多径衰落
# → [7] 判决度量 (Demod & BER): 执行 QPSK 硬判决，与发送源比特逐位比对，计算出最终的误码率
# → 输出: 返回一个包含全链路所有核心中间变量、诊断信息和最终性能指标的超级字典
# ==========================================
def run_single_frame(snr_db):
    """Run one full Stage 1 frame at a given SNR and return all key outputs."""
    passband_tx, preamble_tx, gap, tx_symbols_freq, tx_data_bits = build_ofdm_frame()
    channel_output, noise_output = replay_channel_and_noise(passband_tx)
    passband_rx, scaled_noise, noise_scale = add_noise_at_snr(channel_output, noise_output, snr_db)

    (
        _baseband_rx,
        rx_symbols_freq,
        h_full_ls,
        sync_idx,
        sync_peak,
        timing_offset,
        cp_metric,
    ) = receive_ofdm(passband_rx, preamble_tx, gap)

    noise_variance_freq = estimate_frequency_domain_noise_variance(
        scaled_noise,
        preamble_tx,
        gap,
        sync_idx,
        timing_offset,
    )
    rx_equalized = equalize_symbols(rx_symbols_freq, h_full_ls, noise_variance_freq)
    frame_ber, bit_errors, total_bits, _ = calculate_ber(rx_equalized, tx_data_bits)

    return {
        "frame_ber": frame_ber,
        "bit_errors": bit_errors,
        "total_bits": total_bits,
        "sync_idx": sync_idx,
        "sync_peak": sync_peak,
        "timing_offset": timing_offset,
        "cp_metric": cp_metric,
        "noise_scale": noise_scale,
        "noise_variance_freq": noise_variance_freq,
        "tx_symbols_freq": tx_symbols_freq,
        "tx_data_bits": tx_data_bits,
        "rx_symbols_freq": rx_symbols_freq,
        "rx_equalized": rx_equalized,
        "h_full_ls": h_full_ls,
    }

# ==========================================
# 顶层批处理流水线：大规模数据聚合与性能基准评估
# → 设定随机种子: 确保消融实验的绝对可复现性 (np.random.seed)
# → 定义信噪比阶梯 (SNR List): 从极恶劣的 0dB 到极好的 24dB，步长为 3dB，构建标准的性能评估基座
# → 双层循环蒙特卡洛框架 (Monte Carlo Framework):
#    ├── 外层循环 (遍历各级 SNR): 初始化该 SNR 节点下的全量统计容器 (如：总误码数，同步偏移历史)
#    └── 内层循环 (每级 SNR 下跑满 frames_per_snr 帧):
#        ├── 反复召唤 run_single_frame() 核心引擎
#        ├── 像“吸尘器”一样将每一帧产出的指标（误码、同步点、多径响应、噪声方差）全部吸纳到内存列表中
#        └── 捕获并覆盖更新 example_xx 变量，留存最后一帧的高保真物理样本，供后续画星座图或调试使用
# → 统计折算 (BER Aggregation): 将每级 SNR 下千万个比特的错误累加除以总数，算出那无比平滑的、代表系统生命线的 BER
# → 终端实况转播 (print): 实时打印当前跑完的 SNR 节点战报，让等待仿真的深夜不再焦虑
# → 自动制图仪 (Matplotlib):
#    ├── 使用 semilogy (对数纵坐标) 绘制通信界极其经典的“瀑布图” (Waterfall Curve)
#    ├── 自动为曲线打上当前算法的标签 (LS + MMSE/ZF) 并落盘为高清图片
# → 终极封印 (np.savez):
#    将系统所有的基础配置参数、各 SNR 节点下的全景诊断矩阵、极其珍贵的 h_full_ls_all 信道估计库、以及单帧切片，
#    全部“脱水”压缩至一个独立的 .npz 文件中。这是整个 Stage 1 的数字标本，也是后续深度学习模型汲取养分的汪洋大海。
# ==========================================
def run_stage_one():
    """Run multi-frame Stage 1 BER evaluation and save all key intermediate results."""
    np.random.seed(random_seed)

    snr_db_list = np.arange(0, 25, 3)
    ber_list = []
    bit_error_list = []
    total_bits_list = []
    sync_idx_matrix = []
    sync_peak_matrix = []
    timing_offset_matrix = []
    cp_metric_matrix = []
    noise_scale_matrix = []
    noise_variance_freq_matrix = []
    h_full_ls_all = []

    example_tx_symbols_freq = None
    example_tx_data_bits = None
    example_rx_symbols_freq = None
    example_rx_equalized = None

    for snr_db in snr_db_list:
        snr_bit_errors = 0
        snr_total_bits = 0
        snr_sync_idx = []
        snr_sync_peak = []
        snr_timing_offset = []
        snr_cp_metric = []
        snr_noise_scale = []
        snr_noise_variance_freq = []
        snr_h_full_ls = []

        for _ in range(frames_per_snr):
            frame_result = run_single_frame(snr_db)
            snr_bit_errors += frame_result["bit_errors"]
            snr_total_bits += frame_result["total_bits"]
            snr_sync_idx.append(frame_result["sync_idx"])
            snr_sync_peak.append(frame_result["sync_peak"])
            snr_timing_offset.append(frame_result["timing_offset"])
            snr_cp_metric.append(frame_result["cp_metric"])
            snr_noise_scale.append(frame_result["noise_scale"])
            snr_noise_variance_freq.append(frame_result["noise_variance_freq"])
            snr_h_full_ls.append(frame_result["h_full_ls"])

            example_tx_symbols_freq = frame_result["tx_symbols_freq"]
            example_tx_data_bits = frame_result["tx_data_bits"]
            example_rx_symbols_freq = frame_result["rx_symbols_freq"]
            example_rx_equalized = frame_result["rx_equalized"]

        snr_ber = snr_bit_errors / snr_total_bits
        ber_list.append(snr_ber)
        bit_error_list.append(snr_bit_errors)
        total_bits_list.append(snr_total_bits)
        sync_idx_matrix.append(snr_sync_idx)
        sync_peak_matrix.append(snr_sync_peak)
        timing_offset_matrix.append(snr_timing_offset)
        cp_metric_matrix.append(snr_cp_metric)
        noise_scale_matrix.append(snr_noise_scale)
        noise_variance_freq_matrix.append(snr_noise_variance_freq)
        h_full_ls_all.append(snr_h_full_ls)

        print(
            f"SNR={snr_db:>2} dB | BER={snr_ber:.6f} "
            f"({snr_bit_errors}/{snr_total_bits}) | frames={frames_per_snr} | "
            f"timing_offset_mean={np.mean(snr_timing_offset):.2f}"
        )

    plt.figure(figsize=(7, 4.5))
    plt.semilogy(snr_db_list, ber_list, "o-", linewidth=1.8)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title(f"Stage 1 Baseline: LS + {equalizer_mode.upper()} Equalizer")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(ber_figure_file, dpi=160)
    plt.close()

    np.savez(
        result_file,
        fc=fc,
        B=B,
        fs=fs,
        N=N,
        CP=CP,
        pilot_spacing=pilot_spacing,
        pilot_indices=pilot_indices,
        data_indices=data_indices,
        snr_db_list=snr_db_list,
        frames_per_snr=frames_per_snr,
        timing_search_radius=timing_search_radius,
        default_guard_margin=default_guard_margin,
        equalizer_mode=equalizer_mode,
        ber_list=np.asarray(ber_list),
        bit_error_list=np.asarray(bit_error_list),
        total_bits_list=np.asarray(total_bits_list),
        sync_idx_matrix=np.asarray(sync_idx_matrix),
        sync_peak_matrix=np.asarray(sync_peak_matrix),
        timing_offset_matrix=np.asarray(timing_offset_matrix),
        cp_metric_matrix=np.asarray(cp_metric_matrix),
        noise_scale_matrix=np.asarray(noise_scale_matrix),
        noise_variance_freq_matrix=np.asarray(noise_variance_freq_matrix),
        h_full_ls_all=np.asarray(h_full_ls_all),
        example_tx_symbols_freq=example_tx_symbols_freq,
        example_tx_data_bits=example_tx_data_bits,
        example_rx_symbols_freq=example_rx_symbols_freq,
        example_rx_equalized=example_rx_equalized,
        random_seed=random_seed,
    )

    print("-" * 60)
    print(
        f"Stage 1 upgraded baseline complete: multi-frame BER + adaptive timing + LS + "
        f"{equalizer_mode.upper()}"
    )
    print(f"BER curve saved: {ber_figure_file}")
    print(f"Results saved: {result_file}")


if __name__ == "__main__":
    run_stage_one()
