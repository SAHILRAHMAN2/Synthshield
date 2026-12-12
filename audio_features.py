"""LFCC feature extraction for the LCNN_LFCC audio model (copied from AUDIO_DEEPFAKE.ipynb settings)."""
import numpy as np
import librosa
from scipy.fft import dct

SR = 16000
DURATION = 6
MAX_LENGTH = SR * DURATION
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
N_FILTERS = 80
N_LFCC = 60


def create_linear_filterbank(sr=SR, n_fft=N_FFT, n_filters=N_FILTERS):
    frequencies = np.linspace(0, sr / 2, n_fft // 2 + 1)
    filter_points = np.linspace(0, sr / 2, n_filters + 2)
    fb = np.zeros((n_filters, len(frequencies)), dtype=np.float32)
    for i in range(n_filters):
        left, center, right = filter_points[i], filter_points[i + 1], filter_points[i + 2]
        fb[i] = np.maximum(0, np.minimum((frequencies - left) / (center - left), (right - frequencies) / (right - center)))
    return fb


FILTERBANK = create_linear_filterbank()


def extract_lfcc_array(audio):
    """audio: mono float32 numpy array already at 16 kHz. Returns [60, frames] float32."""
    audio = np.asarray(audio, dtype=np.float32)[:MAX_LENGTH]
    if len(audio) == 0:
        raise ValueError("empty audio")
    if len(audio) < MAX_LENGTH:
        audio = np.pad(audio, (0, MAX_LENGTH - len(audio)))
    audio = librosa.effects.preemphasis(audio)
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    power = np.abs(stft) ** 2
    log_energy = np.log(np.dot(FILTERBANK, power) + 1e-10)
    lfcc = dct(log_energy, type=2, axis=0, norm="ortho")[:N_LFCC]
    mean = np.mean(lfcc, axis=1, keepdims=True)
    std = np.std(lfcc, axis=1, keepdims=True)
    return ((lfcc - mean) / (std + 1e-6)).astype(np.float32)
