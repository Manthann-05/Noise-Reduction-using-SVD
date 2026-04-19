import numpy as np
import librosa
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt
import os


# -----------------------------
# PATHS (SET THESE CORRECTLY)
# -----------------------------
speech_path = r"C:\datasets\speech_commands"
urban_path = r"C:\datasets\UrbanSound8K"


# -----------------------------
# Load metadata
# -----------------------------
metadata = pd.read_csv(os.path.join(urban_path, "metadata", "UrbanSound8K.csv"))


# -----------------------------
# Get speech file
# -----------------------------
def get_speech_file():
    for root, _, files in os.walk(speech_path):
        for file in files:
            if file.endswith(".wav"):
                path = os.path.join(root, file)
                print("Speech:", path)
                return path
    raise Exception("❌ No speech file found")


# -----------------------------
# Get noise file
# -----------------------------
def get_noise_file():
    row = metadata.iloc[0]
    fold = f"fold{row['fold']}"
    file_name = row['slice_file_name']

    path = os.path.join(urban_path, "audio", fold, file_name)

    if not os.path.exists(path):
        raise Exception(f"❌ Noise file not found: {path}")

    print("Noise:", path)
    return path


# -----------------------------
# Load audio
# -----------------------------
def load_audio(path):
    signal, sr = librosa.load(path, sr=None)
    return signal, sr


# -----------------------------
# Add noise
# -----------------------------
def add_noise(clean, noise):
    min_len = min(len(clean), len(noise))
    clean = clean[:min_len]
    noise = noise[:min_len]

    noise = noise / np.max(np.abs(noise))
    return clean + 0.3 * noise


# -----------------------------
# Hankel Matrix
# -----------------------------
def hankel_matrix(signal, L):
    N = len(signal)
    K = N - L + 1
    H = np.zeros((L, K))

    for i in range(L):
        H[i] = signal[i:i+K]

    return H


# -----------------------------
# Diagonal Averaging
# -----------------------------
def diagonal_averaging(H):
    L, K = H.shape
    N = L + K - 1

    result = np.zeros(N)
    count = np.zeros(N)

    for i in range(L):
        for j in range(K):
            result[i + j] += H[i, j]
            count[i + j] += 1

    return result / count


# -----------------------------
# Denoising (SVD)
# -----------------------------
def denoise(signal, L=80, k=15):
    H = hankel_matrix(signal, L)
    U, S, Vt = np.linalg.svd(H, full_matrices=False)

    S[k:] = 0
    H_k = U @ np.diag(S) @ Vt

    return diagonal_averaging(H_k)


# -----------------------------
# SNR
# -----------------------------
def compute_snr(clean, test):
    noise = test - clean
    return 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))


# -----------------------------
# Training
# -----------------------------
speech_file = get_speech_file()
noise_file = get_noise_file()

clean_signal, sr = load_audio(speech_file)
noise_signal, _ = load_audio(noise_file)

noisy_signal = add_noise(clean_signal, noise_signal)
denoised_signal = denoise(noisy_signal)

# Match length
min_len = min(len(clean_signal), len(denoised_signal))
clean_signal = clean_signal[:min_len]
noisy_signal = noisy_signal[:min_len]
denoised_signal = denoised_signal[:min_len]

# Results
print("SNR Before:", compute_snr(clean_signal, noisy_signal))
print("SNR After :", compute_snr(clean_signal, denoised_signal))

# Save
sf.write("noisy.wav", noisy_signal, sr)
sf.write("denoised.wav", denoised_signal, sr)

# Plot
plt.plot(clean_signal, label="Clean")
plt.plot(noisy_signal, label="Noisy", alpha=0.6)
plt.plot(denoised_signal, label="Denoised", alpha=0.8)
plt.legend()
plt.title("SVD Noise Reduction")
plt.show()

# plt.plot(clean_signal, label="Clean")
# plt.show()
# plt.plot(noisy_signal, label="Noisy", alpha=0.6)
# plt.show()
# plt.plot(denoised_signal, label="Denoised", alpha=0.8)
# plt.show()