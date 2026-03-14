from rtlsdr import RtlSdr
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt    # all the libraries for capturing RF signals and plotting them. 





sdr = RtlSdr()
sdr.sample_rate = 2.4e6 # Hz           # the number of snapshot the device take every second 
sdr.center_freq = 467.5625e6 # Hz      # Listen to this frequency    
sdr.freq_correction = 60 # PPM
                                    

print(sdr.valid_gains_db)
sdr.gain = 49.6
print(sdr.gain)
fft_size = 8192
num_rows = 500
sdr.read_samples(2048) # to ignore the first 2k becuase it is just the noise 
x = sdr.read_samples(4096)

plt.plot(x.real)
plt.plot(x.imag)
plt.legend(["I", "Q"])
plt.xlabel("Sample index")
plt.ylabel("Amplitude")
plt.title("Time-domain signal")
plt.savefig("/home/zainab/Pictures/rtlsdr-gain.svg", bbox_inches='tight')
plt.close()

x = sdr.read_samples(fft_size*num_rows)
sdr.close()

spectrogram = np.zeros((num_rows, fft_size))
for i in range(num_rows):
    segment = x[i*fft_size : (i+1)*fft_size]
    spectrogram[i, :] = 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(segment))))
# Frequency axis in MHz
freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1/sdr.sample_rate)) / 1e6
# Time axis in seconds
times = np.arange(num_rows) * fft_size / sdr.sample_rate

plt.figure(figsize=(10,6))
plt.imshow(spectrogram, aspect='auto',
           extent=[freqs[0]+sdr.center_freq/1e6, freqs[-1]+sdr.center_freq/1e6, times[-1], times[0]],
           origin='lower', cmap='viridis')
plt.xlabel("Frequency [MHz]")
plt.ylabel("Time [s]")
plt.title("Spectrogram")
plt.colorbar(label="Power [dB]")
plt.savefig("/home/zainab/Pictures/spectrogram.svg", bbox_inches='tight')
plt.close()

