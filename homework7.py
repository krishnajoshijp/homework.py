
import numpy as np

def major_chord(f, Fs):
    '''
    Generate a one-half-second major chord, based at frequency f,
    with sampling frequency Fs.

    @param:
    f (scalar): frequency of the root tone, in Hertz
    Fs (scalar): sampling frequency, in samples/second

    @return:
    x (array): a one-half-second waveform containing the chord
    '''

    N = int(0.5 * Fs)

    f1 = f
    f2 = f * 2**(4/12)
    f3 = f * 2**(7/12)

    n = np.arange(N)

    x1 = np.cos(2 * np.pi * f1 * n / Fs)
    x2 = np.cos(2 * np.pi * f2 * n / Fs)
    x3 = np.cos(2 * np.pi * f3 * n / Fs)

    x = x1 + x2 + x3

    return x


def dft_matrix(N):
    '''
    Create a DFT transform matrix, W, of size N.
    '''

    k = np.arange(N)
    n = np.arange(N)

    W = np.exp(-2j * np.pi * np.outer(k, n) / N)

    return W


def spectral_analysis(x, Fs):
    '''
    Find the three loudest frequencies in x.
    '''

    N = len(x)

    W = dft_matrix(N)

    X = W @ x

    magnitude = np.abs(X)

    frequencies = np.arange(N) * Fs / N

    # Use only positive frequencies
    half = N // 2

    magnitude = magnitude[:half]
    frequencies = frequencies[:half]

    # Find the three strongest frequency peaks
    indices = np.argsort(magnitude)[-3:]

    # Get the corresponding frequencies
    peaks = frequencies[indices]

    # Sort frequencies from smallest to largest
    peaks = np.sort(peaks)

    f1, f2, f3 = peaks

    return f1, f2, f3
