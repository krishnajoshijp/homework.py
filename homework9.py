
import numpy as np

def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate energy using 25ms frames and 10ms frame steps.
    '''

    frame_length = int(0.025 * Fs)
    step = int(0.010 * Fs)

    frames = []
    energies = []

    for start in range(0, len(waveform) - frame_length + 1, step):
        frame = waveform[start:start + frame_length]
        frames.append(frame)
        energies.append(np.mean(frame ** 2))

    energies = np.array(energies)

    if len(energies) == 0 or np.max(energies) == 0:
        return []

    threshold = 0.1 * np.max(energies)

    active = energies > threshold

    segments = []
    start_frame = None

    for i in range(len(active)):
        if active[i] and start_frame is None:
            start_frame = i

        elif not active[i] and start_frame is not None:
            start_sample = start_frame * step
            end_sample = (i - 1) * step + frame_length

            segments.append(waveform[start_sample:end_sample])
            start_frame = None

    if start_frame is not None:
        start_sample = start_frame * step
        end_sample = (len(active) - 1) * step + frame_length

        segments.append(waveform[start_sample:end_sample])

    return segments


def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment.
    '''

    models = []

    frame_length = int(0.004 * Fs)
    step = int(0.002 * Fs)

    for segment in segments:

        # Pre-emphasis
        emphasized = np.append(
            segment[0],
            segment[1:] - 0.97 * segment[:-1]
        )

        # Divide into frames
        num_frames = 1 + (len(emphasized) - frame_length) // step

        if num_frames <= 0:
            continue

        frames = np.zeros((num_frames, frame_length))

        for i in range(num_frames):
            start = i * step
            frames[i, :] = emphasized[start:start + frame_length]

        # Calculate magnitude FFT
        mstft = np.abs(np.fft.fft(frames, axis=1))

        # Keep low-frequency half
        low_freq = mstft[:, :frame_length // 2]

        # Convert to decibels
        low_freq = np.maximum(0.001 * np.max(low_freq), low_freq)

        log_spectrum = 20 * np.log10(low_freq)

        # Average spectra
        model = np.mean(log_spectrum, axis=0)

        models.append(model)

    return models


def recognize_speech(testspeech, Fs, models, labels):
    '''
    Recognize speech by comparing cosine similarity.
    '''

    # Extract test speech segments
    segments = VAD(testspeech, Fs)

    # Convert segments into models
    test_models = segments_to_models(segments, Fs)

    Y = len(models)
    K = len(test_models)

    sims = np.zeros((Y, K))

    # Compare each test segment with each model
    for i in range(Y):
        for j in range(K):

            model = models[i]
            test = test_models[j]

            # Cosine similarity
            numerator = np.dot(model, test)

            denominator = (
                np.linalg.norm(model) * np.linalg.norm(test)
            )

            if denominator == 0:
                sims[i, j] = 0
            else:
                sims[i, j] = numerator / denominator

    # Find the most similar model for each segment
    test_outputs = []

    for j in range(K):
        best_model = np.argmax(sims[:, j])
        test_outputs.append(labels[best_model])

    return sims, test_outputs
