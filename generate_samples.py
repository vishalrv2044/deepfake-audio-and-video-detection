import os
import numpy as np
from scipy.io.wavfile import write

def create_directory_structure():
    """Create the test sample directories."""
    dirs = ['test_samples', 'test_samples/real_audio', 'test_samples/fake_audio']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Created directory structure: 'test_samples/real_audio' and 'test_samples/fake_audio'")

def generate_synthetic_fake_audio():
    """
    Generates a purely mathematical sine wave and harsh clipping. 
    This has 0 biological prosody and flat spectral entropy, acting 
    like an extreme AI generated synthetic artifact.
    """
    sample_rate = 16000  # 16kHz
    duration = 3.0       # 3 seconds
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    # Pure tone synthesis (very robotic/fake)
    wave = 0.5 * np.sin(2 * np.pi * 440 * t)  
    
    # Add a harsh unnatural high-frequency artifact (common in poor generative models)
    artifact = 0.1 * np.sin(2 * np.pi * 7000 * t)
    wave += artifact
    
    # Normalize to 16-bit integer
    wave_int16 = np.int16(wave / np.max(np.abs(wave)) * 32767)
    
    file_path = os.path.join('test_samples', 'fake_audio', 'generated_synthetic_spoof.wav')
    write(file_path, sample_rate, wave_int16)
    print(f"Generated Fake Audio: {file_path}")

def generate_simulated_real_audio():
    """
    Generates a wave with complex variance and Gaussian natural background noise,
    mimicking a real microphone recording environment.
    """
    sample_rate = 16000
    duration = 3.0
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Complex natural-sounding frequencies (mimicking vocal chords varying)
    fundamental = np.sin(2 * np.pi * 200 * t + np.sin(10 * t)) # Pitch variance
    harmonics = 0.5 * np.sin(2 * np.pi * 400 * t) + 0.25 * np.sin(2 * np.pi * 800 * t)
    
    wave = fundamental + harmonics
    
    # Add natural gaussian noise room environment (White noise floor)
    noise = np.random.normal(0, 0.05, wave.shape)
    wave += noise
    
    # Normalizing
    wave_int16 = np.int16(wave / np.max(np.abs(wave)) * 32767)
    
    file_path = os.path.join('test_samples', 'real_audio', 'simulated_mic_recording.wav')
    write(file_path, sample_rate, wave_int16)
    print(f"Generated Real Audio Equivalent: {file_path}")

if __name__ == '__main__':
    create_directory_structure()
    generate_synthetic_fake_audio()
    generate_simulated_real_audio()
    print("\n✅ Successfully created test audio samples!")
