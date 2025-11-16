# Trigger Word Detection

![Sound Wave Visualization](images/sound.png)

## Overview

Trigger word detection enables devices to wake up upon hearing specific words - the technology behind "Alexa", "Hey Siri", and "OK Google". This project implements an automated system to detect the word "activate" in 10-second audio clips using deep learning. Instead of manually recording thousands of labeled audio samples, the model is trained on synthesized data created by combining background noise with positive and negative word clips.

## Problem Statement

Manual collection and labeling of audio data for trigger word detection is:
- **Time-consuming**: Recording diverse audio samples takes days
- **Expensive**: Requires multiple speakers and recording equipment  
- **Inconsistent**: Variable recording conditions affect quality
- **Limited**: Hard to capture all acoustic variations

This project demonstrates data synthesis techniques to generate unlimited training examples automatically.

## Dataset

### Audio Components
- **Activates**: Short clips (~1 second) of people saying "activate"
- **Negatives**: Random words other than "activate"  
- **Backgrounds**: 10-second environmental noise from libraries, cafes, offices

### Data Synthesis
Each training example is created by:
1. Starting with a 10-second background clip
2. Randomly inserting 0-4 "activate" clips
3. Randomly inserting 0-2 negative word clips
4. Ensuring no overlapping segments
5. Auto-generating labels (50 consecutive 1's after each "activate")

### Specifications
- **Sample Rate**: 44,100 Hz
- **Clip Duration**: 10 seconds (441,000 samples)
- **Spectrogram Input**: 5,511 time steps × 101 frequencies
- **Model Output**: 1,375 binary predictions
- **Training Set**: 32 synthesized examples
- **Dev Set**: 25 real recordings

## Model Architecture

### 3D Audio Processing Pipeline

![Sound Wave Visualization](images/model.png)

### Key Components

**Conv1D Layer**: Extracts acoustic features and reduces temporal dimension from 5511 to 1375 steps

**GRU Layers**: Two stacked Gated Recurrent Units capture temporal dependencies in the audio sequence

**TimeDistributed Dense**: Applies sigmoid activation at each time step for binary classification (activate detected or not)

### Why This Architecture?

- **1D Convolution**: Efficiently processes spectrogram data, reducing computation by 4×
- **Unidirectional GRU**: Focuses on past context (more realistic for real-time detection)
- **Aggressive Dropout (0.8)**: Prevents overfitting on small training set

## Loss Function and Metrics

### Binary Cross-Entropy Loss
Standard loss for binary classification at each time step.

### Evaluation
- **Accuracy**: ~90% on development set
- **Note**: Accuracy is inflated due to class imbalance (mostly 0's). Real-world performance evaluated by testing audio clips.

## Model Performance

**Training**: 3 hours on GPU with 4000 synthesized examples

**Detection Behavior**:
- Triggers chime when probability > 0.5 for 20+ consecutive time steps
- Prevents multiple chimes for single "activate" (75-step cooldown)
- Successfully detects "activate" in noisy environments

## Technologies Used

- **Deep Learning**: TensorFlow/Keras
- **Audio Processing**: Pydub, Scipy
- **Spectrograms**: Matplotlib
- **Data Handling**: NumPy



## Usage

### Load Pre-trained Model

```python
from tensorflow.keras.models import model_from_json

json_file = open('./models/model.json', 'r')
model = model_from_json(json_file.read())
json_file.close()
model.load_weights('./models/model.h5')
```

### Detect Trigger Word

```python
# Process audio file
prediction = detect_triggerword("audio.wav")

# Add chime on detection
chime_on_activate("audio.wav", prediction, threshold=0.5)
```

### Test with Your Own Audio

```python
# Preprocess your 10-second recording
your_filename = "my_audio.wav"
preprocess_audio(your_filename)

# Run detection
prediction = detect_triggerword(your_filename)
chime_on_activate(your_filename, prediction, chime_threshold=0.5)
```

## Key Functions

**`create_training_example()`**: Synthesizes a labeled training example by overlaying activate/negative clips on background

**`get_random_time_segment()`**: Returns random time position for inserting audio clips

**`is_overlapping()`**: Checks if new segment overlaps with existing segments

**`insert_audio_clip()`**: Inserts audio at non-overlapping random position

**`insert_ones()`**: Updates label vector with 50 consecutive 1's after "activate" detection

**`detect_triggerword()`**: Generates spectrogram and runs model prediction

**`chime_on_activate()`**: Adds chime sound when detection probability exceeds threshold

## Results

The model successfully detects "activate" in diverse acoustic conditions:
- Background noise (cafes, offices, streets)
- Multiple speakers with different accents
- Varying pronunciation speeds
- Real-world audio quality variations

Trained model achieves consistent performance on unseen audio clips from the development set.

## Future Improvements

- Real-time streaming audio support
- Multi-word trigger detection
- Speaker-independent fine-tuning
- Mobile deployment optimization
- Extended vocabulary support

---

**Note**: Pre-trained model weights included in `models/` directory for immediate testing.
