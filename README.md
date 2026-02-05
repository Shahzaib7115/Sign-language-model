# 🤟 SignSync - AI-Powered Sign Language Recognition System

A complete real-time sign language recognition system that converts sign gestures into fluent English sentences using LSTM neural networks and AI language models.

## 🌟 Features

- **Real-time Hand Detection**: Uses MediaPipe for accurate hand landmark tracking
- **LSTM Neural Network**: Deep learning model trained on custom sign language dataset
- **AI Sentence Generation**: Integrates with Ollama (Llama 3) to convert words into fluent sentences
- **Text-to-Speech**: Speaks generated sentences using pyttsx3
- **Comprehensive Dataset**: Supports 26 letters, 10 numbers, and 15 common phrases
- **Smart Duplicate Prevention**: Cooldown system prevents word spam
- **Visual Feedback**: Real-time confidence scores and word collection display

## 📋 Prerequisites

- Python 3.8 or higher
- Webcam
- Ollama installed locally (for sentence generation)
- GPU recommended (but not required) for training

## 🚀 Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama

Download and install Ollama from [ollama.ai](https://ollama.ai)

Then pull the Llama 3 model:

```bash
ollama pull llama3
```

Start Ollama server:

```bash
ollama serve
```

## 📊 Complete Workflow

### Phase 1: Data Collection

Collect sign language gesture data for training the model.

**Actions to collect:**
- **Alphabet**: A-Z (26 letters)
- **Numbers**: 0-9 (10 digits)
- **Phrases**: Hello, Thanks, Please, Sorry, Yes, No, Help, Stop, Good, Bad, Friend, Family, ILoveYou, Goodbye, Welcome

**Run the data collector:**

```bash
python sign_language_data_collector.py
```

**What it does:**
- Records 30 sequences per action
- Each sequence contains 30 frames (~1 second)
- Extracts 63 keypoints per frame (21 hand landmarks × 3 coordinates)
- Saves data as `.npy` files in `MP_Data/` folder

**Tips:**
- Position yourself in good lighting
- Keep hand clearly visible
- Perform gestures consistently
- Take breaks to avoid fatigue
- Press 'q' to quit and save progress

**Expected time:** ~45-60 minutes for all actions

### Phase 2: Model Training

Train the LSTM neural network on your collected data.

```bash
python train_model.py
```

**Returns:**
- `signsync_model.h5` - Final trained model
- `training_history.png` - Accuracy/loss plots
- `confusion_matrix.png` - Model performance visualization
- TensorBoard logs in `logs/fit/`

**Expected time:** 30-90 minutes (depends on hardware)

### Phase 3: Real-Time Recognition (The Final App)

Use the trained model for real-time sign language recognition with AI sentence generation.

**Make sure Ollama is running:**

```bash
ollama serve
```

**Run the recognition system:**

```bash
python real_time_recognition.py
```

**How to use:**

1. **Perform sign gestures** in front of the camera
2. **Words are collected** when confidence > 80%
3. **Press SPACE** to generate a fluent sentence from collected words
4. **AI generates** a natural sentence using Ollama
5. **System speaks** the sentence using text-to-speech
6. **Press 'c'** to clear collected words
7. **Press 'q'** to quit

**Example workflow:**
```
Perform: "Hello" → "I" → "Love" → "You"
Collected: [Hello, I, Love, You]
Press SPACE
AI generates: "Hello, I love you!"
System speaks: "Hello, I love you!"
```

## ⚡ Quick Demo

Want to see the interface without collecting 90 minutes of data?

1. Run the magic setup script:
   ```bash
   python setup_demo.py
   ```
   (This creates a dummy model so the app can launch)

2. Run the app:
   ```bash
   python real_time_recognition.py
   ```

## 🎯 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SIGN LANGUAGE RECOGNITION                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │   Webcam Input   │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  MediaPipe Hands │
                    │  (Hand Detection)│
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Extract Keypoints│
                    │   (63 features)  │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │  Buffer 30 Frames│
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │   LSTM Model     │
                    │  (Prediction)    │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Confidence > 80%?│
                    └────────┬─────────┘
                             │ Yes
                             ▼
                    ┌──────────────────┐
                    │  Collect Word    │
                    │ (No Duplicates)  │
                    └────────┬─────────┘
                             │
                    User presses SPACE
                             │
                             ▼
                    ┌──────────────────┐
                    │  Ollama (Llama3) │
                    │ Sentence Generator│
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │   pyttsx3 TTS    │
                    │  (Speak Sentence)│
                    └──────────────────┘
```

## 📁 Project Structure

```
Ai project/
├── sign_language_data_collector.py  # Phase 1: Data collection
├── train_model.py                   # Phase 2: Model training
├── real_time_recognition.py         # Phase 3: Real-time recognition (Final App)
├── setup_demo.py                    # Quick setup for testing
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── MP_Data/                         # Collected dataset (generated)
└── signsync_model.h5               # Trained model (generated)
```

## 🔧 Configuration

### Adjust Confidence Threshold

In `real_time_recognition.py`:

```python
CONFIDENCE_THRESHOLD = 0.8  # Change to 0.7 for more lenient recognition
```

### Change Ollama Model

In `real_time_recognition.py`:

```python
OLLAMA_MODEL = "llama3"  # Change to "llama2" or other models
```

### Modify Actions

Edit the action lists in all three scripts to match:

```python
ALPHABET = ['A', 'B', 'C', ...]
NUMBERS = ['0', '1', '2', ...]
PHRASES = ['Hello', 'Thanks', ...]
```

## 🐛 Troubleshooting

### Model Not Found
```
❌ ERROR: Model file 'signsync_model.h5' not found!
```
**Solution:** Run `python train_model.py` (or `setup_demo.py` for testing).

### Ollama Connection Error
```
❌ Cannot connect to Ollama. Make sure Ollama is running!
```
**Solution:** Start Ollama with `ollama serve` in a separate terminal.

### Low Accuracy
- Collect more training data
- Ensure consistent gesture performance
- Improve lighting conditions
- Train for more epochs

### Camera Not Working
- Check camera permissions
- Ensure no other app is using the camera
- Try changing camera index in code: `cv2.VideoCapture(1)`

## 🎓 Technical Details

### Input Shape
- **Sequence Length**: 30 frames
- **Keypoints per Frame**: 63 (21 landmarks × 3 coordinates)
- **Total Input Shape**: (30, 63)

### Model Architecture
- 3 LSTM Layers (128, 256, 128 units)
- 2 Dense Layers (128, 64 units)
- 1 Output Layer (Softmax)
- Dropout for regularization (0.3)

---

**Built with ❤️ for the deaf and hard-of-hearing community**
