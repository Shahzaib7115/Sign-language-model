# American Sign Language (ASL) Reference Guide

## 📚 Complete Dataset Overview

This dataset collector captures **51 different sign language gestures**:
- **26 Alphabet Letters** (A-Z)
- **10 Numbers** (0-9)
- **15 Common Phrases/Words**

---

## 🔤 ALPHABET (A-Z)

### Letters A-E
- **A**: Closed fist with thumb on the side
- **B**: Flat hand, fingers together pointing up, thumb across palm
- **C**: Curved hand forming a 'C' shape
- **D**: Index finger up, other fingers touch thumb (forming a 'D')
- **E**: Fingers curled down, thumb across fingertips

### Letters F-J
- **F**: Index and thumb form a circle, other three fingers up
- **G**: Fist sideways, index finger and thumb pointing out
- **H**: Index and middle finger extended sideways, thumb holds other fingers
- **I**: Pinky finger up, other fingers in fist
- **J**: Pinky finger up, draw a 'J' shape in the air

### Letters K-O
- **K**: Index and middle finger up in 'V', thumb between them
- **L**: Index finger up, thumb out (forming 'L' shape)
- **M**: Thumb under first three fingers, hand closed
- **N**: Thumb under first two fingers, hand closed
- **O**: Fingers and thumb form a circle (like 'OK' sign)

### Letters P-T
- **P**: Like 'K' but pointing down
- **Q**: Index finger and thumb pointing down
- **R**: Index and middle finger crossed
- **S**: Fist with thumb across fingers
- **T**: Thumb between index and middle finger, fist closed

### Letters U-Z
- **U**: Index and middle finger up together
- **V**: Index and middle finger up in 'V' shape (peace sign)
- **W**: Index, middle, and ring finger up
- **X**: Index finger bent like a hook
- **Y**: Thumb and pinky out (hang loose/shaka)
- **Z**: Draw a 'Z' shape in the air with index finger

---

## 🔢 NUMBERS (0-9)

- **0**: Fist or 'O' shape with fingers and thumb
- **1**: Index finger up, other fingers down
- **2**: Index and middle finger up (peace sign)
- **3**: Thumb, index, and middle finger up
- **4**: Four fingers up, thumb tucked
- **5**: All five fingers spread out
- **6**: Thumb and pinky touch, other three fingers up
- **7**: Thumb and ring finger touch, other fingers up
- **8**: Thumb and middle finger touch, other fingers up
- **9**: Thumb and index finger touch, other fingers up (like 'OK' but inverted)

---

## 💬 COMMON PHRASES & WORDS

### Greetings & Politeness
- **Hello**: Open hand, salute motion from forehead
- **Goodbye**: Open palm, wave fingers down
- **Welcome**: Open hand sweeping motion from side to center
- **Thanks/Thank You**: Fingers touch chin, move hand forward
- **Please**: Flat hand, circular motion on chest
- **Sorry**: Fist making circular motion on chest

### Responses
- **Yes**: Fist nodding motion (like head nodding)
- **No**: Index and middle finger snap together with thumb (like scissors)
- **Good**: Flat hand touches chin, moves forward
- **Bad**: Flat hand touches chin, moves down and away

### Important Words
- **Help**: Fist on flat palm, lift both hands up
- **Stop**: Flat hand, chopping motion downward
- **I Love You**: Thumb, index, and pinky up (combines I, L, Y)
- **Friend**: Index fingers hook together, then switch
- **Family**: Both hands form 'F' sign, circle around each other

---

## 📊 Dataset Statistics

**Total Data Points:**
- 51 actions × 30 sequences × 30 frames = **45,900 frames**
- Each frame contains 21 hand landmarks × 3 coordinates (x, y, z) = **63 data points**
- **Total data points: 2,886,700**

**Estimated Collection Time:**
- ~90 minutes for complete dataset
- Can be done in multiple sessions (press 'q' to save progress)

**Storage:**
- Each .npy file: ~500 bytes
- Total storage: ~23 MB

---

## 💡 Tips for Best Results

### Lighting & Setup
✅ Use bright, even lighting
✅ Avoid backlighting (don't sit in front of a window)
✅ Plain background works best
✅ Position camera at chest/face level

### Hand Position
✅ Keep hand clearly visible in frame
✅ Maintain consistent distance from camera
✅ Vary angles slightly between sequences for robustness
✅ Keep movements smooth and natural

### Data Quality
✅ Hold each gesture steady for the full 30 frames
✅ Make gestures clear and distinct
✅ Use the 2-second breaks to reset properly
✅ Stay consistent within each action

### Session Management
✅ Take breaks every 15-20 minutes to avoid fatigue
✅ You can quit anytime with 'q' - progress is saved
✅ Collect similar gestures together (all alphabet, then numbers, etc.)
✅ Review a few saved files to ensure quality

---

## 🎯 Next Steps After Collection

Once you've collected the dataset, you can:

1. **Train a Machine Learning Model** (LSTM, GRU, or Transformer)
2. **Build a Real-Time Recognition System**
3. **Create a Sign Language Translator App**
4. **Expand with more gestures or custom signs**

---

## 📁 Folder Structure

```
MP_Data/
├── A/
│   ├── 0/ (30 .npy files: 0.npy, 1.npy, ..., 29.npy)
│   ├── 1/ (30 .npy files)
│   └── ... (up to 29/)
├── B/
│   └── ... (same structure)
├── ... (all alphabet letters)
├── 0/
│   └── ... (number gestures)
├── ... (all numbers)
├── Hello/
│   └── ... (phrase gestures)
└── ... (all phrases)
```

Each .npy file contains a flattened array of 63 values:
- 21 landmarks × 3 coordinates (x, y, z)

---

## 🚀 Ready to Start?

Run the script and follow the on-screen instructions:
```bash
python sign_language_data_collector.py
```

**Good luck with your sign language dataset! 🤟**
