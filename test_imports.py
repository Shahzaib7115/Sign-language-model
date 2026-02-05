
try:
    import mediapipe as mp
    print(f"MediaPipe imported: {mp}")
    try:
        print(f"Solutions: {mp.solutions}")
        print("✅ MediaPipe Solutions found!")
    except AttributeError:
        print("❌ MediaPipe found, but 'solutions' is missing.")
        print("   This hints at a corrupted install or Python 3.13 incompatibility.")
except ImportError:
    print("❌ MediaPipe NOT installed.")

try:
    import tensorflow as tf
    print(f"TensorFlow imported: {tf.__version__}")
except ImportError:
    print("❌ TensorFlow NOT installed.")
