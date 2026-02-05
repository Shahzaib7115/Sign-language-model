"""
Installation Verification Script
Run this to check if all libraries are installed and working correctly.
"""

import sys
import importlib

def check_package(package_name, import_name=None):
    if import_name is None:
        import_name = package_name
    
    print(f"Checking {package_name}...", end=" ")
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"[OK] Installed ({version})")
        return True
    except ImportError as e:
        print(f"[FAILED] FAILED: {e}")
        return False
    except AttributeError as e:
        print(f"[WARN]  Imported but has issues: {e}")
        return False

def check_mediapipe_solutions():
    print("Checking MediaPipe Solutions...", end=" ")
    try:
        import mediapipe as mp
        if hasattr(mp, 'solutions'):
            print("[OK] Working")
            return True
        else:
            print("[FAILED] FAILED: no attribute 'solutions'")
            return False
    except ImportError:
        print("[FAILED] FAILED: MediaPipe not installed")
        return False

def main():
    print("\n" + "="*50)
    print("VERIFYING INSTALLATION")
    print("="*50)
    
    packages = [
        ('tensorflow', 'tensorflow'),
        ('opencv-python', 'cv2'),
        ('mediapipe', 'mediapipe'),
        ('numpy', 'numpy'),
        ('requests', 'requests'),
        ('pyttsx3', 'pyttsx3'),
        ('flask', 'flask')
    ]
    
    all_good = True
    
    for pkg, imp in packages:
        if not check_package(pkg, imp):
            all_good = False
            
    # Specific check for the MediaPipe error you saw
    if not check_mediapipe_solutions():
        all_good = False
        
    print("="*50)
    
    if all_good:
        print("[OK] You are READY TO GO!")
        print("Run 'python setup_demo.py' next.")
    else:
        print("[FAILED] Some packages are missing or broken.")
        print("Try: pip install -r requirements.txt --force-reinstall")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
