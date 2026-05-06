"""
train_model.py
dataset/ folder se saari images padhta hai,
LBPH (Local Binary Patterns Histograms) model train karta hai,
aur trainer/trainer.yml me save karta hai.
"""

import cv2
import os
import numpy as np
from datetime import datetime

# --- CONFIGURATION ---
DATASET_DIR = "dataset"
TRAINER_DIR = "trainer"
TRAINER_FILE = os.path.join(TRAINER_DIR, "trainer.yml")
LABEL_MAP_FILE = os.path.join(TRAINER_DIR, "label_map.npy")
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def get_images_and_labels(dataset_path):
    """
    Dataset folder se saari images aur uske corresponding labels nikalta hai.
    
    Returns:
        faces (list): Gray face images
        labels (list): Integer labels (user IDs)
        label_info (dict): {user_id: user_name} mapping
    """
    faces = []
    labels = []
    label_info = {}  # ID -> Name mapping
    
    # Dataset folder me kya kya hai
    if not os.path.exists(dataset_path):
        print(f"[ERROR] '{dataset_path}' folder nahi mila!")
        print("[INFO] Pehle collect_faces.py run karo data collect karne ke liye.")
        return None, None, None
    
    files = os.listdir(dataset_path)
    
    if not files:
        print(f"[ERROR] '{dataset_path}' folder khaali hai!")
        print("[INFO] Pehle collect_faces.py run karo.")
        return None, None, None
    
    print(f"[INFO] Dataset me {len(files)} files milein")
    
    # Har file ko parse karo
    for filename in files:
        if not filename.endswith(".jpg") and not filename.endswith(".png"):
            continue
        
        # Filename format: User.{id}.{sample}.jpg
        try:
            parts = filename.split(".")
            user_id = int(parts[1])
        except (IndexError, ValueError):
            print(f"[SKIP] Invalid filename: {filename}")
            continue
        
        # Image path banao
        filepath = os.path.join(dataset_path, filename)
        
        # Gray me padho
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"[SKIP] Image nahi padh saka: {filename}")
            continue
        
        # Faces list me add karo
        faces.append(img)
        labels.append(user_id)
        
        # Label info me naam daalo (pehli baar jab mile toh naam puchho)
        if user_id not in label_info:
            # Agar pehle se naam save hai toh use karo
            label_info[user_id] = f"User_{user_id}"
    
    # User ke naam manually puchho
    print("\n[INFO] Ab user ke naam daalo (jo dataset me hai):")
    for uid in sorted(label_info.keys()):
        name = input(f"  User ID {uid} ka naam: ").strip()
        if name:
            label_info[uid] = name
    
    return faces, labels, label_info


def train_model():
    """Main training function"""
    
    print("=" * 50)
    print("   FACE RECOGNITION MODEL TRAINING")
    print("=" * 50)
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)
    
    # Images aur labels lo
    faces, labels, label_info = get_images_and_labels(DATASET_DIR)
    
    if faces is None or len(faces) == 0:
        print("\n[FAILED] Training nahi ho saki — data nahi mila")
        return False
    
    print(f"\n[INFO] Total samples: {len(faces)}")
    print(f"[INFO] Unique users: {len(set(labels))}")
    
    # LBPH Recognizer banao
    # LBPH = Local Binary Patterns Histograms
    # Ye har face ke micro-patterns ko learn karta hai
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,     # Radius of circular LBP pattern
        neighbors=8,  # Number of neighbor pixels
        grid_x=8,     # Horizontal grid divisions
        grid_y=8,     # Vertical grid divisions
        threshold=80  # Confidence threshold (kam = zyada strict)
    )
    
    print("\n[INFO] Training shuru ho rahi hai...")
    print("[INFO] LBPH algorithm faces ke patterns learn kar raha hai...\n")
    
    # Train karo
    recognizer.train(faces, np.array(labels))
    
    # Trainer folder banao
    if not os.path.exists(TRAINER_DIR):
        os.makedirs(TRAINER_DIR)
        print(f"[INFO] '{TRAINER_DIR}' folder ban gaya")
    
    # Model save karo
    recognizer.save(TRAINER_FILE)
    print(f"[SAVED] Model save hua: {TRAINER_FILE}")
    
    # Label mapping save karo
    np.save(LABEL_MAP_FILE, label_info)
    print(f"[SAVED] Label map save hua: {LABEL_MAP_FILE}")
    
    # Training summary
    print("\n" + "=" * 50)
    print("   TRAINING COMPLETE!")
    print("=" * 50)
    print(f"  Total faces trained: {len(faces)}")
    print(f"  Users registered: {len(label_info)}")
    for uid, name in sorted(label_info.items()):
        count = labels.count(uid)
        print(f"    ID {uid}: {name} ({count} samples)")
    print("=" * 50)
    
    return True


# --- MAIN ---
if __name__ == "__main__":
    success = train_model()
    if success:
        print("\n[READY] Ab attendance_system.py run kar sakte ho!")
    else:
        print("\n[STOP] Pehle data collect karo, phir training karo")