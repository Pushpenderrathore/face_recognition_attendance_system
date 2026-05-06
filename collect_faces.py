"""
collect_faces.py
Face data collect karta hai camera se.
Har user ke liye 30 samples store hoti hain dataset/ folder me.
"""

import cv2
import os
import numpy as np

# --- CONFIGURATION ---
DATASET_DIR = "dataset"
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
SAMPLES_PER_USER = 30
CAMERA_INDEX = 0  # 0 = default webcam

def create_dataset_dir():
    """dataset folder banata hai agar nahi hai"""
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"[INFO] '{DATASET_DIR}' folder ban gaya")

def get_next_user_id():
    """dataset me se sabse bada user ID nikalta hai, +1 return karta hai"""
    existing_files = os.listdir(DATASET_DIR)
    if not existing_files:
        return 1
    max_id = 0
    for fname in existing_files:
        try:
            # File naming: User.{id}.{sample}.jpg
            parts = fname.split(".")
            user_id = int(parts[1])
            if user_id > max_id:
                max_id = user_id
        except (IndexError, ValueError):
            continue
    return max_id + 1

def collect_faces(user_name, user_id=None):
    """
    Camera se face samples collect karta hai.
    
    Args:
        user_name (str): User ka naam (spaces hata ke lowercase)
        user_id (int): Optional - agar manually dena ho
    """
    create_dataset_dir()
    
    if user_id is None:
        user_id = get_next_user_id()
    
    # Naam me spaces nahi honi chahiye folder naming ke liye
    safe_name = user_name.replace(" ", "_").lower()
    
    # Haar Cascade loader
    face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    
    # Camera start
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("[ERROR] Camera nahi open ho rahi! Check karo camera connected hai ya nahi.")
        return False
    
    # Camera resolution set karo
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print(f"\n[INFO] User ID: {user_id}")
    print(f"[INFO] User Name: {user_name}")
    print(f"[INFO] {SAMPLES_PER_USER} samples collect honge")
    print("[INFO] Camera me face rakho... shuru ho raha hai!\n")
    
    sample_count = 0
    
    # Window ka naam
    window_name = f"Collecting: {user_name} (Sample: 0/{SAMPLES_PER_USER})"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("[ERROR] Frame nahi mil raha")
            break
        
        # Frame ko flip karo (mirror effect)
        frame = cv2.flip(frame, 1)
        
        # Gray me convert karo (detection ke liye)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Faces detect karo
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )
        
        for (x, y, w, h) in faces:
            # Face pe rectangle banao
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Face region extract karo
            face_roi = gray[y:y+h, x:x+w]
            
            # Sample save karo
            sample_count += 1
            filename = f"{DATASET_DIR}/User.{user_id}.{sample_count}.jpg"
            cv2.imwrite(filename, face_roi)
            
            # Display info
            info_text = f"Sample {sample_count}/{SAMPLES_PER_USER}"
            cv2.putText(frame, info_text, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, user_name, (x, y+h+25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            print(f"[SAVED] {filename}")
            
            # Agar 30 samples ho gaye toh break
            if sample_count >= SAMPLES_PER_USER:
                break
        
        # Window update
        cv2.setWindowTitle(window_name, 
                          f"Collecting: {user_name} (Sample: {sample_count}/{SAMPLES_PER_USER})")
        cv2.imshow(window_name, frame)
        
        # ESC ya 30 samples complete = exit
        key = cv2.waitKey(100) & 0xFF
        if key == 27 or sample_count >= SAMPLES_PER_USER:
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    if sample_count >= SAMPLES_PER_USER:
        print(f"\n[SUCCESS] {user_name} ke {sample_count} samples save ho gaye!")
        print(f"[INFO] User ID: {user_id} — yaad rakhna, attendance me ye ID use hoga")
        return True
    else:
        print(f"\n[WARNING] Sirf {sample_count} samples save hue, {SAMPLES_PER_USER} chahiye the")
        return False


# --- MAIN ---
if __name__ == "__main__":
    print("=" * 50)
    print("   FACE DATA COLLECTION MODULE")
    print("=" * 50)
    
    name = input("\nUser ka naam enter karo: ").strip()
    
    if not name:
        print("[ERROR] Naam nahi diya! Program band ho raha hai.")
    else:
        custom_id = input("Custom User ID do (Enter chhod do for auto): ").strip()
        if custom_id:
            try:
                custom_id = int(custom_id)
                collect_faces(name, custom_id)
            except ValueError:
                print("[ERROR] ID sirf number honi chahiye")
                collect_faces(name)
        else:
            collect_faces(name)