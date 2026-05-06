"""
attendance_system.py
MAIN APPLICATION - Tkinter UI ke sath
Camera se face detect karta hai, recognize karta hai,
aur attendance CSV file me save karta hai.
"""

import cv2
import os
import sys
import numpy as np
import csv
from datetime import datetime, date
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# --- CONFIGURATION ---
DATASET_DIR = "dataset"
TRAINER_DIR = "trainer"
TRAINER_FILE = os.path.join(TRAINER_DIR, "trainer.yml")
LABEL_MAP_FILE = os.path.join(TRAINER_DIR, "label_map.npy")
ATTENDANCE_DIR = "attendance"
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
CONFIDENCE_THRESHOLD = 70
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480


class FaceAttendanceSystem:
    """Main Application Class"""

    def __init__(self, root):
        self.root = root
        self.root.title("Automatic Face Attendance System")
        self.root.geometry("1100x750")
        self.root.resizable(True, True)
        self.root.configure(bg="#1a1a2e")

        # State variables
        self.camera_active = False
        self.cap = None
        self.recognizer = None
        self.label_map = {}
        self.face_detector = None
        self.marked_attendance = set()
        self.attendance_log = []
        self.video_loop_running = False

        # Colors - Sirf 6 digit hex (NO alpha like #ffffffcc)
        self.BG_DARK = "#1a1a2e"
        self.BG_CARD = "#16213e"
        self.BG_INPUT = "#0f3460"
        self.ACCENT = "#e94560"
        self.ACCENT2 = "#00d2ff"
        self.TEXT_WHITE = "#ffffff"
        self.TEXT_GRAY = "#a0a0b0"
        self.SUCCESS = "#00c853"
        self.WARNING = "#ffab00"

        # Load model
        self.load_model()

        # Build UI
        self.build_ui()

        # Window close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # ================================================================
    # MODEL LOADING
    # ================================================================

    def load_model(self):
        """Trained model aur label map load karta hai"""
        try:
            if os.path.exists(TRAINER_FILE):
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(TRAINER_FILE)
                print("[OK] Model load ho gaya")
            else:
                print("[WARNING] Model file nahi mili - pehle train karo")

            if os.path.exists(LABEL_MAP_FILE):
                self.label_map = np.load(LABEL_MAP_FILE, allow_pickle=True).item()
                print(f"[OK] {len(self.label_map)} users ka naam load hua")

            self.face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
            print("[OK] Face detector load ho gaya")

        except Exception as e:
            print(f"[ERROR] Model load nahi hua: {e}")

    def is_model_ready(self):
        """Check karta hai model ready hai ya nahi"""
        if self.recognizer is None:
            messagebox.showerror("Model Missing",
                "Trained model nahi mila!\n\n"
                "Pehle ye karo:\n"
                "1. python collect_faces.py\n"
                "2. python train_model.py\n"
                "3. Phir yeh app run karo")
            return False
        return True

    # ================================================================
    # UI BUILDING
    # ================================================================

    def build_ui(self):
        """Pura UI banata hai"""

        # ---- TOP HEADER BAR ----
        header = tk.Frame(self.root, bg=self.ACCENT, height=60)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header,
                 text="  AUTOMATIC FACE ATTENDANCE SYSTEM",
                 font=("Segoe UI", 18, "bold"),
                 bg=self.ACCENT, fg=self.TEXT_WHITE
                 ).pack(side=tk.LEFT, padx=20, pady=12)

        # Date/Time label - FIXED: #cccccc instead of #ffffffcc
        self.datetime_label = tk.Label(header,
            text="",
            font=("Segoe UI", 11),
            bg=self.ACCENT, fg="#cccccc"
        )
        self.datetime_label.pack(side=tk.RIGHT, padx=20)
        self.update_datetime()

        # ---- MAIN CONTENT AREA ----
        main_frame = tk.Frame(self.root, bg=self.BG_DARK)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Left side - Camera
        left_frame = tk.Frame(main_frame, bg=self.BG_DARK)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Camera card
        cam_card = tk.Frame(left_frame, bg=self.BG_CARD, bd=0,
                            highlightthickness=1, highlightbackground="#2a2a4a")
        cam_card.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        tk.Label(cam_card, text="  CAMERA FEED",
                 font=("Segoe UI", 11, "bold"),
                 bg=self.BG_CARD, fg=self.ACCENT2, anchor="w"
                 ).pack(fill=tk.X, padx=15, pady=(10, 5))

        # Camera canvas
        self.camera_canvas = tk.Canvas(cam_card,
                                       width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
                                       bg="#0a0a1a", highlightthickness=0
                                       )
        self.camera_canvas.pack(padx=15, pady=(0, 10))

        # Placeholder text on canvas
        self.show_camera_placeholder()

        # Camera buttons
        btn_frame = tk.Frame(cam_card, bg=self.BG_CARD)
        btn_frame.pack(fill=tk.X, padx=15, pady=(0, 15))

        self.start_btn = tk.Button(btn_frame, text="  START CAMERA",
                                   font=("Segoe UI", 11, "bold"),
                                   bg=self.SUCCESS, fg=self.TEXT_WHITE,
                                   activebackground="#00a844",
                                   activeforeground=self.TEXT_WHITE,
                                   bd=0, padx=20, pady=8, cursor="hand2",
                                   command=self.start_camera
                                   )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.stop_btn = tk.Button(btn_frame, text="  STOP CAMERA",
                                  font=("Segoe UI", 11, "bold"),
                                  bg=self.ACCENT, fg=self.TEXT_WHITE,
                                  activebackground="#c73650",
                                  activeforeground=self.TEXT_WHITE,
                                  bd=0, padx=20, pady=8, cursor="hand2",
                                  command=self.stop_camera, state=tk.DISABLED
                                  )
        self.stop_btn.pack(side=tk.LEFT)

        # Right side - Controls & Info
        right_frame = tk.Frame(main_frame, bg=self.BG_DARK, width=380)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))
        right_frame.pack_propagate(False)

        # ---- REGISTER SECTION ----
        reg_card = tk.Frame(right_frame, bg=self.BG_CARD, bd=0,
                            highlightthickness=1, highlightbackground="#2a2a4a")
        reg_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(reg_card, text="  REGISTER NEW FACE",
                 font=("Segoe UI", 11, "bold"),
                 bg=self.BG_CARD, fg=self.ACCENT2, anchor="w"
                 ).pack(fill=tk.X, padx=15, pady=(10, 8))

        name_frame = tk.Frame(reg_card, bg=self.BG_CARD)
        name_frame.pack(fill=tk.X, padx=15, pady=(0, 5))

        tk.Label(name_frame, text="Name:",
                 font=("Segoe UI", 10), bg=self.BG_CARD, fg=self.TEXT_GRAY
                 ).pack(side=tk.LEFT)

        self.name_entry = tk.Entry(name_frame,
                                   font=("Segoe UI", 11), bg=self.BG_INPUT,
                                   fg=self.TEXT_WHITE,
                                   insertbackground=self.TEXT_WHITE,
                                   bd=0, relief=tk.FLAT
                                   )
        self.name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        self.name_entry.bind("<Return>", lambda e: self.register_face())

        id_frame = tk.Frame(reg_card, bg=self.BG_CARD)
        id_frame.pack(fill=tk.X, padx=15, pady=(0, 10))

        tk.Label(id_frame, text="ID:",
                 font=("Segoe UI", 10), bg=self.BG_CARD, fg=self.TEXT_GRAY
                 ).pack(side=tk.LEFT)

        self.id_entry = tk.Entry(id_frame,
                                 font=("Segoe UI", 11), bg=self.BG_INPUT,
                                 fg=self.TEXT_WHITE,
                                 insertbackground=self.TEXT_WHITE,
                                 bd=0, relief=tk.FLAT, width=8
                                 )
        self.id_entry.pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(id_frame, text="(auto if empty)",
                 font=("Segoe UI", 9), bg=self.BG_CARD, fg="#666666"
                 ).pack(side=tk.LEFT, padx=5)

        self.reg_btn = tk.Button(reg_card, text="  REGISTER & COLLECT FACES",
                                 font=("Segoe UI", 10, "bold"),
                                 bg=self.ACCENT2, fg="#1a1a2e",
                                 activebackground="#00b8e6", bd=0,
                                 padx=15, pady=7, cursor="hand2",
                                 command=self.register_face
                                 )
        self.reg_btn.pack(fill=tk.X, padx=15, pady=(0, 15))

        # ---- STATUS SECTION ----
        status_card = tk.Frame(right_frame, bg=self.BG_CARD, bd=0,
                               highlightthickness=1, highlightbackground="#2a2a4a")
        status_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(status_card, text="  TODAY'S STATUS",
                 font=("Segoe UI", 11, "bold"),
                 bg=self.BG_CARD, fg=self.ACCENT2, anchor="w"
                 ).pack(fill=tk.X, padx=15, pady=(10, 8))

        self.status_total = tk.Label(status_card, text="Total Registered: 0",
                                     font=("Segoe UI", 10),
                                     bg=self.BG_CARD, fg=self.TEXT_WHITE,
                                     anchor="w")
        self.status_total.pack(fill=tk.X, padx=15, pady=2)

        self.status_present = tk.Label(status_card, text="Present Today: 0",
                                       font=("Segoe UI", 10),
                                       bg=self.BG_CARD, fg=self.SUCCESS,
                                       anchor="w")
        self.status_present.pack(fill=tk.X, padx=15, pady=2)

        self.status_last = tk.Label(status_card, text="Last Detected: ---",
                                    font=("Segoe UI", 10),
                                    bg=self.BG_CARD, fg=self.WARNING,
                                    anchor="w")
        self.status_last.pack(fill=tk.X, padx=15, pady=(2, 15))

        # ---- ACTION BUTTONS ----
        action_card = tk.Frame(right_frame, bg=self.BG_CARD, bd=0,
                               highlightthickness=1, highlightbackground="#2a2a4a")
        action_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(action_card, text="  ACTIONS",
                 font=("Segoe UI", 11, "bold"),
                 bg=self.BG_CARD, fg=self.ACCENT2, anchor="w"
                 ).pack(fill=tk.X, padx=15, pady=(10, 8))

        self.save_btn = tk.Button(action_card, text="  SAVE ATTENDANCE (CSV)",
                                  font=("Segoe UI", 10, "bold"),
                                  bg="#6c63ff", fg=self.TEXT_WHITE,
                                  activebackground="#5a52d5", bd=0,
                                  padx=15, pady=7, cursor="hand2",
                                  command=self.save_attendance_csv
                                  )
        self.save_btn.pack(fill=tk.X, padx=15, pady=(0, 5))

        self.open_btn = tk.Button(action_card, text="  OPEN ATTENDANCE FOLDER",
                                  font=("Segoe UI", 10, "bold"),
                                  bg=self.BG_INPUT, fg=self.TEXT_WHITE,
                                  activebackground="#0d2d52", bd=0,
                                  padx=15, pady=7, cursor="hand2",
                                  command=self.open_attendance_folder
                                  )
        self.open_btn.pack(fill=tk.X, padx=15, pady=(0, 5))

        self.retrain_btn = tk.Button(action_card, text="  RETRAIN MODEL",
                                     font=("Segoe UI", 10, "bold"),
                                     bg="#795548", fg=self.TEXT_WHITE,
                                     activebackground="#5d4037", bd=0,
                                     padx=15, pady=7, cursor="hand2",
                                     command=self.retrain_model
                                     )
        self.retrain_btn.pack(fill=tk.X, padx=15, pady=(0, 15))

        # Update status
        self.update_status()

    def show_camera_placeholder(self):
        """Camera canvas pe placeholder text dikhata hai"""
        self.camera_canvas.delete("all")
        self.camera_canvas.create_text(
            CAMERA_WIDTH // 2, CAMERA_HEIGHT // 2,
            text="Camera Off\n\nClick 'Start Camera' to begin",
            font=("Segoe UI", 16), fill="#444466"
        )

    def update_datetime(self):
        """Header me date/time update karta hai"""
        now = datetime.now()
        self.datetime_label.config(
            text=now.strftime("%A, %d %B %Y   |   %I:%M:%S %p")
        )
        self.root.after(1000, self.update_datetime)

    def update_status(self):
        """Right panel me status update karta hai"""
        total = len(self.label_map)
        present = len(self.marked_attendance)
        self.status_total.config(text=f"Total Registered: {total}")
        self.status_present.config(text=f"Present Today: {present}")

    # ================================================================
    # CAMERA CONTROL
    # ================================================================

    def start_camera(self):
        """Camera start karta hai aur face recognition loop chalata hai"""
        if not self.is_model_ready():
            return

        self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            messagebox.showerror("Camera Error",
                "Camera nahi open ho rahi!\n\n"
                "Check karo:\n"
                "1. Camera connected hai\n"
                "2. Koi dusra app camera use nahi kar raha\n"
                "3. Camera permission di hai")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        self.camera_active = True
        self.video_loop_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)

        print("[CAM] Camera start ho gayi")
        self.video_loop()

    def stop_camera(self):
        """Camera band karta hai"""
        self.camera_active = False
        self.video_loop_running = False

        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None

        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.show_camera_placeholder()

        print("[CAM] Camera band ho gayi")

    def video_loop(self):
        """Camera frames read karta hai, face detect/recognize karta hai"""
        if not self.video_loop_running:
            return

        if self.cap is None or not self.cap.isOpened():
            self.stop_camera()
            return

        ret, frame = self.cap.read()

        if not ret:
            self.stop_camera()
            return

        # Mirror flip
        frame = cv2.flip(frame, 1)

        # Gray for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Face detection
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
        )

        detected_name = "Unknown"
        confidence_val = 0

        for (x, y, w, h) in faces:
            # Face ROI
            face_roi = gray[y:y+h, x:x+w]

            # Recognition
            try:
                label_id, confidence = self.recognizer.predict(face_roi)
                confidence_val = confidence

                if confidence < CONFIDENCE_THRESHOLD:
                    # Recognized
                    name = self.label_map.get(label_id, f"User_{label_id}")
                    detected_name = name

                    # Green rectangle + name
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.rectangle(frame, (x, y-30), (x+w, y), (0, 255, 0), -1)
                    cv2.putText(frame, f"{name} ({confidence:.0f}%)",
                                (x+5, y-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                    # Attendance mark karo
                    self.mark_attendance(label_id, name)

                else:
                    # Not recognized
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.rectangle(frame, (x, y-30), (x+w, y), (0, 0, 255), -1)
                    cv2.putText(frame, f"Unknown ({confidence:.0f}%)",
                                (x+5, y-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    detected_name = "Unknown"

            except Exception as e:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                cv2.putText(frame, "Error", (x+5, y-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Last detected update
        if detected_name != "Unknown":
            self.status_last.config(
                text=f"Last Detected: {detected_name} ({confidence_val:.0f}%)",
                fg=self.SUCCESS
            )
        elif len(faces) > 0:
            self.status_last.config(text="Last Detected: Unknown Face", fg=self.ACCENT)

        # Date/time stamp on frame
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, CAMERA_HEIGHT - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Count display
        cv2.putText(frame, f"Present: {len(self.marked_attendance)}",
                    (CAMERA_WIDTH - 170, CAMERA_HEIGHT - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Canvas pe dikhao
        self.show_frame(frame)

        # Loop continue
        if self.camera_active:
            self.root.after(10, self.video_loop)

    def show_frame(self, frame):
        """OpenCV frame ko Tkinter canvas pe dikhata hai"""
        # BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # PIL Image
        pil_img = Image.fromarray(rgb)

        # Resize to fit canvas
        pil_img = pil_img.resize((CAMERA_WIDTH, CAMERA_HEIGHT), Image.LANCZOS)

        # Tkinter Image
        tk_img = ImageTk.PhotoImage(image=pil_img)

        # Canvas update
        self.camera_canvas.delete("all")
        self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)

        # Reference hold karo
        self.current_frame = tk_img

    # ================================================================
    # ATTENDANCE LOGIC
    # ================================================================

    def mark_attendance(self, user_id, name):
        """Attendance mark karta hai (ek baar per person per day)"""
        today = date.today().isoformat()
        key = f"{user_id}_{today}"

        if key not in self.marked_attendance:
            self.marked_attendance.add(key)

            now = datetime.now()
            time_str = now.strftime("%H:%M:%S")

            self.attendance_log.append({
                "id": user_id,
                "name": name,
                "date": today,
                "time": time_str
            })

            print(f"[ATTENDANCE] {name} (ID:{user_id}) - {time_str}")
            self.update_status()

    def save_attendance_csv(self):
        """Attendance ko CSV file me save karta hai"""
        if not self.attendance_log:
            messagebox.showinfo("No Data",
                "Aaj koi attendance mark nahi hui!\n\n"
                "Camera start karo aur faces dikhao.")
            return

        # Attendance folder banao
        if not os.path.exists(ATTENDANCE_DIR):
            os.makedirs(ATTENDANCE_DIR)

        # Filename with date
        today = date.today().isoformat()
        filename = os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")

        try:
            with open(filename, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "name", "date", "time"])
                writer.writeheader()
                writer.writerows(self.attendance_log)

            names_list = "\n".join(
                f"  {i+1}. {log['name']} ({log['time']})"
                for i, log in enumerate(self.attendance_log)
            )

            messagebox.showinfo("Saved!",
                f"Attendance save ho gayi!\n\n"
                f"File: {filename}\n"
                f"Total: {len(self.attendance_log)} students\n\n"
                f"Names:\n" + names_list)

        except Exception as e:
            messagebox.showerror("Error", f"Save nahi ho saka: {e}")

    def open_attendance_folder(self):
        """Attendance folder open karta hai"""
        if not os.path.exists(ATTENDANCE_DIR):
            os.makedirs(ATTENDANCE_DIR)

        folder_path = os.path.abspath(ATTENDANCE_DIR)

        if sys.platform == "win32":
            os.startfile(folder_path)
        elif sys.platform == "darwin":
            os.system(f"open '{folder_path}'")
        else:
            os.system(f"xdg-open '{folder_path}'")

    # ================================================================
    # REGISTER & RETRAIN
    # ================================================================

    def register_face(self):
        """Naya face register karta hai"""
        name = self.name_entry.get().strip()

        if not name:
            messagebox.showwarning("Name Required", "Pehle naam daalo!")
            self.name_entry.focus_set()
            return

        # Camera pehle band karo
        was_active = self.camera_active
        if was_active:
            self.stop_camera()

        # Custom ID
        custom_id = self.id_entry.get().strip()
        user_id = None
        if custom_id:
            try:
                user_id = int(custom_id)
            except ValueError:
                messagebox.showerror("Invalid ID", "ID sirf number honi chahiye!")
                return

        # Collect faces
        from collect_faces import collect_faces
        success = collect_faces(name, user_id)

        if success:
            # Entry clear karo
            self.name_entry.delete(0, tk.END)
            self.id_entry.delete(0, tk.END)

            # Auto retrain
            response = messagebox.askyesno("Retrain?",
                "Faces collect ho gayi!\n\nModel retrain karein?")

            if response:
                self.do_retrain()
        else:
            messagebox.showwarning("Failed",
                "Face collection poori nahi hui.\nDubara try karo.")

        # Camera wapas start karo
        if was_active:
            self.start_camera()

    def retrain_model(self):
        """Retrain confirm karta hai"""
        response = messagebox.askyesno("Retrain Model",
            "Model retrain karna hai?\n\n"
            "Naye faces bhi include honge.\n\n"
            "Train ke dauran camera band hogi.")

        if response:
            was_active = self.camera_active
            if was_active:
                self.stop_camera()

            self.do_retrain()

            if was_active:
                self.start_camera()

    def do_retrain(self):
        """Actual retrain karta hai"""
        from train_model import train_model

        # Progress window
        progress_win = tk.Toplevel(self.root)
        progress_win.title("Training...")
        progress_win.geometry("350x120")
        progress_win.configure(bg=self.BG_CARD)
        progress_win.transient(self.root)
        progress_win.grab_set()

        progress_win.geometry("+%d+%d" % (
            self.root.winfo_x() + 375, self.root.winfo_y() + 315))

        tk.Label(progress_win, text="Training model...",
                 font=("Segoe UI", 13, "bold"),
                 bg=self.BG_CARD, fg=self.ACCENT2
                 ).pack(pady=(20, 5))

        tk.Label(progress_win, text="Please wait, ye kuch seconds le sakta hai",
                 font=("Segoe UI", 9),
                 bg=self.BG_CARD, fg=self.TEXT_GRAY
                 ).pack()

        self.root.update()

        # Train
        success = train_model()

        progress_win.destroy()

        if success:
            # Reload model
            self.load_model()
            self.update_status()

            # Reset today's attendance
            self.marked_attendance.clear()
            self.attendance_log.clear()
            self.update_status()

            messagebox.showinfo("Done!",
                "Model retrain ho gayi!\n\n"
                f"Registered users: {len(self.label_map)}")
        else:
            messagebox.showerror("Failed", "Training fail ho gayi!")

    # ================================================================
    # CLEANUP
    # ================================================================

    def on_closing(self):
        """Window close hone pe cleanup"""
        self.stop_camera()
        self.root.destroy()


# --- MAIN ENTRY POINT ---
if __name__ == "__main__":
    # Required folders bana lo
    for folder in [DATASET_DIR, TRAINER_DIR, ATTENDANCE_DIR]:
        if not os.path.exists(folder):
            os.makedirs(folder)

    # Root window
    root = tk.Tk()

    # Try high DPI on Windows
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    # App start
    app = FaceAttendanceSystem(root)
    root.mainloop()