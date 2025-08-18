from flask import Flask, render_template, jsonify, request, send_file, redirect, url_for, session
from flask_socketio import SocketIO, emit
import os
import cv2
import face_recognition
import pandas as pd
from datetime import datetime
import base64
import threading
import time
import io
from twilio.rest import Client
from openpyxl import load_workbook
import numpy as np
from twilio.base.exceptions import TwilioRestException 
from dotenv import load_dotenv
from datetime import timedelta
import pickle
import random
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
from keras.preprocessing.image import img_to_array
from concurrent.futures import ThreadPoolExecutor
load_dotenv()

# === MODIFIED: Camera Management ===
camera_lock = threading.Lock()
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY')
socketio = SocketIO(app, cors_allowed_origins="*")

# === CONFIGURATION ===
FOLDER_PATH = "C:\\Users\\K Brahma Reddy\\OneDrive\\Documents\\attendance_system\\attendance_system"
KNOWN_FACES_DIR = os.path.join(FOLDER_PATH, "known_faces")
STUDENTS_FILE = os.path.join(FOLDER_PATH, "students.txt")
EXCEL_PATH = os.path.join(FOLDER_PATH, "attendance_master.xlsx")
CACHE_PATH = os.path.join(FOLDER_PATH, "face_cache.pkl")
MODEL_PATH = os.path.join(FOLDER_PATH, "face_recognition_model.h5")
# === NEW: Attendance Records Directory ===
ATTENDANCE_RECORDS_DIR = os.path.join(FOLDER_PATH, "attendance_records")
os.makedirs(ATTENDANCE_RECORDS_DIR, exist_ok=True)

# Twilio Configuration
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE = os.getenv("TWILIO_PHONE", "")

# Global variables
recognition_thread = None
recognition_active = False
students = {}  # {name: pin}
pins_to_names = {}  # {pin: name} for reverse lookup
parent_numbers = {}
known_encodings = []
known_pins = []  # Store pins instead of names
timestamp_dict = {}
present_students = set()
sent_sms_cache = set()
def get_weekly_attendance_from_excel():
    """Read weekly attendance data from finalized Excel files"""
    try:
        today = datetime.now().date()
        week_ago = today - timedelta(days=7)
        weekly_data = []

        for i in range(7):
            date = today - timedelta(days=i)
            date_str = date.strftime('%Y-%m-%d')
            day_dir = os.path.join(ATTENDANCE_RECORDS_DIR, date_str)
            
            if not os.path.exists(day_dir):
                weekly_data.append({'date': date_str, 'rate': 0})
                continue
                
            excel_files = [f for f in os.listdir(day_dir) if f.endswith('.xlsx')]
            if not excel_files:
                weekly_data.append({'date': date_str, 'rate': 0})
                continue
                
            # Use most recent file for the day
            latest_file = max(excel_files, key=lambda f: os.path.getmtime(os.path.join(day_dir, f)))
            filepath = os.path.join(day_dir, latest_file)
            
            try:
                wb = load_workbook(filepath)
                if 'Summary' in wb.sheetnames:
                    sheet = wb['Summary']
                    # Get attendance rate from Summary sheet (row 2, column 5)
                    rate = sheet.cell(row=2, column=5).value
                    if rate is None:
                        # Calculate from Attendance sheet if missing
                        df = pd.read_excel(filepath, sheet_name='Attendance')
                        present_count = df[df['Status'] == 'Present'].shape[0]
                        total = df.shape[0]
                        rate = round((present_count / total) * 100, 1) if total > 0 else 0
                else:
                    # Fallback to Attendance sheet
                    df = pd.read_excel(filepath, sheet_name='Attendance')
                    present_count = df[df['Status'] == 'Present'].shape[0]
                    total = df.shape[0]
                    rate = round((present_count / total) * 100, 1) if total > 0 else 0
                
                weekly_data.append({'date': date_str, 'rate': rate})
            except Exception as e:
                print(f"Error reading {filepath}: {e}")
                weekly_data.append({'date': date_str, 'rate': 0})
        
        return weekly_data
    except Exception as e:
        print(f"Error getting weekly attendance: {e}")
        return []
class AttendanceSystem:
    def __init__(self):
        self.setup_directories()
        self.load_students()
        self.load_known_faces()
        self.model = self.load_keras_model()
    
    def setup_directories(self):
        """Create necessary directories if they don't exist"""
        os.makedirs(FOLDER_PATH, exist_ok=True)
        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        # Ensure attendance records directory exists
        os.makedirs(ATTENDANCE_RECORDS_DIR, exist_ok=True)
    
    def load_keras_model(self):
        """Load the Keras face recognition model"""
        if os.path.exists(MODEL_PATH):
            try:
                model = load_model(MODEL_PATH)
                print("✅ Loaded Keras face recognition model")
                return model
            except Exception as e:
                print(f"⚠ Failed to load Keras model: {e}")
        
        print("⚠ No Keras model found, using default face_recognition")
        return None
    
    def load_students(self):
        """Load student data from students.txt with phone validation"""
        global students, pins_to_names, parent_numbers
        students.clear()
        pins_to_names.clear()
        parent_numbers.clear()
        
        if not os.path.exists(STUDENTS_FILE):
            print(f"❌ Students file not found: {STUDENTS_FILE}")
            return False
        
        try:
            with open(STUDENTS_FILE, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) == 3:
                        name, pin, phone = parts
                        
                        # Clean and validate phone number
                        clean_phone = ''.join(filter(str.isdigit, phone))
                        if len(clean_phone) < 10 or not clean_phone.isdigit():
                            print(f"⚠ Invalid phone for {name}: {phone}")
                            continue
                        
                        students[name] = pin
                        pins_to_names[pin] = name
                        parent_numbers[name] = clean_phone
                    else:
                        print(f"⚠ Invalid line format: {line}")
            
            print(f"✅ Loaded {len(students)} students")
            return True
        except Exception as e:
            print(f"❌ Error loading students: {e}")
            return False
    
    def load_known_faces(self):
        """Enhanced face loading with caching and optimized processing"""
        global known_encodings, known_pins
        known_encodings.clear()
        known_pins.clear()
        
        if not os.path.exists(KNOWN_FACES_DIR):
            print(f"❌ Known faces directory not found: {KNOWN_FACES_DIR}")
            return False
        
        # Try to load from cache
        if os.path.exists(CACHE_PATH):
            try:
                with open(CACHE_PATH, 'rb') as f:
                    cache_data = pickle.load(f)
                    known_encodings = cache_data["encodings"]
                    known_pins = cache_data["pins"]
                print(f"✅ Loaded {len(known_encodings)} face encodings from cache")
                return True
            except Exception as e:
                print(f"⚠ Cache load failed, regenerating: {e}")
        
        encodings = []
        pins = []
        processed_count = 0
        
        try:
            for file in os.listdir(KNOWN_FACES_DIR):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    name = os.path.splitext(file)[0]
                    
                    # Skip if not in student list
                    if name not in students:
                        print(f"⚠ Skipping {name} - not in student list")
                        continue
                    
                    pin = students[name]
                    image_path = os.path.join(KNOWN_FACES_DIR, file)
                    
                    # Load and preprocess image
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"⚠ Failed to load image: {file}")
                        continue
                    
                    # Resize for faster processing
                    image = cv2.resize(image, (0, 0), fx=0.25, fy=0.25)
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Detect faces using HOG model (faster than CNN)
                    face_locations = face_recognition.face_locations(rgb_image, model="hog")
                    
                    if not face_locations:
                        print(f"⚠ No face found in: {file}")
                        continue
                    
                    # Get the largest face if multiple found
                    face_locations.sort(key=lambda loc: (loc[2]-loc[0])*(loc[1]-loc[3]), reverse=True)
                    encoding = face_recognition.face_encodings(rgb_image, [face_locations[0]])[0]
                    
                    encodings.append(encoding)
                    pins.append(pin)
                    processed_count += 1
                    print(f"✅ Processed face encoding for: {name} (PIN: {pin})")
            
            # Update global variables and save to cache
            known_encodings = encodings
            known_pins = pins
            
            # Save to cache
            with open(CACHE_PATH, 'wb') as f:
                pickle.dump({"encodings": encodings, "pins": pins}, f)
            
            print(f"✅ Generated {len(known_encodings)} face encodings")
            return True
        except Exception as e:
            print(f"❌ Error loading faces: {e}")
            return False
    
    def recognize_with_keras(self, face_image):
        """Use Keras model for recognition if available"""
        if self.model is None:
            return None
        
        try:
            # Preprocess the face image for the model
            face_image = cv2.resize(face_image, (160, 160))  # Model expects 160x160
            face_image = img_to_array(face_image)
            face_image = np.expand_dims(face_image, axis=0)
            face_image = face_image / 255.0  # Normalize
            
            # Get embeddings from the model
            embeddings = self.model.predict(face_image)[0]
            
            # Find the closest match in our known encodings
            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, embeddings)
                min_distance = np.min(distances)
                best_match_idx = np.argmin(distances)
                
                if min_distance < 0.6:  # Threshold for recognition
                    return known_pins[best_match_idx]
            
            return None
        except Exception as e:
            print(f"⚠ Keras recognition error: {e}")
            return None

# Initialize system
attendance_system = AttendanceSystem()

# === ENHANCED FACE RECOGNITION WORKER ===
def recognition_worker():
    """Worker function for face recognition with enhanced accuracy"""
    global recognition_active, present_students, timestamp_dict
    
    socketio.emit('recognition_status', {'active': True})
    
    # Use local camera instance
    local_camera = cv2.VideoCapture(0)
    if not local_camera.isOpened():
        print("❌ Cannot open camera")
        socketio.emit('camera_error', {'message': 'Cannot open camera'})
        socketio.emit('recognition_status', {'active': False})
        return
    
    print("📸 Enhanced face recognition started")
    
    # Configuration
    TOLERANCE = 0.45  # Lower tolerance for stricter matching
    MIN_FACE_SIZE = 100  # Minimum face size in pixels to consider
    UNKNOWN_COOLDOWN = 5  # Seconds before re-checking an unknown face
    
    # Track unknown faces to avoid repeated processing
    unknown_faces = {}
    
    try:
        while recognition_active:
            ret, frame = local_camera.read()
            if not ret:
                continue
            
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Find face locations with optimized parameters
            face_locations = face_recognition.face_locations(
                rgb_small_frame,
                model="hog",  # Use HOG model for better speed/accuracy balance
                number_of_times_to_upsample=1
            )
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            # Process each face in the frame
            current_time = time.time()
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # Scale back up face locations
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                # Skip small faces (likely false positives)
                face_height = bottom - top
                face_width = right - left
                if face_height < MIN_FACE_SIZE or face_width < MIN_FACE_SIZE:
                    continue
                
                # Try Keras recognition first if available
                face_image = frame[top:bottom, left:right]
                recognized_pin = attendance_system.recognize_with_keras(face_image)
                
                if recognized_pin is None:
                    # Fall back to face_recognition if Keras didn't recognize
                    distances = face_recognition.face_distance(known_encodings, face_encoding)
                    min_distance = np.min(distances)
                    best_match_idx = np.argmin(distances)
                    
                    if min_distance < TOLERANCE:
                        recognized_pin = known_pins[best_match_idx]
                
                # Handle recognition results
                pin = "Unknown"
                confidence = 0.0
                
                if recognized_pin and recognized_pin != "Unknown":
                    pin = recognized_pin
                    confidence = 1 - min_distance if recognized_pin in known_pins else 0.9
                    
                    name = pins_to_names.get(pin, "Unknown")
                    
                    if name in students:
                        timestamp_str = datetime.now().strftime("%H:%M:%S")
                        
                        if name not in present_students:
                            present_students.add(name)
                            timestamp_dict[name] = timestamp_str
                            socketio.emit('new_attendance', {
                                'name': name,
                                'pin': pin,
                                'status': 'Present',
                                'time': timestamp_str,
                                'confidence': f"{confidence:.2f}"
                            })
                            print(f"✅ Recognized: {name} (PIN: {pin}) ({confidence:.2%}) at {timestamp_str}")
                
                # Draw face box and label with PIN only
                color = (0, 255, 0) if pin != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, pin, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)
                
                # Add confidence for recognized faces
                if pin != "Unknown":
                    cv2.putText(frame, f"{confidence:.0%}", (right - 50, top - 10), font, 0.6, color, 1)
            
            # Encode frame and emit
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                frame_data = base64.b64encode(buffer).decode('utf-8')
                socketio.emit('camera_feed', {'image': frame_data})
            
            time.sleep(0.05)  # Increase frame rate
    
    finally:
        local_camera.release()
        socketio.emit('recognition_status', {'active': False})
        print("📸 Face recognition stopped")

# === ROUTES ==
@app.route('/')
def index():
    """Serve the main interface"""
    return render_template('index.html')
@app.route('/api/login', methods=['POST'])
def login():
    """Handle admin login"""
    data = request.get_json()
    admin_user = os.getenv('ADMIN_USERNAME')
    admin_pass = os.getenv('ADMIN_PASSWORD')
    
    if not admin_user or not admin_pass:
        return jsonify({'status': 'error', 'message': 'Server configuration error'}), 500
    
    if data.get('username') == admin_user and data.get('password') == admin_pass:
        return jsonify({'status': 'success', 'message': 'Login successful'})
    return jsonify({'status': 'error', 'message': 'Invalid credentials'}), 401

@app.route('/api/logout')
def logout():
    """Handle logout"""
    return jsonify({'status': 'success', 'message': 'Logged out'})

@app.route('/api/start-camera', methods=['POST'])
def start_camera():
    """Start the camera and recognition"""
    global recognition_active, recognition_thread
    
    with camera_lock:
        if not recognition_active:
            recognition_active = True
            recognition_thread = threading.Thread(target=recognition_worker)
            recognition_thread.start()
            return jsonify({'status': 'success', 'message': 'Camera started'})
        return jsonify({'status': 'error', 'message': 'Camera already running'}), 400

@app.route('/api/stop-camera', methods=['POST'])
def stop_camera():
    """Stop the camera and recognition"""
    global recognition_active
    
    with camera_lock:
        recognition_active = False
        return jsonify({'status': 'success', 'message': 'Camera stopped'})

@app.route('/api/attendance-list')
def get_attendance_list():
    """Get current attendance data"""
    attendance_data = []
    for name in students:
        status = 'Present' if name in present_students else 'Absent'
        attendance_data.append({
            'name': name,
            'id': students.get(name, ''),
            'time': timestamp_dict.get(name, 'N/A'),
            'status': status,
            'attendance_percentage': random.randint(85, 100)
        })
    return jsonify({'attendance_list': attendance_data})

@app.route('/api/attendance-stats')
def get_attendance_stats():
    """Get attendance statistics"""
    total = len(students)
    present = len(present_students)
    absent = total - present
    late = random.randint(0, present)  # Example data
    
    return jsonify({
        'total_students': total,
        'present': present,
        'absent': absent,
        'late_arrivals': late
    })
@app.route('/api/weekly-attendance')
def get_weekly_attendance():
    """Get weekly attendance data from finalized Excel files"""
    weekly_data = get_weekly_attendance_from_excel()
    
    # Sort by date ascending
    weekly_data = sorted(weekly_data, key=lambda x: x['date'])
    
    return jsonify({
        'status': 'success',
        'weekly_data': weekly_data
    })
@app.route('/api/finalize-attendance', methods=['POST'])
def finalize_attendance():
    """Finalize attendance, send notifications, and save records"""
    global sent_sms_cache  # Access the SMS cache
    
    try:
        absent_students = [name for name in students if name not in present_students]
        total_absent = len(absent_students)
        successful_sms = 0
        failed_sms = 0
        
        if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            
            # Create a list to hold all SMS sending tasks
            sms_tasks = []
            
            for name in absent_students:
                phone = parent_numbers.get(name)
                if phone:
                    # Create a unique cache key for this student+date
                    today = datetime.now().strftime('%Y-%m-%d')
                    cache_key = f"{name}_{today}"
                    
                    # Skip if we've already sent an SMS for this student today
                    if cache_key in sent_sms_cache:
                        continue
                        
                    try:
                        # Add to cache immediately to prevent duplicates if retrying
                        sent_sms_cache.add(cache_key)
                        
                        # Create the message and add to tasks list
                        message_body = f"Attendance Alert: {name} was absent today"
                        sms_tasks.append({
                            'name': name,
                            'phone': phone,
                            'body': message_body
                        })
                        
                    except Exception as e:
                        print(f"❌ Error preparing SMS for {name}: {e}")
                        failed_sms += 1
            
            # Send all SMS in parallel using threads
            def send_sms(task):
                try:
                    message = client.messages.create(
                        body=task['body'],
                        from_=TWILIO_PHONE,
                        to=f"+{task['phone']}"
                    )
                    print(f"✅ Sent SMS to {task['name']}'s parent at {task['phone']}")
                    return True
                except TwilioRestException as e:
                    print(f"❌ Failed to send SMS to {task['phone']}: {e}")
                    return False
            
            # Use ThreadPoolExecutor to send SMS in parallel
            with ThreadPoolExecutor(max_workers=5) as executor:
                results = list(executor.map(send_sms, sms_tasks))
            
            successful_sms = sum(results)
            failed_sms += len(results) - successful_sms
        
        # Rest of the function remains the same...
        today = datetime.now().strftime('%Y-%m-%d')
        daily_folder = os.path.join(ATTENDANCE_RECORDS_DIR, today)
        os.makedirs(daily_folder, exist_ok=True)
        
        timestamp = datetime.now().strftime("%H%M%S")
        filename = f"attendance_{today}_{timestamp}.xlsx"
        filepath = os.path.join(daily_folder, filename)
        
        data = []
        for name in students:
            status = 'Present' if name in present_students else 'Absent'
            data.append({
                'Date': today,
                'Name': name,
                'ID': students[name],
                'Status': status,
                'Time': timestamp_dict.get(name, 'N/A'),
                'Parent Phone': parent_numbers.get(name, ''),
                'SMS Sent': 'Yes' if name in absent_students and f"{name}_{today}" in sent_sms_cache else 'No'
            })
        
        df = pd.DataFrame(data)
        
        with pd.ExcelWriter(filepath) as writer:
            df.to_excel(writer, sheet_name='Attendance', index=False)
            
            summary = pd.DataFrame({
                'Date': [today],
                'Total Students': [len(students)],
                'Present': [len(present_students)],
                'Absent': [len(students) - len(present_students)],
                'Attendance Rate': [round(len(present_students)/len(students)*100, 1)],
                'SMS Sent': [successful_sms],
                'SMS Failed': [failed_sms]
            })
            summary.to_excel(writer, sheet_name='Summary', index=False)
        
        print(f"✅ Saved attendance record to {filepath}")
        
        return jsonify({
            'status': 'success',
            'message': f'Attendance finalized. Present: {len(present_students)}, Absent: {total_absent}',
            'file_path': filepath,
            'stats': {
                'total_students': len(students),
                'present': len(present_students),
                'absent': total_absent,
                'sms_sent': successful_sms,
                'sms_failed': failed_sms
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/export-excel')
def export_excel():
    """Export attendance data to Excel and save to daily folder"""
    try:
        # Create DataFrame with attendance data
        today = datetime.now().strftime('%Y-%m-%d')
        data = []
        for name in students:
            data.append({
                'Date': today,
                'Name': name,
                'ID': students[name],
                'Status': 'Present' if name in present_students else 'Absent',
                'Time': timestamp_dict.get(name, 'N/A'),
                'Parent Phone': parent_numbers.get(name, '')
            })
        
        df = pd.DataFrame(data)
        
        # === NEW: Save to daily records folder ===
        daily_folder = os.path.join(ATTENDANCE_RECORDS_DIR, today)
        os.makedirs(daily_folder, exist_ok=True)
        
        filename = f"attendance_{today}.xlsx"
        filepath = os.path.join(daily_folder, filename)
        
        # Create Excel file on disk
        with pd.ExcelWriter(filepath) as writer:
            df.to_excel(writer, sheet_name='Attendance', index=False)
            
            # Add summary sheet
            summary = pd.DataFrame({
                'Date': [today],
                'Total Students': [len(students)],
                'Present': [len(present_students)],
                'Absent': [len(students) - len(present_students)],
                'Attendance Rate': [round(len(present_students)/len(students)*100, 1)]
            })
            summary.to_excel(writer, sheet_name='Summary', index=False)
        
        # Create in-memory copy for download
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Attendance', index=False)
            summary.to_excel(writer, sheet_name='Summary', index=False)
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/reload-faces', methods=['POST'])
def reload_faces():
    """Reload face encodings"""
    try:
        success = attendance_system.load_known_faces()
        if success:
            return jsonify({'status': 'success', 'message': 'Face encodings reloaded'})
        return jsonify({'status': 'error', 'message': 'Failed to reload faces'}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Enhanced Face Recognition Attendance System...")
    print(f"📂 Data folder: {FOLDER_PATH}")
    print(f"📂 Attendance records: {ATTENDANCE_RECORDS_DIR}")
    print(f"👥 Loaded {len(students)} students")
    print(f"🔍 Loaded {len(known_encodings)} face encodings")
    print("🌐 Server starting on http://localhost:5000")
    
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)