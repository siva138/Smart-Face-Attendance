# 📸 Smart Face Attendance System

An AI-powered attendance system that uses **Face Recognition** to automatically identify students and record their attendance.

## 🛠️ Technologies Used

* Python
* Flask
* OpenCV
* TensorFlow / Keras
* NumPy
* HTML, CSS, JavaScript
* Twilio (SMS Notifications)

## ⚙️ How to Run

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Smart-Face-Attendance
```

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Student Data

Add student details to:

```text
students.txt
```

Add student face images to:

```text
known_faces/
```

### 5. Train the Model

```bash
python train_model.py
```

This generates the trained face recognition model:

```text
face_recognition_model.h5
```

### 6. Run the Application

```bash
python app.py
```

Open the application in your browser using the URL shown in the terminal, usually:

```text
http://127.0.0.1:5000
```

## 🚀 Workflow

**Add Students → Add Face Images → Train Model → Start Application → Recognize Face → Mark Attendance**

## 📌 Features

* Real-time face recognition
* Automatic attendance marking
* Attendance record management
* Student data management
* SMS notifications using Twilio
* AI-based attendance automation

## 👨‍💻 Purpose

This project is developed to automate the traditional attendance process using **Artificial Intelligence, Deep Learning, and Computer Vision**.
