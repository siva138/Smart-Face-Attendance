import os
import cv2
import numpy as np
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam
from keras.preprocessing.image import img_to_array
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load your existing student data
def load_students(students_file):
    students = {}
    with open(students_file, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 3:
                name, pin, phone = parts
                students[name] = pin
    return students

# Path configuration (same as in app.py)
FOLDER_PATH = "C:\\Users\\K Brahma Reddy\\OneDrive\\Documents\\attendance_system\\attendance_system"
KNOWN_FACES_DIR = os.path.join(FOLDER_PATH, "known_faces")
STUDENTS_FILE = os.path.join(FOLDER_PATH, "students.txt")

def load_dataset(faces_dir, students):
    images = []
    labels = []
    
    for file in os.listdir(faces_dir):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            name = os.path.splitext(file)[0]
            if name in students:
                pin = students[name]
                image_path = os.path.join(faces_dir, file)
                
                # Load and preprocess image
                image = cv2.imread(image_path)
                if image is not None:
                    image = cv2.resize(image, (160, 160))
                    image = img_to_array(image)
                    images.append(image)
                    labels.append(pin)
    
    return np.array(images), np.array(labels)

def main():
    print("Loading student data...")
    students = load_students(STUDENTS_FILE)
    
    print("Loading and preprocessing images...")
    images, labels = load_dataset(KNOWN_FACES_DIR, students)
    
    if len(images) == 0:
        print("Error: No images found in known_faces directory")
        return
    
    print(f"Loaded {len(images)} images for {len(set(labels))} students")
    
    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    
    # Normalize images
    images = images.astype('float32') / 255.0
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2)
    
    # Define model
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(160, 160, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(len(le.classes_), activation='softmax')
    ])
    
    model.compile(optimizer=Adam(),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Training model...")
    model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))
    
    # Save model
    model_path = os.path.join(FOLDER_PATH, "face_recognition_model.h5")
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == '__main__':
    main()