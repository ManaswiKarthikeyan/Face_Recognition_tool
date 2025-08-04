import cv2
import numpy as np
import os
import pickle

class FaceRecognizer:
    def __init__(self):
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.label_ids = {}
        self.current_id = 0
        self.trained = False
        
        # Create training directory if it doesn't exist
        os.makedirs('training_data', exist_ok=True)
        
        # Try to load existing training data
        self.load_training_data()
        
        # If no training data exists, start fresh
        if not self.trained:
            print("No trained model found. Please train some faces first (press 't')")

    def load_training_data(self):
        try:
            if os.path.exists('face_model.yml'):
                self.recognizer.read('face_model.yml')
                with open('labels.pickle', 'rb') as f:
                    self.label_ids = pickle.load(f)
                self.trained = True
                print(f"Loaded trained model with {len(self.label_ids)} persons")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.trained = False

    def recognize(self):
        cap = cv2.VideoCapture(0)
        CONFIDENCE_THRESHOLD = 70  # Faces with confidence >70 will be marked unknown
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                
                if self.trained:
                    try:
                        id_, confidence = self.recognizer.predict(roi_gray)
                        
                        # Only accept predictions with sufficient confidence
                        if confidence <= CONFIDENCE_THRESHOLD:
                            name = next((k for k, v in self.label_ids.items() if v == id_), "Unknown")
                            color = (0, 255, 0)  # Green for known faces
                        else:
                            name = "Unknown"
                            color = (0, 0, 255)  # Red for unknown faces
                            
                        # Display confidence percentage
                        confidence_text = f"{name} ({100-confidence:.1f}%)"
                    except Exception as e:
                        name = "Error"
                        color = (0, 0, 255)  # Red for errors
                        confidence_text = name
                else:
                    name = "Not Trained"
                    color = (0, 0, 255)  # Red when not trained
                    confidence_text = name
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, confidence_text, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            cv2.imshow('Face Recognition', frame)
            
            key = cv2.waitKey(1)
            if key == ord('q'):
                break
            elif key == ord('t'):
                self.train_new_face(cap)
        
        cap.release()
        cv2.destroyAllWindows()

    def train_new_face(self, cap):
        name = input("Enter person's name: ").strip()
        if not name:
            print("Invalid name")
            return
            
        user_dir = os.path.join('training_data', name)
        os.makedirs(user_dir, exist_ok=True)
        
        print(f"Position your face and look straight at the camera. Training {name}...")
        count = 0
        
        while count < 30:
            ret, frame = cap.read()
            if not ret:
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                if face_img.size > 0:  # Ensure valid face image
                    cv2.imwrite(f'{user_dir}/{name}_{count}.jpg', face_img)
                    count += 1
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    cv2.putText(frame, f"Captured: {count}/30", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(100) == ord('q'):
                break
        
        print(f"Finished capturing {count} images for {name}")
        self.retrain_model()

    def retrain_model(self):
        print("Training model with all available faces...")
        faces = []
        labels = []
        self.label_ids = {}
        self.current_id = 0
        
        for root, _, files in os.walk('training_data'):
            for file in files:
                if file.endswith(('jpg', 'png')):
                    path = os.path.join(root, file)
                    label = os.path.basename(root)
                    
                    if label not in self.label_ids:
                        self.label_ids[label] = self.current_id
                        self.current_id += 1
                    
                    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        faces.append(img)
                        labels.append(self.label_ids[label])
        
        if faces:
            self.recognizer.train(faces, np.array(labels))
            self.recognizer.save('face_model.yml')
            with open('labels.pickle', 'wb') as f:
                pickle.dump(self.label_ids, f)
            self.trained = True
            print(f"Model trained with {len(faces)} images of {len(self.label_ids)} persons")
        else:
            print("No valid training images found")
            self.trained = False

if __name__ == '__main__':
    recognizer = FaceRecognizer()
    recognizer.recognize()