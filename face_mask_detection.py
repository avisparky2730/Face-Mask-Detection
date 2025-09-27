# Face Mask Detection System
# Complete implementation with training, photo detection, and real-time video detection

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from PIL import Image

class FaceMaskDetector:
    def __init__(self):
        self.model = None
        self.face_detector = None
        self.input_shape = (224, 224, 3)
        
    def load_and_preprocess_data(self, dataset_path):
        """
        Load and preprocess the face mask dataset
        Expected structure:
        dataset/
        ├── with_mask/
        └── without_mask/
        """
        print("[INFO] Loading images...")
        
        data = []
        labels = []
        
        # Load images from both categories
        categories = ['with_mask', 'without_mask']
        
        for category in categories:
            path = os.path.join(dataset_path, category)
            
            if not os.path.exists(path):
                print(f"[ERROR] Path {path} does not exist!")
                continue
                
            for img_name in os.listdir(path):
                img_path = os.path.join(path, img_name)
                
                try:
                    # Load image
                    image = cv2.imread(img_path)
                    if image is None:
                        continue
                        
                    # Convert BGR to RGB
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Resize to 224x224
                    image = cv2.resize(image, (224, 224))
                    
                    # Add to data
                    data.append(image)
                    labels.append(category)
                    
                except Exception as e:
                    print(f"[ERROR] Error processing {img_path}: {e}")
                    continue
        
        print(f"[INFO] Loaded {len(data)} images")
        
        # Convert to numpy arrays
        data = np.array(data, dtype="float32")
        labels = np.array(labels)
        
        # Normalize pixel values to [0,1]
        data = data / 255.0
        
        # Encode labels
        le = LabelEncoder()
        labels = le.fit_transform(labels)
        labels = to_categorical(labels)
        
        return data, labels
    
    def create_model(self):
        """
        Create MobileNetV2-based model for face mask detection
        """
        print("[INFO] Creating model...")
        
        # Load MobileNetV2 as base model (without top classification layer)
        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_tensor=Input(shape=self.input_shape)
        )
        
        # Construct head of the model
        head_model = base_model.output
        head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
        head_model = Flatten(name="flatten")(head_model)
        head_model = Dense(128, activation="relu")(head_model)
        head_model = Dropout(0.5)(head_model)
        head_model = Dense(2, activation="softmax")(head_model)
        
        # Place head on top of base model
        model = Model(inputs=base_model.input, outputs=head_model)
        
        # Freeze base model layers (transfer learning)
        for layer in base_model.layers:
            layer.trainable = False
        
        return model
    
    def train_model(self, dataset_path, epochs=20, batch_size=32):
        """
        Train the face mask detection model
        """
        # Load and preprocess data
        data, labels = self.load_and_preprocess_data(dataset_path)
        
        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            data, labels, test_size=0.20, stratify=labels, random_state=42
        )
        
        print(f"[INFO] Training samples: {len(X_train)}")
        print(f"[INFO] Testing samples: {len(X_test)}")
        
        # Data augmentation
        aug = ImageDataGenerator(
            rotation_range=20,
            zoom_range=0.15,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            horizontal_flip=True,
            fill_mode="nearest"
        )
        
        # Create model
        self.model = self.create_model()
        
        # Compile model
        opt = Adam(learning_rate=1e-4)
        self.model.compile(
            loss="binary_crossentropy",
            optimizer=opt,
            metrics=["accuracy"]
        )
        
        print("[INFO] Training model...")
        
        # Train the model
        history = self.model.fit(
            aug.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=(X_test, y_test),
            validation_steps=len(X_test) // batch_size,
            epochs=epochs,
            verbose=1
        )
        
        # Evaluate model
        print("[INFO] Evaluating model...")
        predictions = self.model.predict(X_test, batch_size=batch_size)
        predictions = np.argmax(predictions, axis=1)
        
        print(classification_report(
            y_test.argmax(axis=1),
            predictions,
            target_names=['with_mask', 'without_mask']
        ))
        
        # Save model
        print("[INFO] Saving model...")
        self.model.save("mask_detector.model", save_format="h5")
        
        return history
    
    def plot_training_history(self, history):
        """
        Plot training accuracy and loss graphs
        """
        plt.style.use("ggplot")
        plt.figure(figsize=(12, 4))
        
        # Plot training loss and accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history["loss"], label="Training Loss")
        plt.plot(history.history["val_loss"], label="Validation Loss")
        plt.title("Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history.history["accuracy"], label="Training Accuracy")
        plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
        plt.title("Training and Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        
        plt.tight_layout()
        plt.savefig("training_plot.png")
        plt.show()
    
    def load_model(self, model_path="mask_detector.model"):
        """
        Load pre-trained model
        """
        print(f"[INFO] Loading model from {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        
    def load_face_detector(self):
        """
        Load OpenCV face detector
        """
        print("[INFO] Loading face detector...")
        proto_path = "deploy.prototxt"
        model_path = "res10_300x300_ssd_iter_140000.caffemodel"
        
        # Check if face detection files exist
        if not (os.path.exists(proto_path) and os.path.exists(model_path)):
            print("[WARNING] Face detection model files not found!")
            print("Please download:")
            print("1. deploy.prototxt")
            print("2. res10_300x300_ssd_iter_140000.caffemodel")
            print("From: https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector")
            
            # Use Haar Cascade as fallback
            self.face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            return "haar"
        
        self.face_detector = cv2.dnn.readNet(proto_path, model_path)
        return "dnn"
    
    def detect_faces_dnn(self, image):
        """
        Detect faces using DNN method
        """
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
        
        self.face_detector.setInput(blob)
        detections = self.face_detector.forward()
        
        faces = []
        locations = []
        
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                # Extract face
                face = image[startY:endY, startX:endX]
                if face.size > 0:
                    faces.append(face)
                    locations.append((startX, startY, endX, endY))
        
        return faces, locations
    
    def detect_faces_haar(self, image):
        """
        Detect faces using Haar Cascade method
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_rects = self.face_detector.detectMultiScale(gray, 1.1, 4)
        
        faces = []
        locations = []
        
        for (x, y, w, h) in face_rects:
            face = image[y:y+h, x:x+w]
            faces.append(face)
            locations.append((x, y, x+w, y+h))
        
        return faces, locations
    
    def predict_mask(self, face):
        """
        Predict if face has mask or not
        """
        # Preprocess face
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)
        
        # Make prediction
        prediction = self.model.predict(face)[0]
        return prediction
    
    def detect_mask_in_image(self, image_path, output_path=None):
        """
        Detect face mask in static image
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"[ERROR] Could not load image from {image_path}")
            return
        
        original = image.copy()
        
        # Detect faces
        if hasattr(self.face_detector, 'setInput'):  # DNN method
            faces, locations = self.detect_faces_dnn(image)
        else:  # Haar Cascade method
            faces, locations = self.detect_faces_haar(image)
        
        # Process each face
        for (face, (startX, startY, endX, endY)) in zip(faces, locations):
            # Predict mask
            prediction = self.predict_mask(face)
            
            # Determine label and color
            mask_prob = prediction[0]  # with_mask probability
            no_mask_prob = prediction[1]  # without_mask probability
            
            if mask_prob > no_mask_prob:
                label = "Mask"
                color = (0, 255, 0)  # Green
                confidence = mask_prob
            else:
                label = "No Mask"
                color = (0, 0, 255)  # Red
                confidence = no_mask_prob
            
            # Draw bounding box and label
            label_text = f"{label}: {confidence:.2f}"
            cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)
            
            # Calculate text position
            y_pos = startY - 10 if startY - 10 > 10 else startY + 20
            cv2.putText(image, label_text, (startX, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        
        # Display results
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        plt.title("Original Image")
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Face Mask Detection")
        plt.axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            cv2.imwrite(output_path.replace('.png', '_detected.jpg'), image)
        
        plt.show()
        
        return image
    
    def detect_mask_realtime(self):
        """
        Real-time face mask detection using webcam
        """
        print("[INFO] Starting real-time face mask detection...")
        print("Press 'q' to quit")
        
        # Initialize webcam
        vs = cv2.VideoCapture(0)
        
        while True:
            ret, frame = vs.read()
            if not ret:
                break
            
            # Detect faces
            if hasattr(self.face_detector, 'setInput'):  # DNN method
                faces, locations = self.detect_faces_dnn(frame)
            else:  # Haar Cascade method
                faces, locations = self.detect_faces_haar(frame)
            
            # Process each face
            for (face, (startX, startY, endX, endY)) in zip(faces, locations):
                # Predict mask
                prediction = self.predict_mask(face)
                
                # Determine label and color
                mask_prob = prediction[0]  # with_mask probability
                no_mask_prob = prediction[1]  # without_mask probability
                
                if mask_prob > no_mask_prob:
                    label = "Mask"
                    color = (0, 255, 0)  # Green
                    confidence = mask_prob
                else:
                    label = "No Mask"
                    color = (0, 0, 255)  # Red
                    confidence = no_mask_prob
                
                # Draw bounding box and label
                label_text = f"{label}: {confidence:.2f}"
                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
                
                # Calculate text position
                y_pos = startY - 10 if startY - 10 > 10 else startY + 20
                cv2.putText(frame, label_text, (startX, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            
            # Display frame
            cv2.imshow("Face Mask Detection", frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        vs.release()
        cv2.destroyAllWindows()

# Usage Examples and Instructions
def main():
    """
    Main function demonstrating how to use the Face Mask Detection system
    """
    detector = FaceMaskDetector()
    
    print("=== Face Mask Detection System ===")
    print("1. Train new model")
    print("2. Load existing model and test on image")
    print("3. Real-time detection with webcam")
    print("4. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-4): ")
        
        if choice == '1':
            # Training
            dataset_path = input("Enter dataset path (default: ./dataset): ") or "./dataset"
            
            if not os.path.exists(dataset_path):
                print(f"[ERROR] Dataset path {dataset_path} does not exist!")
                continue
            
            epochs = int(input("Enter number of epochs (default: 20): ") or "20")
            
            print("[INFO] Starting training...")
            history = detector.train_model(dataset_path, epochs=epochs)
            detector.plot_training_history(history)
            print("[INFO] Training completed! Model saved as 'mask_detector.model'")
        
        elif choice == '2':
            # Image detection
            model_path = input("Enter model path (default: mask_detector.model): ") or "mask_detector.model"
            
            if not os.path.exists(model_path):
                print(f"[ERROR] Model file {model_path} does not exist!")
                print("Please train the model first or provide correct path.")
                continue
            
            detector.load_model(model_path)
            detector.load_face_detector()
            
            image_path = input("Enter image path: ")
            if not os.path.exists(image_path):
                print(f"[ERROR] Image file {image_path} does not exist!")
                continue
            
            output_path = input("Enter output path (optional): ") or None
            detector.detect_mask_in_image(image_path, output_path)
        
        elif choice == '3':
            # Real-time detection
            model_path = input("Enter model path (default: mask_detector.model): ") or "mask_detector.model"
            
            if not os.path.exists(model_path):
                print(f"[ERROR] Model file {model_path} does not exist!")
                print("Please train the model first or provide correct path.")
                continue
            
            detector.load_model(model_path)
            detector.load_face_detector()
            detector.detect_mask_realtime()
        
        elif choice == '4':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice! Please enter 1-4.")

if __name__ == "__main__":
    main()


# ============================================================================
# SETUP INSTRUCTIONS
# ============================================================================

"""
SETUP INSTRUCTIONS:

1. INSTALL REQUIRED PACKAGES:
   pip install tensorflow opencv-python matplotlib scikit-learn pillow numpy

2. DOWNLOAD DATASET:
   - Download from: https://github.com/RithikSuthan/Face-Mask-Detection/tree/master/dataset
   - Extract to ./dataset/ folder
   - Structure should be:
     dataset/
     ├── with_mask/
     └── without_mask/

3. DOWNLOAD FACE DETECTION MODEL (OPTIONAL - for better face detection):
   - Download deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel
   - From: https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector
   - Place in the same directory as this script
   - If not available, the system will use Haar Cascade as fallback

4. USAGE:

   A. TRAINING:
      python face_mask_detection.py
      Choose option 1, provide dataset path, set epochs
      
   B. IMAGE DETECTION:
      python face_mask_detection.py
      Choose option 2, provide model path and image path
      
   C. REAL-TIME DETECTION:
      python face_mask_detection.py
      Choose option 3, provide model path
      Press 'q' to quit real-time detection

5. OUTPUT FILES:
   - mask_detector.model: Trained model
   - training_plot.png: Training accuracy/loss graphs
   - Detected images (if output path specified)

FEATURES:
- Transfer Learning with MobileNetV2 for high accuracy
- Data augmentation for better generalization
- Real-time detection with bounding boxes
- Color-coded predictions (Green=Mask, Red=No Mask)
- Confidence scores for each prediction
- Support for both DNN and Haar Cascade face detection
- Training visualization graphs
- Easy-to-use interface with menu system
"""