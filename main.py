import numpy as np
import cv2
import os
import random
import pickle
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer
import sys

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

class Neuron:
    def __init__(self, input_count, use_relu=True):
        self.weights = np.random.randn(input_count) * np.sqrt(2 / input_count)
        self.bias = 0.0
        self.output = 0.0
        self.inputs = None
        self.z = 0.0
        self.delta = 0.0
        self.use_relu = use_relu

    def activate(self, inputs):
        self.inputs = inputs
        self.z = np.dot(self.weights, inputs) + self.bias
        self.output = relu(self.z) if self.use_relu else self.z
        return self.output

    def compute_delta(self, error):
        if self.use_relu:
            self.delta = error * relu_derivative(self.z)
        else:
            self.delta = error

    def update_weights(self, learning_rate):
        self.weights -= learning_rate * self.delta * np.array(self.inputs)
        self.bias -= learning_rate * self.delta

class Layer:
    def __init__(self, neuron_count, input_count, use_relu=True):
        self.neurons = [Neuron(input_count, use_relu=use_relu) for _ in range(neuron_count)]

    def feedforward(self, inputs):
        return [neuron.activate(inputs) for neuron in self.neurons]

    def get_outputs(self):
        return [neuron.output for neuron in self.neurons]

class NeuralNetwork:
    def __init__(self, input_size, hidden_sizes, output_size, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.layers = []
        previous_size = input_size
        for hidden_size in hidden_sizes:
            self.layers.append(Layer(hidden_size, previous_size, use_relu=True))
            previous_size = hidden_size
        self.layers.append(Layer(output_size, previous_size, use_relu=False))

    def feedforward(self, inputs):
        for layer in self.layers:
            inputs = layer.feedforward(inputs)
        return inputs

    def softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / np.sum(e_x)

    def backpropagate(self, predicted, expected):
        probs = self.softmax(predicted)
        error = np.array(probs) - np.array(expected)

        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            errors = []

            if i == len(self.layers) - 1:
                errors = error
            else:
                for j, neuron in enumerate(layer.neurons):
                    err = sum(next_neuron.weights[j] * next_neuron.delta for next_neuron in self.layers[i + 1].neurons)
                    errors.append(err)

            for j, neuron in enumerate(layer.neurons):
                neuron.compute_delta(errors[j])

        for layer in self.layers:
            for neuron in layer.neurons:
                neuron.update_weights(self.learning_rate)

    def train(self, x_train, y_train, epochs):
        for epoch in range(epochs):
            combined = list(zip(x_train, y_train))
            random.shuffle(combined)
            x_train_shuffled, y_train_shuffled = zip(*combined)
            loss = 0
            for i, (x, y) in enumerate(zip(x_train_shuffled, y_train_shuffled)):
                output = self.feedforward(x)
                probs = self.softmax(output)
                self.backpropagate(output, y)
                loss += -np.sum(np.array(y) * np.log(np.clip(probs, 1e-10, 1)))
                if i == 0:
                    print(f"Epoch {epoch+1}, sample true: {y}, predicted probs: {probs}")
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")

    def predict(self, x):
        output = self.feedforward(x)
        probs = self.softmax(output)
        return np.argmax(probs), np.max(probs)

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename):
        with open(filename, 'rb') as f:
            return pickle.load(f)

def load_data(dataset_path, image_size=64):
    labels = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    label_map = {label: i for i, label in enumerate(labels)}
    x_data, y_data = [], []

    for label in labels:
        path = os.path.join(dataset_path, label)
        for file in os.listdir(path):
            img_path = os.path.join(path, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (image_size, image_size))
            img = img.flatten() / 255.0
            x_data.append(img)
            y_vector = [0] * len(labels)
            y_vector[label_map[label]] = 1
            y_data.append(y_vector)

    combined = list(zip(x_data, y_data))
    random.shuffle(combined)
    x_data[:], y_data[:] = zip(*combined)
    return list(x_data), list(y_data), label_map

class MainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Gesture Recognition GUI")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel("Press Start to recognize gestures", self)
        self.label.setGeometry(50, 20, 700, 40)

        self.button_load_model = QPushButton("Load Model", self)
        self.button_load_model.setGeometry(50, 80, 200, 40)
        self.button_load_model.clicked.connect(self.load_model)

        self.button_load_data = QPushButton("Train Model", self)
        self.button_load_data.setGeometry(50, 140, 200, 40)
        self.button_load_data.clicked.connect(self.train_model)

        self.button_start = QPushButton("Start Webcam", self)
        self.button_start.setGeometry(50, 200, 200, 40)
        self.button_start.clicked.connect(self.start_webcam)

        self.image_label = QLabel(self)
        self.image_label.setGeometry(300, 80, 480, 360)

        self.result_label = QLabel("Prediction: ", self)
        self.result_label.setGeometry(300, 460, 480, 40)
        self.result_label.setStyleSheet("font-size: 16px;")

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.cap = None
        self.model = None
        self.label_map = None

    def load_model(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Load Model", "", "Pickle Files (*.pkl)")
        if filename:
            self.model = NeuralNetwork.load(filename)
            label_map_file = filename.replace(".pkl", "_labels.pkl")
            if os.path.exists(label_map_file):
                with open(label_map_file, 'rb') as f:
                    self.label_map = pickle.load(f)
            QMessageBox.information(self, "Model", "Model loaded successfully.")

    def train_model(self):
        dataset_path = QFileDialog.getExistingDirectory(self, "Select Dataset Directory")
        if not dataset_path:
            return
        x_train, y_train, self.label_map = load_data(dataset_path)
        self.model = NeuralNetwork(input_size=64*64, hidden_sizes=[128, 64], output_size=len(self.label_map), learning_rate=0.01)
        self.model.train(x_train, y_train, epochs=20)
        self.model.save("gesture_model.pkl")
        with open("gesture_model_labels.pkl", 'wb') as f:
            pickle.dump(self.label_map, f)
        QMessageBox.information(self, "Training", "Training complete. Model saved.")

    def start_webcam(self):
        if self.model is None or self.label_map is None:
            QMessageBox.warning(self, "Error", "Train or load a model first.")
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "Error", "Cannot open webcam.")
            return
        self.timer.start(30)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # === Увеличенная рамка ROI ===
        x1, y1, x2, y2 = 140, 60, 340, 260
        roi = gray[y1:y2, x1:x2]
        resized = cv2.resize(roi, (64, 64))
        normalized = resized.flatten() / 255.0

        predicted_class, confidence = self.model.predict(normalized)
        reverse_map = {v: k for k, v in self.label_map.items()}

        if confidence >= 0.95:
            text = f"{reverse_map[predicted_class]}: {confidence*100:.2f}%"
        else:
            text = "No gesture"

        self.result_label.setText(f"Prediction: {text}")

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image))

    def closeEvent(self, event):
        if self.cap is not None:
            self.cap.release()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = MainApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
