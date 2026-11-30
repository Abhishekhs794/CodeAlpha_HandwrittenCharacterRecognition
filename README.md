# Handwritten Character & Digit Recognition

Machine learning image classification pipeline for recognizing handwritten digits and characters (MNIST / EMNIST), paired with a client-side CNN inference workbench built in React and TypeScript.

## Models & Metrics
- **Client-Side CNN (`scripts/train.py` & `src/`):** 36-class convolutional network trained on 75,000 MNIST + EMNIST samples (98.64% MNIST test accuracy, 88.38% EMNIST letter accuracy).
- **Evaluation Pipeline (`ml_model/handwritten_recognition.py`):** Multi-Layer Perceptron Neural Network and Random Forest (`scikit-learn`) evaluated across Accuracy, Precision, Recall, and F1-Score.

## Run the ML Evaluation Script
```bash
pip install -r requirements.txt
python ml_model/handwritten_recognition.py

