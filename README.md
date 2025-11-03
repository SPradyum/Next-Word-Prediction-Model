# 🧠 Next Word Prediction Model using Keras LSTM

This project implements a **Next Word Prediction** model using an **LSTM (Long Short-Term Memory)** network trained on a text corpus. The model learns word sequences and predicts the most probable next word, demonstrating the fundamentals of Natural Language Processing (NLP) and sequence modeling.

---

## 🚀 Features
- Tokenizes and encodes words from text using `nltk`
- Builds and trains an LSTM model using `Keras` (TensorFlow backend)
- Predicts top N probable next words for a given input sequence
- Visualizes training accuracy and loss using `matplotlib`
- Saves model in modern `.keras` format

---

## 🧩 Technologies Used
- Python 3.x  
- TensorFlow / Keras  
- NLTK  
- NumPy  
- Matplotlib  

---

## 🧠 How It Works
1. Tokenizes text into words and builds sequences.
2. Creates input-output word pairs.
3. Encodes data into one-hot vectors.
4. Trains an LSTM to predict the next word given a sequence.
5. Uses softmax to output the most probable next word(s).

---

## 🧰 Installation
```bash
pip install tensorflow keras numpy nltk matplotlib
