import numpy as np
from nltk.tokenize import RegexpTokenizer
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Activation
from keras.optimizers import RMSprop
import matplotlib.pyplot as plt
import pickle
import heapq

# ✅ Load and preprocess text
path = r"D:\Documents\Projects\Python\Next Word Prediction Model\1661-0.txt"
text = open(path, encoding="utf-8").read().lower()
print('corpus length:', len(text))

# ✅ Tokenize text into words
tokenizer = RegexpTokenizer(r'\w+')
words = tokenizer.tokenize(text)
unique_words = np.unique(words)
unique_word_index = dict((c, i) for i, c in enumerate(unique_words))
index_to_word = dict((i, c) for i, c in enumerate(unique_words))

WORD_LENGTH = 5
prev_words = []
next_words = []

for i in range(len(words) - WORD_LENGTH):
    prev_words.append(words[i:i + WORD_LENGTH])
    next_words.append(words[i + WORD_LENGTH])

print("Example input:", prev_words[0])
print("Example output:", next_words[0])

# ✅ Create input/output sequences
X = np.zeros((len(prev_words), WORD_LENGTH, len(unique_words)), dtype=bool)
Y = np.zeros((len(next_words), len(unique_words)), dtype=bool)

for i, each_words in enumerate(prev_words):
    for j, each_word in enumerate(each_words):
        X[i, j, unique_word_index[each_word]] = 1
    Y[i, unique_word_index[next_words[i]]] = 1

# ✅ Build the LSTM model
model = Sequential()
model.add(LSTM(128, input_shape=(WORD_LENGTH, len(unique_words))))
model.add(Dense(len(unique_words), activation='softmax'))

optimizer = RMSprop(learning_rate=0.01)
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# ✅ Train the model
history = model.fit(X, Y, validation_split=0.05, batch_size=128, epochs=2, shuffle=True).history

# ✅ Save model and history
model.save('keras_next_word_model.keras')
pickle.dump(history, open("history.p", "wb"))

# ✅ Load model and history (for plotting)
model = load_model('keras_next_word_model.keras')
history = pickle.load(open("history.p", "rb"))

# ✅ Plot accuracy and loss
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history['accuracy'])
plt.plot(history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.subplot(1, 2, 2)
plt.plot(history['loss'])
plt.plot(history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.tight_layout()
plt.show()

# ✅ Helper function to prepare input
def prepare_input(text):
    x = np.zeros((1, WORD_LENGTH, len(unique_words)))
    words_input = text.lower().split()
    for t, word in enumerate(words_input[-WORD_LENGTH:]):  # take last n words
        if word in unique_word_index:
            x[0, t, unique_word_index[word]] = 1
    return x

# ✅ Function to sample the top-n predictions
def sample(preds, top_n=3):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-8)  # avoid log(0)
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return heapq.nlargest(top_n, range(len(preds)), preds.take)

# ✅ Predict next word completions
def predict_completions(text, n=3):
    x = prepare_input(text)
    preds = model.predict(x, verbose=0)[0]
    next_indices = sample(preds, n)
    return [index_to_word[idx] for idx in next_indices]

# ✅ Example usage
quotes = [
    "It is not a lack of love, but a lack of friendship that makes unhappy marriages.",
    "That which does not kill us makes us stronger.",
    "I'm not upset that you lied to me, I'm upset that from now on I can't believe you.",
    "And those who were seen dancing were thought to be insane by those who could not hear the music.",
    "It is hard enough to remember my opinions, without also remembering my reasons for them!"
]

for q in quotes:
    seq = q.lower().split()[:WORD_LENGTH]
    prompt = ' '.join(seq)
    print(f"\nInput: {prompt}")
    predictions = predict_completions(prompt, 5)
    print("Predicted next words:", predictions)
