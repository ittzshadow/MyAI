import os
import time
import numpy as np

# ==========================
# CONFIG
# ==========================
TRAINING_FILE = "training.txt"         # your main text file
CONVERSATION_FILE = "conversation.txt" # saved learned words
EMBEDDING_DIM = 5
LEARNING_RATE = 0.05

# ==========================
# HELPER FUNCTIONS
# ==========================
def tokenize(text):
    # simple tokenizer: lowercase, split on spaces, remove punctuation
    return [word.strip(".,!?;:").lower() for word in text.split() if word.strip(".,!?;:")]

def save_conversation(vocab, embeddings):
    with open(CONVERSATION_FILE, "w", encoding="utf-8") as f:
        for word, idx in vocab.items():
            emb_str = ",".join(map(str, embeddings[idx]))
            f.write(f"{word}:{emb_str}\n")

def load_conversation():
    vocab = {}
    embeddings = []
    if os.path.exists(CONVERSATION_FILE):
        with open(CONVERSATION_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    word, emb_str = line.strip().split(":")
                    vocab[word] = len(vocab)
                    embeddings.append(np.array(list(map(float, emb_str.split(",")))))
    return vocab, np.array(embeddings) if embeddings else np.zeros((0, EMBEDDING_DIM))

def update_embeddings(tokens, vocab, embeddings):
    for i, word in enumerate(tokens):
        # Add new word to vocab and embeddings
        if word not in vocab:
            vocab[word] = len(vocab)
            if embeddings.size == 0:
                embeddings = np.random.rand(1, EMBEDDING_DIM)
            else:
                embeddings = np.vstack([embeddings, np.random.rand(1, EMBEDDING_DIM)])
        word_id = vocab[word]
        # Simple context update: adjust embedding toward neighbor words
        for j in range(max(0, i-2), min(len(tokens), i+3)):
            if i == j: continue
            neighbor = tokens[j]
            if neighbor not in vocab: continue
            neighbor_id = vocab[neighbor]
            embeddings[word_id] += LEARNING_RATE * (embeddings[neighbor_id] - embeddings[word_id])
    return vocab, embeddings

def find_similar(word, vocab, embeddings, top=3):
    if word not in vocab:
        print(f"Word '{word}' not in vocabulary.")
        return
    word_vec = embeddings[vocab[word]]
    sims = {}
    for w, idx in vocab.items():
        if w == word: continue
        sims[w] = np.dot(word_vec, embeddings[idx]) / (np.linalg.norm(word_vec) * np.linalg.norm(embeddings[idx]) + 1e-8)
    top_words = sorted(sims.items(), key=lambda x: -x[1])[:top]
    print(f"Top {top} words similar to '{word}':")
    for w, sim in top_words:
        print(f"{w}: {sim:.3f}")

# ==========================
# INITIALIZATION
# ==========================
print("Loading conversation file...")
vocab, embeddings = load_conversation()

print("Loading training file...")
if os.path.exists(TRAINING_FILE):
    with open(TRAINING_FILE, "r", encoding="utf-8") as f:
        for line in f:
            tokens = tokenize(line)
            vocab, embeddings = update_embeddings(tokens, vocab, embeddings)

print("AI is ready!")
print("Type sentences to learn, or 'similar <word>' to check similarities. Type 'quit' to exit.\n")

# ==========================
# MAIN LOOP
# ==========================
try:
    while True:
        # Check if training file updated
        if os.path.exists(TRAINING_FILE):
            with open(TRAINING_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    tokens = tokenize(line)
                    vocab, embeddings = update_embeddings(tokens, vocab, embeddings)

        # Input from user
        cmd = input("Enter command or sentence: ").strip()
        if cmd.lower() == "quit":
            break
        elif cmd.startswith("similar "):
            _, word = cmd.split(" ", 1)
            find_similar(word.lower(), vocab, embeddings)
        elif cmd == "":
            continue
        else:
            tokens = tokenize(cmd)
            vocab, embeddings = update_embeddings(tokens, vocab, embeddings)
            print("Updated embeddings for this input:")
            for word in tokens:
                print(f"{word}: {embeddings[vocab[word]]}")
            # Save new words to conversation file
            save_conversation(vocab, embeddings)
except KeyboardInterrupt:
    pass

# Save embeddings on exit
save_conversation(vocab, embeddings)
print("\nAI session saved. Goodbye!")

