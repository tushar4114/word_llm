# Read and prepare text
file = open("essay.txt", "r")
text = file.read().lower()
file.close()

words = text.split()

# Create vocabulary
vocab = sorted(set(words))
word_to_id = {}

for index, word in enumerate(vocab):
    word_to_id[word] = index

# Create sequences
SEQUENCE_LENGTH = 5

X = []
y = []

for i in range(len(words) - SEQUENCE_LENGTH):
    input_words = words[i:i + SEQUENCE_LENGTH]
    target_word = words[i + SEQUENCE_LENGTH]

    input_ids = []
    for w in input_words:
        input_ids.append(word_to_id[w])

    target_id = word_to_id[target_word]

    X.append(input_ids)
    y.append(target_id)

print("First numeric input:", X[0])
print("First numeric target:", y[0])
