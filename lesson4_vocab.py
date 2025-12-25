file = open("essay.txt", "r")
text = file.read().lower()
file.close()

words = text.split()

vocab = sorted(set(words))

word_to_id = {}
id_to_word = {}

for index, word in enumerate(vocab):
    word_to_id[word] = index
    id_to_word[index] = word

print("Word to ID:", list(word_to_id.items())[:10])
print("ID to Word:", list(id_to_word.items())[:10])
print(word_to_id["artificial"])
print(id_to_word[word_to_id["artificial"]])
