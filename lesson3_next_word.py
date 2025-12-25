file = open("essay.txt", "r")
text = file.read().lower()
file.close()

words = text.split()

SEQUENCE_LENGTH = 5

inputs = []
targets = []

for i in range(len(words) - SEQUENCE_LENGTH):
    input_words = words[i:i + SEQUENCE_LENGTH]
    target_word = words[i + SEQUENCE_LENGTH]
    
    inputs.append(input_words)
    targets.append(target_word)
    print("i =", i)
    print("Input:", input_words)
    print("Target:", target_word)
    print("----")

print("First input:", inputs[0])
print("First target:", targets[0])
