file = open("essay.txt", "r")
text = file.read()
file.close()

text = text.lower()
words = text.split()

print(words)
