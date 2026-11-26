# 1) Indexing stage

dataset = []
current_idx = 1 
word2idx = {}

for word in dataset:
    if word not in word2idx:
        word2idx[word] = current_idx
        current_idx += 1


print(word2idx)

# Why is current_idx initilized in 1 rather than 0?
# Number 0 is reserved for "padding" for when sentences are shorter than expected

# 2) Embedding stage

