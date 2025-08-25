import re
import torch
import torch.nn as nn
from torch.nn import functional as F

with open('war_and_peace.txt', 'r', encoding='utf-8') as f:
    text = f.read()


# Extracting Unique Characters from Text Data

chars = sorted(list(set(text)))  # Convert set to list, then sort unique characters
vocab_size = len(chars)          # Calculate vocabulary size
print(' '.join(chars))           # Display unique characters
print('\nVocab_size is', vocab_size)  # Display vocabulary size

text = re.sub(r'[^a-zA-Z\s,.:;?_&$!"()\-\*\[\]]', '', text)
text = text.lower()

# show the output
# print the length of preprocessed text:
print(f'Total length of cleaned text: {len(text)}')

# print to preview the cleaned text
print(f'\n\nPreview of the cleaned text:\n{text[:200]}')

stoi = {ch: i for i, ch in enumerate(chars)}  # Create a mapping from character to index
itos = {i: ch for i, ch in enumerate(chars)}  # Create a mapping from index to character
encode = lambda s: [stoi[c] for c in s]  # Function to encode a string to indices
decode = lambda l: ''.join([itos[i] for i in l])  # Function to decode indices back to a string

# show the output
# print statements to see the output for encoding and decoding the string "the princess smiled".
print(encode("the princess smiled"))
print(decode(encode("the princess smiled"))) # Bigram to index

data = torch.tensor(encode(text), dtype=torch.long)  # Convert encoded text to a tensor

print(data.shape, data.dtype)
print(data[:100]) # Preview of the encoded data

# Split the data into train and validation sets
n = int(0.9 * len(data))  # 90% for training
train_data = data[:n]  # Training data
val_data = data[n:]    # Validation data

print(f'Train data size: {train_data.shape}, Validation data size: {val_data.shape}')  # Display sizes of train and validation data

torch.manual_seed(1337)  # Set random seed for reproducibility
batch_size = 4  # Number of sequences in a batch
block_size = 8  # Length of each sequence

def get_batch(split):
    data = train_data if split == 'train' else val_data  # Select data based on split
    ix = torch.randint(len(data) - block_size, (batch_size,))  # Randomly select starting indices for sequences
    x = torch.stack([data[i:i + block_size] for i in ix])  # Create input sequences
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])  # Create target sequences (next character)
    return x, y  # Return input and target sequences

# Example usage of get_batch function
xb, yb = get_batch('train')  # Get a batch of training data
b = 0
print("Input tensor (xb):",xb[b])
for t in range(block_size):
    context = xb[b, :t + 1]  # Get context up to time t
    target = yb[b, t]  # Get the target character at time t
    print(f"Time step {t}: context = {context.tolist()}, target = {target.item()}")  # Print context and target for each time step


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B, T) tensor of integers
        logits = self.token_embedding_table(idx)  # (B, T, C)
        if targets is None:
            loss = None
        else:
            ## YOUR SOLUTION HERE ##
            B, T, C = logits.shape
            logits = logits.view(B * T, C)  # Reshape logits to (B*T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)  # Compute cross-entropy loss
        return logits, loss
