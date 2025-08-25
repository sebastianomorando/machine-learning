<html><head></head><body>#!/usr/bin/env python
# coding: utf-8

# <details><summary style="display:list-item; font-size:16px; color:blue;">Jupyter Help</summary>
#     
# Having trouble testing your work? Double-check that you have followed the steps below to write, run, save, and test your code!
# 
# [Click here for a walkthrough GIF of the steps below](https://static-assets.codecademy.com/Courses/ds-python/jupyter-help.gif)
# 
# Run all initial cells to import libraries and datasets. Then follow these steps for each question:
# 
# 1. Add your solution to the cell with `## YOUR SOLUTION HERE ##`.
# 2. Run the cell by selecting the `Run` button or the `Shift`+`Enter` keys.
# 3. Save your work by selecting the `Save` button, the `command`+`s` keys (Mac), or `control`+`s` keys (Windows).
# 4. Select the `Test Work` button at the bottom left to test your work.
# 
# ![Screenshot of the buttons at the top of a Jupyter Notebook. The Run and Save buttons are highlighted](https://static-assets.codecademy.com/Paths/ds-python/jupyter-buttons.png)

# ### Setup

# **Dataset Preparation for Training**
# 
# Run the setup cell below to load the preprocessed, tokenized, and batched text from [_War and Peace_](https://www.gutenberg.org/files/2600/2600-0.txt). The `setup` function initializes the configuration, specifying the block size and batch size for effective training.
# 
# The configuration is stored in the `config` dictionary and includes:
# 
# - `text`: the full preprocessed text
# - `chars`: unique characters from the text
# - `vocab_size`: total number of unique characters
# - `train_data`: dataset for training
# - `val_data`: dataset for validation
# - `get_batch`: function to retrieve data batches
# - `decode`: function to convert indices back to characters
# - `encode`: function to convert characters to indices
# - `block_size`: the number of characters per input block
# - `batch_size`: number of sequences per batch
# - `device`: set to &#39;cuda&#39; if available; otherwise, it defaults to &#39;cpu&#39;
# - `eval_interval`: interval for evaluating losses during training 
# - `eval_iters`: number of iterations for loss evaluation 
# - `max_iters`: maximum number of training iterations 
# 
# The `device` is set to `cuda` if available; otherwise, it defaults to `cpu`. Evaluation parameters are defined to monitor training progress.
# 
# We confirm the successful loading of the data by printing the vocabulary size and the first 100 encoded characters. Finally, a batch of training data is generated using `get_batch`, and we print the shapes of the input and target batches.
# 

# In[ ]:


import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)
from model_setup import setup


# Initialize the configuration using the setup function
config = setup(&#39;war_and_peace.txt&#39;, block_size=8, batch_size=4)

# Accessing variables and functions from the config dictionary
text = config[&#39;text&#39;]
chars = config[&#39;chars&#39;]
vocab_size = config[&#39;vocab_size&#39;]
train_data = config[&#39;train_data&#39;]
val_data = config[&#39;val_data&#39;]  # Added val_data extraction
get_batch = config[&#39;get_batch&#39;]
decode = config[&#39;decode&#39;]
encode = config[&#39;encode&#39;]
block_size = config[&#39;block_size&#39;]
batch_size = config[&#39;batch_size&#39;]
device = &#39;cuda&#39; if torch.cuda.is_available() else &#39;cpu&#39;
eval_interval = 500
eval_iters = 200
max_iters = 5000

# Verify loaded data
print(f&#34;Vocabulary size: {vocab_size}&#34;)
print(f&#34;First 100 encoded characters: {config[&#39;encoded_data&#39;][:100]}&#34;)

# Generate a batch and print details
xb, yb = get_batch(train_data, config[&#39;batch_size&#39;], config[&#39;block_size&#39;])
xb, yb = xb.to(device), yb.to(device)
print(f&#34;Input batch shape: {xb.shape}&#34;)
print(f&#34;Target batch shape: {yb.shape}&#34;)


# #### Note: Be sure to run the **Setup** cell above before completing the checkpoints!

# ### Checkpoint 1/6: **Implementing the Forward Method in BigramLanguageModel**
# 
# The **BigramLanguageModel** computes **logits** and **loss** to evaluate model performance on input data, essential for effective training. The `forward` method processes input indices (`idx`) and an optional `targets` parameter. It calculates **logits** using the token embedding table.
# 
# 1. Assign the dimensions of `logits` to `B`, `T`, and `C`.
# 2. Reshape `logits` to a 2D tensor of shape `(B*T, C)` for compatibility with the loss function.
# 3. Reshape `targets` to a 1D tensor of shape `(B*T)` to match the reshaped logits.
# 4. Use `F.cross_entropy` to calculate the loss with the reshaped `logits` and `targets`.
# 
# Return the `logits` and `loss` to evaluate the model&#39;s predictions and optimize parameters during training.
# 
# Don&#39;t forget to run the cell and save the notebook before selecting `Test Work`! Open the `Jupyter Help` toggle at the top of the notebook for more details.
# 

# In[ ]:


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
            B, T, C = 
            logits = 
            targets = 
            loss = 
        return logits, loss


# ### Checkpoint 2/6:  **Implementing the Generate Method in BigramLanguageModel**
# 
# The `generate` method in the `BigramLanguageModel` creates new sequences of tokens. It generates text by sampling the predicted probabilities of the next token from the model&#39;s current state.
# 
# 1. Call the model to obtain `logits` and `loss` using the input variable `idx`.
# 2. Focus on the next token probabilities by extracting the last time step from the `logits`.
# 3. Apply softmax to convert the `logits` into probabilities, storing the result in `probs`.
# 4. Sample the next token index from the probability distribution and store it in `idx_next`.
# 5. Append the sampled token index to the current context, updating `idx` with `torch.cat`.
# 
# Return `idx` to provide the generated sequence of tokens.
# Assign the `generate` method to the `BigramLanguageModel` class to enable text generation functionality.
# 
# 
# 
# Don&#39;t forget to run the cell and save the notebook before selecting `Test Work`! Open the `Jupyter Help` toggle at the top of the notebook for more details.
# 

# In[ ]:


def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        ## YOUR SOLUTION HERE ##
        logits, loss = 
        logits =   
        probs =  
        idx_next =   
        idx =   
    return idx

# Assign the generate method to the BigramLanguageModel class for token generation functionality
BigramLanguageModel.generate = generate




# ### Checkpoint 3/6: Model and Optimizer Setup
# 
# 1. Initialize `model` using `BigramLanguageModel` with `vocab_size` and move it to `device`.
# 2. Set up `optimizer` using `torch.optim.Adam` with `model.parameters()` and a learning rate of `1e-3`.
# 
# Don&#39;t forget to run the cell and save the notebook before selecting `Test Work`! Open the `Jupyter Help` toggle at the top of the notebook for more details.

# In[ ]:


## YOUR SOLUTION HERE##
# Initialize the model and move to the device
model = 
# Define the optimizer for the model
optimizer = 


# ### Checkpoint 4/6: **Implementing the Estimate Loss Function**
# 
# The `estimate_loss` function calculates the average loss over several iterations for both training and validation datasets. Use `model.eval()` to prevent weight updates. Initialize a tensor `loss_values` to track losses for each split.
# 
# 
# 1. Obtain input batches `X` and target batches `Y` from the `data` using the specified `batch_size` and `block_size`.
# 2. Move the batches `X` and `Y` to the appropriate device.
# 3. Pass the input batches `X` through the model to get `logits` and `loss`.
# 4. Store the scalar loss value in the `loss_values` tensor at index `k` using `loss.item()`.
# 5. Calculate the mean loss for the current split `losses[split]` and store it in the losses dictionary as a scalar using `.item()`.
# 
# Don&#39;t forget to run the cell and save the notebook before selecting `Test Work`! Open the `Jupyter Help` toggle at the top of the notebook for more details.
# 

# In[ ]:


# Define the estimate_loss function
@torch.no_grad()
def estimate_loss():
    model.eval() 
    losses = {&#39;train&#39;: 0, &#39;val&#39;: 0}
    for split in [&#39;train&#39;, &#39;val&#39;]:
        data = train_data if split == &#39;train&#39; else val_data
        loss_values = torch.zeros(eval_iters)
        for k in range(eval_iters):
            ## YOUR SOLUTION HERE##
            X, Y = 
            X, Y = 
            logits, loss = 
            loss_values[k] = 
        losses[split] = 
    model.train()  # Set model back to training mode
    return losses


# ### Checkpoint 5/6: **Implementing the Training Loop**
# 
# 
# The training loop optimizes the model through `max_iters`. It evaluates and prints performance on both training and validation datasets at specified intervals.
# The initial structure of the training loop includes `max_iters` for optimization and `eval_interval` for evaluating loss on training and validation sets.
# 
# 
# 1. Call the `estimate_loss()` function to get the current loss values for training and validation.
#   
# 2. Print the formatted training and validation losses.
# 
# 3. Evaluate the loss using the model on input data `xb` and targets `yb`.
# 
# Clear gradients, perform backpropagation, and update model parameters. This ensures accurate gradient calculations and effective adjustments during training.
# 
# 
# 
# Don’t forget to run the cell and save the notebook before selecting `Test Work`! Open the `Jupyter Help` toggle at the top of the notebook for more details.

# In[ ]:


# Training loop
for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        
        ## YOUR SOLUTION HERE ##
        losses =
        print(f&#34;step {iter}: train loss {losses[&#39;train&#39;]:.4f}, val loss {losses[&#39;val&#39;]:.4f}&#34;)
    
    # Evaluate the loss
    ## YOUR SOLTION HERE ##
    logits, loss = 
    
    # Zero out the gradients to avoid accumulation
    optimizer.zero_grad(set_to_none=True)
    
    # Backpropagation
    loss.backward()
    
    # Optimizer step
    optimizer.step()


# <details>
# <summary style="display:list-item; font-size:16px; color:blue;">Note on Training and Validation Loss Steps</summary>
# 
# - **Step Indicators:** Each step represents a training iteration where the model&#39;s performance is evaluated.
# - **Training Loss:** Measures how well the model learns from the training dataset, reflecting the error on this data.
# - **Validation Loss:** Evaluates the model&#39;s generalization ability on unseen data, showing how well it performs on the validation dataset.
# 
# Monitoring these losses across steps helps track progress, identify overfitting, and make necessary adjustments during training.
# </details>
# 

# ### Checkpoint 6/6: Generating New Text with the Trained Model
# 
# 
# 
# The goal is to generate new text sequences using the trained model.
# 
# 1. Initialize `context` as a tensor of zeros with shape `(1, 1)`, data type `torch.long`, and move it to the appropriate device.
# 
# 2. Use the model&#39;s `generate` method to generate new tokens. Decode the output indices into readable text with the `decode()` function.
# 
# 
# Don’t forget to run the cell and save the notebook before selecting `Test Work!` Open the `Jupyter Help` toggle at the top of the notebook for more details.
# 

# In[ ]:


# Generate new text with the trained model
## YOUR SOLUTION HERE##
context = 
generated_text = 
print(&#34;Generated text:&#34;)
print(generated_text)


# <details>
# <summary style="display:list-item; font-size:16px; color:blue;">Note on Generated Text Output</summary>
# 
# <p> As we can see the generated text is completely incoherent! The bigram model we&#39;ve built is a very simple one that only looks at two characters at any given moment to generate text. It cannot yet produce meaningful sentences. This is why the text looks random or confusing.</p>
# 
# <p>In the course of this lesson, the quality of generated text will steadily improve! We&#39;re now ready to learn about the attention mechanism, the method that enables transformers to capture longer range dependencies in text to generate more coherent text.</p>
# 
# </details>
# 

# In[ ]:




</details><script type="text/javascript" src="/relay.js"></script></body></html>