import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)
from model_setup import setup

config = setup("war_and_peace.txt")

print(config['text'][:200])  # Preview the first 100 characters of the text

