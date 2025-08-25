
def setup(text_file, block_size=8, batch_size=4):
    """
    Perform initial setup for the model.
    Add your initialization code here.
    """

    with open(text_file, 'r', encoding='utf-8') as f:
        text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)

    config = {
        'text': text,
    }

    return config