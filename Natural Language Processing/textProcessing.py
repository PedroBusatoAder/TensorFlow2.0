import tensorflow as tf
print(tf.__version__)

from tensorflow.keras.layers import TextVectorization                                   # TextVectorization comes as a sustitue to Tokenizer() function

sentences = [
    "I like eggs and ham.",
    "I love chocolates and bunnies.",
    "I hate onions."
]

max_vocab_size = 20000                                                                  # It's always two less than what you set --> <padding> and <unknown> tags take two spaces

vectorization_layer = TextVectorization(
    max_tokens = max_vocab_size,                                                        
    standardize = "lower_and_strip_punctuation",                                        # Converts everything to lower case and removes punctuation.
    split = "whitespace",                                                               # Splits words with whitespaces
    output_mode = "int"                                                                 # Each word is converted into an integer
)

vectorization_layer.adapt(sentences)                                                    # Tokenize our document (sentences variable) --> In a way, "Trains" the TextVectorization layer 
                                                                                        # What it actually does is mapping the most frequent words to integers, respecting the max_tokens attribute
sequences = vectorization_layer(sentences)                                              # Actually using the vectorization_layer after fitting it

# print(sequences)                                                                      # If we see results, we can see padding has been automatically done
# print(vectorization_layer.get_vocabulary())                                           # List of words in an ordered manner, depending on their frequency. First position (0) is assigned to padding
word2idx = {v: k for k, v in enumerate(vectorization_layer.get_vocabulary())}           # We reverse key-value relationship to access words through the word itself (value) rather than through the index (key)
# print(word2idx["i"])

# --- Truncating --- #
vectorization_layer_truncated = TextVectorization(                                      # We are testing out truncation
    max_tokens = max_vocab_size,
    output_sequence_length = 3
)

vectorization_layer_truncated.adapt(sentences)
sequences_truncated = vectorization_layer_truncated(sentences)
# print(sequences_truncated)                                                            # We see each document (sentence) was limited to length of three

# --- Ragged (no padding) --- #
vectorization_layer_ragged = TextVectorization(
    max_tokens = max_vocab_size,
    ragged = True
)

vectorization_layer_ragged.adapt(sentences)
sequences_ragged = vectorization_layer_ragged(sentences)
# print(sequences_ragged)


# --- Front padding --- #
from tensorflow.keras.utils import pad_sequences                                        # One of the differences between TextVectorization() layer with old Tokenizer() layer is padding = "pre" 
# defaults for pad_sequences:
# tf.keras.utils.pad_sequences(
#   sequences,
#   maxlen = None,
#   dtype = "int32",
#   padding = "pre",
#   truncating = "pre",
#   value = 0.0
# )

padded = pad_sequences(
    sequences_ragged.to_list(),                                                         # We need to covert the ragged tensor to an iterable list (if not shows error: 'sequences' must be iterable). It is the same, just a different kind of Keras object
    padding = "pre"
)
# print(padded)
