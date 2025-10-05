import nltk
from nltk.corpus import brown
from collections import Counter
from nltk.util import bigrams

nltk.download('brown')

# Get Brown Corpus sentences and add start/end tokens
sentences = [['<s>'] + [word.lower() for word in sent] + ['</s>'] for sent in brown.sents()]

# Generate bigrams for the entire Brown corpus
all_bigrams = [bigram for sent in sentences for bigram in bigrams(sent)]

# Count frequency of each bigram
bigram_counts = Counter(all_bigrams)

# Print out the bigram counts for the first 10 bigrams
for i, (bigram, count) in enumerate(bigram_counts.items()):
    if i >= 10:  # Limit to the first 10 bigrams for display
        break
    print(f"Bigram: {bigram}, Count: {count}")

print(bigram_counts.get(('the', 'dog')))
print(bigram_counts.get(('black', 'white')))
