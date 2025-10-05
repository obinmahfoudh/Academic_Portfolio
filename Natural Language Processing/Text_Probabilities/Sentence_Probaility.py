import nltk
import collections

nltk.download('punkt_tab')
nltk.download('brown')

def main():
    #Clean brown corpus (lowercase)
    brown = corpusCleaning(nltk.corpus.brown)
    #print(brown)

    #Count the frequency of every word
    word_counts = countFrequency(brown)
    #print(word_counts)

    #Get every bigram and their frequencies
    bigrams, bigram_counts = getBigrams(brown)
    #print(bigrams)
    #print(bigram_counts)

    #Get user inputted sentence then calculate the probability of the setence
    sentence = input("Input a sentence\n")
    sentence_bigrams, prob, bigram_probs = computeProb(sentence, word_counts, bigram_counts)
    #print(sentence_bigrams,prob)
    #print(bigram_probs)

    #Print desired output
    output(sentence, sentence_bigrams, bigram_probs, prob)

#Function to output probability
def output(sentence, sentence_bigrams, bigram_probs, prob):
    print("The sentence you inputted was: " + sentence)
    print("The bigrams and their prob are:")
    for i in range(len(sentence_bigrams)):
        print(str(sentence_bigrams[i]) + " prob: " + str(bigram_probs[i]))
    print("The total prob is : " + str(prob))

#Function to compute the probability of each bigram and total sentence
def computeProb(sentence, word_counts, bigram_counts):
    #Found this tokenizer online. It keeps the contractions like It's as one token same as brown corpus does
    sentence = nltk.tokenize.TweetTokenizer().tokenize(sentence)
    sentence= [word.lower() for word in sentence]
    #print(sentence)
    
    sentence_bigrams = makeBigrams(sentence)
    #print(sentence_bigrams)

    prob = 1
    bigram_probs = []

    #Calculate probability of sentence using bigram probabilities
    for bigram in sentence_bigrams:
        #print(bigram)

        #Get count of bigram and previous word
        big_count = bigram_counts.get(bigram)
        word_count = word_counts.get(bigram[0])
        #print(big_count, word_count)

        #If bigram or word does not exist in corpus probability is 0
        if big_count is None or word_count is None:
            bigram_probs.append(0)
            prob = prob * 0
        #If bigram is beginning or end of sentence set probability to 0.25
        elif '<s>' in bigram or '</s>' in bigram:
            bigram_probs.append(0.25)
            prob = prob * 0.25
        #Else calculate probability of bigram and calculate
        else:
            probab = big_count / word_count
            bigram_probs.append(probab)
            prob = prob * probab

    return sentence_bigrams, prob, bigram_probs



# Function to clean corpus sentences
# Lowercases all words and adds start and stop tokens
def corpusCleaning(corpus):
    new_corpus = []
    for sent in corpus.sents():
        #print(sent)
        sent = ['<s>'] + [word.lower() for word in sent] + ['</s>'] 
        new_corpus.append(sent)
    return new_corpus

#Function to get word frequency from corpus
def countFrequency(corpus):
    words= []
    for sent in corpus:
        for word in sent:
            words.append(word)
            #print(word)
    freq = dict(collections.Counter(words))
    return freq

#Function to make bigrams from sentence
def makeBigrams(sent):
    bigrams= []
    i=0
    for i in range(len(sent)-1):
        bigram= (sent[i], sent[i+1])
        bigrams.append(bigram)
    return bigrams

#Function to get bigrams and freq from corpus
def getBigrams(corpus):
    bigrams= []
    for sent in corpus:
        for i in range(len(sent)-1):
            bigram = (sent[i], sent[i+1])
            bigrams.append(bigram)
    freq= dict(collections.Counter(bigrams))
    return bigrams, freq

if __name__ == "__main__":
    main()
