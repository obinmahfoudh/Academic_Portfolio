import nltk
import collections

nltk.download('punkt_tab')
nltk.download('brown')
nltk.download('stopwords')

def main():
    brown = corpusCleaning(nltk.corpus.brown)
    #print(brown)

    word_counts = countFrequency(brown)
    #print(word_counts)
    #print(word_counts.get('the'))

    bigrams, bigram_counts = getBigrams(brown)
    #print(bigram_counts)
    #print(bigram_counts.get(('black', 'white')))

    askWord(word_counts, bigram_counts)

#Function to get a user inputted token and then present top 3 most likely to follow words
def askWord(word_counts, bigram_counts):

    word = input("Enter a token\n").lower()

    #Keep asking until we get a valid token or they quit program
    while word not in word_counts:
        print("Word not found in corpus")
        while True:
            action = input("Would you like to try again (a) or quit (b)\n").lower()
            if action == 'b':
                print("Program ending")
                return
            elif action == 'a':
                break
            else:
                print("Invalid input.")
        word = input("Enter a token\n").lower()

    #Keep looping until user quits. 
    while True:
        #Get top three most likely to follow words and present them to user to choose
        top_next_words = get_top_next_words(word, bigram_counts, word_counts)
    
        print(f"Which word should follow '{word}':")
        i= 1
        for bigram, prob in top_next_words:
            print(f"{i}) {bigram[1]} P({bigram[0]} {bigram[1]}) = {prob}")
            i+=1
        print("4) QUIT")

        #Get user input to choose what word to follow
        action = input()
        #If they input anything not valid default to choice 1
        try:
            action = int(action)
        except ValueError:
            print("Invalid input. Will default to choice 1")
            word = top_next_words[0][0][1]
        
        #Quit program if they select 4
        if action == 4:
            print("Program ending")
            break
        else:
            # Ensure action is within valid range
            #If action is out of bounds or non existend then default to 1
            # When there is not enough options will just loop back till user quits
            try:
                if action < 1 or action > 3:
                    print("Invalid choice, will default to choice 1")
                    word= top_next_words[0][0][1]
                else:
                    word = top_next_words[action-1][0][1]
            except:
                print("Invalid choice, will default to choice 1")


# Function to get top 3 possible words based on probability
def get_top_next_words(word, bigram_counts, word_counts):
    # Get all the bigrams with word
    possible_bigrams= []
    for bigram, count in bigram_counts.items():
        if bigram[0] == word:
            possible_bigrams.append(bigram)
    

    #Get the probability of each bigram
    top_words = []
    for bigram in possible_bigrams:
        big_freq = bigram_counts.get(bigram)
        word_freq = word_counts.get(bigram[0])
        prob = big_freq / word_freq
        top_words.append((bigram, prob))

    #Sort by highest probability
    top_words.sort(key= lambda x: x[1], reverse= True)
    #print(top_words)
    
    return top_words[:3]



# Function to clean corpus sentences
# Lowercases all words and adds start and stop tokens
def corpusCleaning(corpus):
    new_corpus = []
    stop_words = set(nltk.corpus.stopwords.words('english'))
    #Lowercase sentences and remove stopwords
    for sent in corpus.sents():
        #print(sent)
        sent = [word.lower() for word in sent if word.lower() not in stop_words]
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
