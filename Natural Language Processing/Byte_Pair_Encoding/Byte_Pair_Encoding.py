import argparse
import os
import string
import collections
import timeit

#Setting initial vocab of english letters used to clean files
initial_vocab = list(string.ascii_letters)

def main():
    #Set default training size
    #Get arguments from console, if argument is invalid or incorrect dont use it
    args = GetArguments()
    k, train_file, test_file = parseArguments(args)
    #print(k, train_file, test_file)

    
    trainTokenized = readFile(train_file, 0)
    #print(trainSentence)
    #print(getFrequencies(trainSentence))

    vocab, trainTokenized, training_time = kMerges(k, trainTokenized)
    writeFile(vocab)

    #print(vocab)
    #print(tokenizedText)
    #print(training_time)

    trainTokenized = removeStopToken(trainTokenized)
    #print(tokenizedText)
  
    testTokenized = readFile(test_file, 1)
    tokenizedText, tokenization_time = replaceWithVocab(vocab, testTokenized)
    writeToken(tokenizedText)
    #print(testTokenizedVocab)

    printOutput(k, train_file, test_file, training_time, tokenization_time, tokenizedText)

#Function to write vocab to file
def writeFile(vocab):
    with open("VOCAB.txt", "w") as f:
        for v in vocab:
            f.write(v + "\n")
#Function to write tokenized text to file
def writeToken(tokenizedText):
    with open("RESULT.txt", "w") as f:
        print(tokenizedText, file=f)
    
#Function to print output of all metrics
def printOutput(k, train_file, test_file, training_time, tokenization_time, tokenizedText):
    print("Bin-Mahfoudh, Obaid solution:")
    print("Number of merges: " + str(k))
    print("Training file name: " + train_file)
    print("Test file name: " + test_file)
    print("\nTraining time: " + str(training_time) + " seconds")
    print("Tokenization time: " + str(tokenization_time) + " seconds")
    #Loop to print first 20 tokens
    if len(tokenizedText) > 20:
        count= 0
        output= []
        print("\nTokenization result: ")
        for token in tokenizedText:
            if token != " ":
                output.append(token)
                count+=1
                if count == 20:
                    break
        print(output)
        print("\nTokenized text is longer than 20 tokens")
    else:
        print("\nTokenization result: " + tokenizedText)

    
#Funciton to merge tokens to vocab
def replaceWithVocab(vocab, testText):
    #Start timer and break up text into characters
    start = timeit.default_timer()
    tokenized_text = list(testText)
    #print(tokenized_text)

    #Go through vocab and merge tokens in text that are in it
    for index in range(52, len(vocab)-1):
        #List containing merged tokens based on vocab
        updatedText= []
        #Current vocab index 
        vo = vocab[index]
        i=0
        #Loop through characters in sentence and merge them if they are a token in the vocab
        while i < len(tokenized_text):
            #print(i)
            #Check to make sure we're in bounds and then check if it matches vocab word, skip next character if we find match otherwise go to next
            if i < len(tokenized_text)-1 and tokenized_text[i]+tokenized_text[i+1] == vo:
                updatedText.append(tokenized_text[i] + tokenized_text[i+1])
                i+=2
            else:
                updatedText.append(tokenized_text[i])
                i+=1
        #Set tokenized text to newly merged tokens
        tokenized_text = updatedText

    end = timeit.default_timer()
    #print(tokenized_text)
    return tokenized_text, end-start
    

#Function to remove stop tokens from tokenized text
def removeStopToken(tokenizedText):
    #list containing new tokenized text without stop token
    updatedText= []
    #Go into lists of words
    for words in tokenizedText:
        updatedWord= []
        #Go into words in list
        for word in words:
            #Go into characters in word
            #print(word)
            if word != '_':
                newWord = word.replace('_', '')
                updatedWord.append(newWord)
        #Append word to new text list
        updatedText.append(updatedWord)
    return updatedText

#Function to get frequencies of pairs in text
def getFrequencies(tokenizedText):
    #Use default dict to be used as counter since it starts from zero 
    pairFrequency = collections.defaultdict(int)
    #Go through words and count frequency of each pair of letters
    for word in tokenizedText:
        #print(word)
        #Empty list containing pairs
        pairs= []
        #Loop through characters in word and get pairs
        for i in range(len(word)-1):
            pairs.append((word[i], word[i+1]))
        #Count frequency of each pair found in word
        for pair in pairs:
            #print(pair)
            pairFrequency[pair] += 1
    return pairFrequency

#Function to perform merges on text k amount of times
def kMerges(k, tokenizedText):
    start = timeit.default_timer()
    #print(start)
    vocab = initial_vocab
    for i in range(k):
        pairs = getFrequencies(tokenizedText)
        #print(pairs)

        #If no more pairs to merge return whats been merged so far
        if not pairs:
            end= timeit.default_timer()
            return vocab, tokenizedText, end-start
        
        #Get most frequent pair and add to vocab
        mergePair = max(pairs, key=pairs.get)
        textMergePair = "".join(mergePair)
        vocab.append(textMergePair)
        #print(mergePair)

        #Replace pair in text
        #Creates empty list to contain new text
        updatedText= []
        for word in tokenizedText:
            #Empty list to contain new words after merging characters
            updatedWord= []
            i=0
            #Loop through characters in word and add character if not pair or add merged pair
            while i < len(word):
                #Check to make sure we're in bounds and then check for pair
                if i < len(word)-1 and word[i] == mergePair[0] and word[i+1] == mergePair[1]:
                    updatedWord.append(textMergePair)
                    i+=2
                else:
                    updatedWord.append(word[i])
                    i+=1
            #Add word with merged pair to text
            updatedText.append(updatedWord)
            #print(updatedText)

        #Change text to new updated text with merged pair so frequencies can be counted properly
        tokenizedText = updatedText
    #print(tokenizedText)

    end= timeit.default_timer()
    return vocab, tokenizedText, end-start

#Function to read, clean and tokenize file
def readFile(path, type):
    #Open path and read its content
    file = open(path, "r")
    content = file.read()
    file.close()
    
    #Remove punctuation
    content = content.translate(str.maketrans('', '', string.punctuation))
    #Remove letters that are not in initial vocab, learned using a list then joining is more efficient than 
    #concactenating strings since apparently concactenating creates a new string each time
    cleaned_content= []
    for char in content:
        if char in initial_vocab or char == " ":
            cleaned_content.append(char)
    cleaned_content = "".join(cleaned_content)
    if type == 1:
        return cleaned_content
    #Tokenize text and add stop token
    words = cleaned_content.split()
    tokenizedText = []
    for word in words:
        # Split word into characters and add space between them
        char_list = list(word)
        # Add stop token at the end
        char_list.append('_')
        tokenizedText.append(char_list)
    return tokenizedText

#Function to get arguments from command line
def GetArguments():
    #Define Parser
    parser = argparse.ArgumentParser()
    #Define the inputs and its type and range
    parser.add_argument("k", type=int, help = "byte-pairs")
    parser.add_argument("train_file", help= "path to training file")
    parser.add_argument("test_file", help= "path to test file")

    #Override error message to custom one
    parser.error = Print_Help
    #Set namespace values to args and return it
    args = parser.parse_args()
    return args

#Go through arguments and check them
#Changes k to 5 if input not valid and checks if train and test file exists
def parseArguments(args):
    #Check k value
    if args.k < 0 or args.k%1 != 0:
        print("Invalid number entered, will use default k value of 5")
        args.k = 5
    
    #Check training and test file
    if not os.path.isfile(args.train_file):
        print("Train file not found exiting program")
        exit(1)


    if not os.path.isfile(args.test_file):
        print("test file not found exiting program")
        exit(1)

    return args.k, args.train_file, args.test_file
    
#Custom error message for invalid arguments
def Print_Help(defaultErrorMsg):
   print("Incorrect number of arguments or invalid value of argument.")


if __name__ == "__main__":
    main()
