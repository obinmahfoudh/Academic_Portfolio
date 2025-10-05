import os
import argparse
import pandas as pd
from collections import Counter
import math
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np
from scipy.sparse import csr_matrix


os.chdir(os.path.dirname(os.path.abspath(__file__)))

def main():
    #Set default training size
    #Get arguments from console, if argument is invalid or incorrect dont use it
    args = GetArguments()
    algo, train_size = parseArguments(args)
    algo_type = ""
    if algo == 0:
        algo_type= "Naive Bayes"
    else:
        algo_type = "Logistic Regression"
    data= pd.read_csv("Combined.csv")
    data = data.dropna(subset=["Tweet"])
    valid_labels = ["Positive", "Negative", "Neutral"]
    data = data[data["Sentiment"].isin(valid_labels)]

    #Split the dataset into training and test dataset
    train = data.sample(frac= train_size / 100, random_state=0)
    test = data.drop(train.index)

    train.to_csv("Train.csv")
    test.to_csv("Test.csv")
    #print(len(train))
    #print(len(test))

    if algo == 0:
        runNaive(train, test, train_size, algo_type)
    if algo == 1:
        runLogistic(train, test, train_size, algo_type)

#Runs logistic regression model
def runLogistic(train, test, train_size, algo_type):

    print("Bin-Mahfoudh, Obaid, A solution:\n")
    print(f"Training set size: {train_size} %\n")
    print(f"Classifier type:  {algo_type}\n")
    print(f"Training classifier...\n")
    
    #Creates the vocab matrix
    vocab = create_vocab(train["Tweet"])

    #Makes bow matrix for training set
    train_bow = makeVectors(train, vocab)
    sentiment_train = train["Sentiment"]

    #Makes bow matrix for test set
    test_bow = makeVectors(test, vocab)
    sentiment_test = test["Sentiment"]

    #Creates logistic regression model and trains it
    model = LogisticRegression(solver='lbfgs', max_iter=1000)
    model.fit(train_bow, sentiment_train)

    
    #Tests model
    print("Testing Classifier...\n")
    predictions = model.predict(test_bow)

    test["Prediction"] = predictions
    test["Match"] = (test["Sentiment"] == test["Prediction"])
    print("Test results / metrics:\n")  
    #cm = confusion_matrix(sentiment_test, predictions, labels=["Positive", "Negative", "Neutral"])
    logisticMetrics(test)

    classifyLogSentence(model, vocab)

    test.to_csv("LogisticResults.csv")

# Make vocab vector from training data
def create_vocab(tweets):
    vocab = {}
    index = 0
    for tweet in tweets:
        for word in tweet.lower().split():
            #Set word to a given index
            if word not in vocab:
                vocab[word] = index
                index += 1
    return vocab

#Goes through tweets and creates word vectors based off the vocab
def tweetVector(tweet, vocab):
    vector = np.zeros(len(vocab))
    for word in tweet.lower().split():
        if word in vocab:
            vector[vocab[word]] += 1  
    return vector

#Make word vectors from given data
#Changed it to use sparse matrix since it was otherwise crashing due to memory issues
def makeVectors(data, vocab):
    #row_indices are the tweets
    #col_indices are the vocab word index
    #data_values are the counts of each word
    row_indices = []
    col_indices = []
    data_values = []

    #Go through each tweet 
    for i, tweet in enumerate(data["Tweet"]):
        #Dictionary to save the counts of each word to a given vocab index. 
        word_counts = {}
        #Go through each word in the tweet and add its counts to the vocab index
        for word in tweet.lower().split():
            if word in vocab:
                index = vocab[word]
                word_counts[index] = word_counts.get(index, 0) + 1
        #Go through the word counts we got and save them
        for index, count in word_counts.items():
            row_indices.append(i)
            col_indices.append(index)
            data_values.append(count)

    n_rows = len(data)
    n_cols = len(vocab)
    return csr_matrix((data_values, (row_indices, col_indices)), shape=(n_rows, n_cols))

#Prints metrics for logistic regression
def logisticMetrics(results):
    #Get the actual and predicted results
    y_true = results["Sentiment"]
    y_pred = results["Prediction"]

    labels = ["Positive", "Negative", "Neutral"]
    #Go through each label and print metric for them
    for label in labels:
        # Calculating based on one class vs the rest of the classes 
        # So for example Positive vs Negative and Neutral
        tp = sum((y_pred == label) & (y_true == label))
        tn = sum((y_pred != label) & (y_true != label))
        fp = sum((y_pred == label) & (y_true != label))
        fn = sum((y_pred != label) & (y_true == label))
        #Calculate metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) 
        recall = tp / (tp + fn) 
        specificity = tn / (tn + fp)
        npv = tn / (tn + fn) 
        f = 2 * (precision * recall) / (precision + recall)

        print(f"\n{label} class metrics:")
        print(f"Number of true positives: {tp}")
        print(f"Number of true negatives: {tn}")
        print(f"Number of false positives: {fp}")
        print(f"Number of false negatives: {fn}")
        print(f"Sensitivity (recall): {recall}")
        print(f"Specificity: {specificity}" )
        print(f"Precision:", precision)
        print(f"Negative Predictive Value: {npv}")
        print(f"Accuracy: {accuracy}")
        print(f"F Score: {f}")


#Function to run the naive bayes model
#Trains it then applies it to test set and prints out metrics
def runNaive(train, test, train_size, algo_type):

    print("Bin-Mahfoudh, Obaid, A solution:\n")
    print(f"Training set size: {train_size} %\n")
    print(f"Classifier type:  {algo_type}\n")
    print(f"Training classifier...\n")
    class_word_counts, class_counts = getCounts(train)
    print("Testing Classifier...\n")
    results = testNaive(test, class_word_counts, class_counts)
    print("Test results / metrics:\n")  

    #The actual sentiment vs the predicted sentiment
    y_true = results["Sentiment"]
    y_pred = results["Prediction"]

    labels = ["Positive", "Negative", "Neutral"]
    
    #Used for presentation
    #cm = confusion_matrix(y_true, y_pred, labels=labels)
    #print("Confusion Matrix:\n", cm)


    for label in labels:
        # Calculating based on one class vs the rest of the classes 
        # So for example Positive vs Negative and Neutral
        tp = sum((y_pred == label) & (y_true == label))
        tn = sum((y_pred != label) & (y_true != label))
        fp = sum((y_pred == label) & (y_true != label))
        fn = sum((y_pred != label) & (y_true == label))

        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) 
        recall = tp / (tp + fn) 
        specificity = tn / (tn + fp) 
        npv = tn / (tn + fn) 
        f = 2 * (precision * recall) / (precision + recall) 

        #Print out metrics
        print(f"\n{label} class metrics:")
        print(f"Number of true positives: {tp}")
        print(f"Number of true negatives: {tn}")
        print(f"Number of false positives: {fp}")
        print(f"Number of false negatives: {fn}")
        print(f"Sensitivity (recall): {recall}")
        print(f"Specificity: {specificity}" )
        print(f"Precision:", precision)
        print(f"Negative Predictive Value: {npv}")
        print(f"Accuracy: {accuracy}")
        print(f"F Score: {f}\n")

    #Run sentence classifier
    classifyNaiveSentence(class_word_counts, class_counts)

#Function for running the naive bayes mode on test data
def testNaive(test, class_word_counts, class_counts):

    #Prob of each class label from all documents
    total = class_counts["Positive"] + class_counts["Negative"] + class_counts["Neutral"]
    total_pos = sum(class_word_counts["Positive"].values())
    total_neg = sum(class_word_counts["Negative"].values())
    total_neut = sum(class_word_counts["Neutral"].values())
    
    #Get unique vocab size |V| for smoothing
    vocab = set()
    for word_counts in class_word_counts.values():
        vocab.update(word_counts.keys())
    vocab_size = len(vocab)

    #Laplace smoothing
    total_pos = total_pos + vocab_size
    total_neg = total_neg + vocab_size
    total_neut = total_neut + vocab_size

    #Go through each tweet and label them based on highest probability label
    for index, row in test.iterrows():
        #Get true label from row
        sentiment = row["Sentiment"]
        tokens = row["Tweet"].lower().split()
        #Prob of each class label from all documents
        prob_pos = math.log(class_counts["Positive"] / total)
        prob_neg = math.log(class_counts["Negative"] / total)
        prob_neut = math.log(class_counts["Neutral"] / total)

        #Calculate prob of sentence belonging to each class
        for token in tokens:
            prob_pos += math.log((class_word_counts["Positive"][token] + 1) / total_pos)
            prob_neg += math.log((class_word_counts["Negative"][token] + 1) / total_neg)
            prob_neut += math.log((class_word_counts["Neutral"][token] + 1) / total_neut)

        #Get the label with max probability and assign our prediction to that label
        max_prob = max(prob_pos, prob_neg, prob_neut)
        if max_prob == prob_pos:
            prediction = "Positive"
        elif max_prob == prob_neg:
            prediction = "Negative"
        else:
            prediction = "Neutral"

        #For each row create two new columns
        #Prediction for what our classifier predicts the label for that tweet to be
        #Match for if we correctly identified the label of the tweet
        test.at[index, "Prediction"] = prediction
        test.at[index, "Match"] = str(sentiment == prediction)
        

    test.to_csv("NaiveResults.csv")
    return test

def classifyLogSentence(model, vocab):
    #Loop so that we can repeatedly input sentences
    while(True):

        #Get user setence and tokenize it
        sentence = input("\nEnter a sentence\n").lower()

        vector = tweetVector(sentence, vocab).reshape(1, -1)  # Reshape to 2D array
        prediction = model.predict(vector)[0]
        print(f"Sentence was classified as {prediction}.")


        #Ask user if they want to input another sentence otherwise exit function
        option = input("Do you want to enter another sentence [Y/N]?\n").lower()
        while(option != "y" and option != "n"):
            option = input("Enter Y or N\n")
        if option == "n":
            break

#Function for predicting sentiment of a given sentence based on trained naive bayes model
def classifyNaiveSentence(class_word_counts, class_counts):
    #Loop so that we can repeatedly input sentences
    while(True):

        #Get user setence and tokenize it
        sentence = input("Enter a sentence\n").lower()
        tokens = sentence.lower().split()

        #Prob of each class label from all documents
        total = class_counts["Positive"] + class_counts["Negative"] + class_counts["Neutral"]
        prob_pos = math.log(class_counts["Positive"] / total)
        prob_neg = math.log(class_counts["Negative"] / total)
        prob_neut = math.log(class_counts["Neutral"] / total)
        #print(tokens)

        #Total words of each class
        total_pos = sum(class_word_counts["Positive"].values())
        total_neg = sum(class_word_counts["Negative"].values())
        total_neut = sum(class_word_counts["Neutral"].values())

        #Get unique vocab size |V|
        vocab = set()
        for word_counts in class_word_counts.values():
            vocab.update(word_counts.keys())
        vocab_size = len(vocab)

        #Laplace smoothing (denominator part)
        total_pos = total_pos + vocab_size
        total_neg = total_neg + vocab_size
        total_neut = total_neut + vocab_size

        #Go through tokens and calculate probability of sentence for each label
        for token in tokens:
            prob_pos += math.log((class_word_counts["Positive"][token] + 1) / total_pos)
            prob_neg += math.log((class_word_counts["Negative"][token] + 1) / total_neg)
            prob_neut += math.log((class_word_counts["Neutral"][token] + 1) / total_neut)

        #Get the label with the highest probability
        max_prob = max(prob_pos, prob_neg, prob_neut)
        #Label prediction based on max prob label
        if max_prob == prob_pos:
            prediction = "Positive"
        elif max_prob == prob_neg:
            prediction = "Negative"
        else:
            prediction = "Neutral"

        #Turn back to linear prob from log
        prob_pos = math.exp(prob_pos)
        prob_neg = math.exp(prob_neg)
        prob_neut = math.exp(prob_neut)
        
        #Print required information
        print(f"Sentence was classified as {prediction}.")
        print(f"P(<Positive>) | S) == {prob_pos}")
        print(f"P(<Negative>) | S) == {prob_neg}")
        print(f"P(<Neutral>) | S) == {prob_neut}")

        #Ask user if they want to input another sentence otherwise exit function
        option = input("Do you want to enter another sentence [Y/N]?\n").lower()
        while(option != "y" and option != "n"):
            option = input("Enter Y or N\n")
        if option == "n":
            break


#Counts words in each class and number of documents in each class
def getCounts(data):
    #Counts of each word in each class
    class_word_counts = {
    "Positive": Counter(),
    "Negative": Counter(),
    "Neutral": Counter()
    }
    #Counts of each class
    class_counts = {
        "Positive": 0,
        "Negative": 0,
        "Neutral": 0
    }

    #Go through each tweet and add counts of words for each sentiment to class_word_counts
    #Add number of classes to class_counts
    for _, row in data.iterrows():
        sentiment = row["Sentiment"]
        tokens = row["Tweet"].lower().split()
        #print(tokens)
        class_word_counts[sentiment].update(tokens)
        class_counts[sentiment] += 1
    return class_word_counts, class_counts

#Function to get arguments from command line
def GetArguments():
    #Define Parser
    parser = argparse.ArgumentParser()
    #Define the inputs and its type and range
    parser.add_argument("Algo", type=int, help = "type of algorithm to use")
    parser.add_argument("train_size", type=int, help= "percent of data to use as training")

    #Override error message to custom one
    parser.error = Print_Help
    #Set namespace values to args and return it
    args = parser.parse_args()
    return args
    
#Go through arguments and check them
#Changes k to 5 if input not valid and checks if train and test file exists
def parseArguments(args):
    #Check algo value
    if args.Algo is None:
        print("Algo value not given. Will default to 0")
        args.Algo = 0

    if args.Algo != 0 and args.Algo != 1:
        print("Invalid Algo number entered, will use default Algo value of 0")
        args.Algo = 0
    
    #Check train_size
    if args.train_size is None:
        print("Train size not given. Will default to 80")
        args.train_size = 80

    if args.train_size < 50 or args.train_size > 80:
        print("Train size out of bound (50 to 80) will default to 80")
        args.train_size = 80

    return args.Algo, args.train_size
    
#Custom error message for invalid arguments
def Print_Help(defaultErrorMsg):
   print("Incorrect number of arguments entered")


if __name__ == "__main__":
    main()
