import mnist_loader

from sklearn import svm

def svm_baseline():
    training_data, validation_data, test_data = mnist_loader.load_data()

    # for savety, convert to list
    training_data = list(training_data)
    validation_data = list(validation_data)
    test_data = list(test_data)

    # training svm
    clf = svm.SVC()
    clf.fit(training_data[0], training_data[1])

    #test
    predictions = [int(a) for a in clf.predict(test_data[0])]
    num_correct = sum(int(a == y) for a, y in zip(predictions, test_data[1]))
    print("Baseline classifier using an SVM.")
    print(f"{num_correct} of {len(test_data[1])} values correct")

if __name__ == "__main__":
    svm_baseline()