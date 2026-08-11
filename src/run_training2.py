import mnist_loader
import network2


def main():
    print("Loading data MNIST...")
    training_data, validation_data, test_data = mnist_loader.load_data_wrapper()

    print("Training network with SGD...")
    net = network2.Network([784, 30, 10], cost=network2.CrossEntropyCost)
    net.SGD(training_data, epochs=30, mini_batch_size=10, eta=0.5, lmbda=5.0, evaluation_data=validation_data, monitor_evaluation_cost=True, monitor_evaluation_accuracy=True, monitor_training_cost=True, monitor_training_accuracy=True)
    print("Training complete!")

if __name__ == "__main__":
    main()