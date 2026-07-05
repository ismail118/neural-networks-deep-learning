import mnist_loader
import network

def main():
    print("Loading data MNIST...")
    # Load data
    training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
    print(f"Data berhasil di-load! Jumlah training data: {len(training_data)}\n")

    print("Membuat Neural Network...")
    # Setup architecture: 784 input, 30 hidden, 10 output
    net = network.Network([784, 30, 10])

    print("Memulai proses training (SGD)...")
    # Training: 30 epochs, mini-batch size 10, learning rate 3.0
    net.SGD(training_data, epochs=30, mini_batch_size=10, eta=3.0, test_data=test_data)

    print("Training selesai!")

if __name__ == "__main__":
    main()