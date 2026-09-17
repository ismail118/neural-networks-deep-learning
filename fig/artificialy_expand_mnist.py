"""expand_mnist.py
~~~~~~~~~~~~~~~~~~

Take the 50,000 MNIST training images, and create an expanded set of
250,000 images, by displacing each training image up, down, left and
right, by one pixel. Save the resulting file to
../data/mnist_expanded.pkl.gz.

Updated for Python 3.10+.
"""

# Standard library
import gzip
import os.path
import pickle
import random

# Third-party libraries
import numpy as np

print("Expanding the MNIST training set")

if os.path.exists("../data/mnist_expanded.pkl.gz"):
    print("The expanded training set already exists. Exiting.")
else:
    # Membuka dataset MNIST bawaan
    with gzip.open("../data/mnist.pkl.gz", "rb") as f:
        # encoding='latin1' / 'bytes' diperlukan agar pickle Python 2 bisa dibaca di Python 3
        training_data, validation_data, test_data = pickle.load(
            f, encoding="latin1"
        )

    expanded_training_pairs = []
    j = 0  # Counter

    for x, y in zip(training_data[0], training_data[1]):
        expanded_training_pairs.append((x, y))
        image = np.reshape(x, (-1, 28))
        j += 1
        if j % 1000 == 0:
            print(f"Expanding image number {j}")

        # Detail pergeseran 1 piksel (atas, bawah, kiri, kanan)
        for d, axis, index_position, index in [
            (1, 0, "first", 0),
            (-1, 0, "first", 27),
            (1, 1, "last", 0),
            (-1, 1, "last", 27),
        ]:
            new_img = np.roll(image, d, axis)
            if index_position == "first":
                new_img[index, :] = np.zeros(28)
            else:
                new_img[:, index] = np.zeros(28)
            expanded_training_pairs.append((np.reshape(new_img, 784), y))

    # Acak urutan pasangan data hasil ekspansi
    random.shuffle(expanded_training_pairs)

    # Pisahkan kembali pasangan (X, Y)
    images, labels = zip(*expanded_training_pairs)
    expanded_training_data = (np.array(images), np.array(labels))

    print("Saving expanded data. This may take a few minutes.")
    with gzip.open("../data/mnist_expanded.pkl.gz", "wb") as f:
        pickle.dump(
            (expanded_training_data, validation_data, test_data),
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print("Done!")