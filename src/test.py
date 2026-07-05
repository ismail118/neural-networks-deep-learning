import numpy as np

sizes = [2, 3, 1]

x = [np.random.randn(y, 1) for y in sizes[1:]]
print(x)

print(sizes[:-1])
print(sizes[1:])

for x, y in zip(sizes[:-1], sizes[1:]):
    print(f"Layer with {x} neurons connects to layer with {y} neurons.")

for x in range(30):
    print(f" test {x}")

for x in range(0, 10, 2):
    print(f"{x}")

a = []
for x in range(0, 5):
    a.append(x)
print(f"coba {a}")
print(f"coba {a[-1]}")