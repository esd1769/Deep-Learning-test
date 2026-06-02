import matplotlib.pyplot as plt

x = [1,2,3]
y = [2,4,6]
z =  [1, 5, 2]

plt.plot(x, y)
plt.plot(x, z)
# 'r' is Red, 'b' is Blue. linewidth=5 makes them thick.
plt.plot(x, y, 'r', linewidth=5, label="Line Red")
plt.plot(x, z, 'b', linewidth=5, label="Line Blue")

plt.legend()
plt.show()