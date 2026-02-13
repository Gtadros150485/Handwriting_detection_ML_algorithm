#how to predict number using ML techniques
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression



digits = load_digits()

X_train, X_test, y_train, y_test = train_test_split(digits.data,
                                                    digits.target,
                                                    test_size=0.2,
                                                    random_state=42)
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

print("Accuracy:" , model.score(X_test, y_test))
index = np.random.randint(0, len(X_test))
sample = X_test[index]
true_label = y_test[index]

prediction = model.predict([sample])[0]

print("true label", true_label)
print("predicted label", prediction)

plt.imshow(sample.reshape(8, 8), cmap='gray')
plt.show()

