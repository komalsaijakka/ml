# Perceptron Classifier --- README

## 1. Overview

This file implements a basic **Perceptron binary classifier** using
NumPy. A perceptron is a simple linear classifier: it calculates a
weighted sum of the input features, adds a bias, and applies a step
function to predict a class.

The implementation is organized as a Python class named `perceptron`.

> **Important:** The uploaded code contains several naming and
> compatibility errors that prevent it from running correctly as
> written. They are identified in the final section. The explanations
> below describe the intended behavior of the code.

## 2. Library used

``` python
import numpy as np
```

NumPy is used for: - Creating and storing the weight vector. -
Generating the initial random weights. - Calculating dot products. -
Applying the prediction threshold to one or more inputs.

## 3. Class and constructor

``` python
class perceptron:
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state
```

The constructor stores the model's configuration.

  -----------------------------------------------------------------------
  Parameter                           Meaning
  ----------------------------------- -----------------------------------
  `eta`                               Learning rate. It controls the size
                                      of each weight and bias update. The
                                      default is `0.01`.

  `n_iter`                            Number of complete passes through
                                      the training dataset (epochs). The
                                      default is `50`.

  `random_state`                      Seed used to make random weight
                                      initialization reproducible.
  -----------------------------------------------------------------------

A smaller learning rate generally makes updates smaller. A larger
learning rate makes updates larger and can make training unstable.

## 4. Model parameters and attributes

After successful initialization and training, the intended attributes
are:

  -----------------------------------------------------------------------
  Attribute                           Meaning
  ----------------------------------- -----------------------------------
  `w_`                                One-dimensional NumPy array
                                      containing one learned weight per
                                      input feature.

  `b_`                                Scalar bias added to the weighted
                                      sum.

  `errors_`                           Intended list containing the number
                                      of updates/misclassifications in
                                      each epoch.
  -----------------------------------------------------------------------

The trailing underscore convention (`w_`, `b_`, `errors_`) indicates
values learned or produced during fitting.

## 5. The `fit(X, y)` method

`fit` trains the perceptron using the supplied training data.

### Input format

-   `X` is the feature matrix with shape
    `(number_of_examples, number_of_features)`.
-   `y` is the target array with one target label per example.
-   The code expects binary labels `0` and `1`, because `predict`
    produces those labels.

For example, if there are 4 examples and 2 features:

``` python
X = np.array([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 2.0],
    [1.0, 0.5]
])

y = np.array([0, 0, 1, 0])
```

### Step 1 --- Initialize the random generator

The code intends to create a reproducible random-number generator using
`random_state`.

### Step 2 --- Initialize weights

``` python
self.w_ = rgen.normal(
    loc=0.0,
    scale=0.01,
    size=X.shape[1]
)
```

This creates one small, normally distributed random weight for each
feature.

-   `loc=0.0`: mean of the normal distribution.
-   `scale=0.01`: standard deviation.
-   `size=X.shape[1]`: number of features.

The weights are small initially rather than being set to large arbitrary
values.

### Step 3 --- Initialize the bias and error history

The code sets the bias to zero and intends to create an empty list for
epoch error counts.

### Step 4 --- Iterate over epochs and examples

For every epoch, the algorithm: 1. Sets the epoch's error counter to
zero. 2. Visits each feature vector `xi` together with its target. 3.
Predicts the current class. 4. Calculates the update. 5. Updates the
weights and bias. 6. Counts whether an update occurred.

The central expression is:

``` python
update = self.eta * (target - self.predict(xi))
```

Mathematically:

\[ `\Delta `{=tex}= `\eta `{=tex}(y_i - `\hat{y}`{=tex}\_i) \]

where: - (`\eta`{=tex}) is the learning rate. - (y_i) is the true
target. - (`\hat{y}`{=tex}\_i) is the current prediction. -
(`\Delta`{=tex}) is the update amount.

For binary labels: - Correct prediction: (y_i-`\hat{y}`{=tex}\_i=0), so
no update occurs. - Target is `1`, prediction is `0`: update is
positive. - Target is `0`, prediction is `1`: update is negative.

### Step 5 --- Update weights and bias

``` python
self.w_ += update * xi
self.b_ += update
```

The update equations are:

\[ w_j `\leftarrow `{=tex}w_j +
`\eta`{=tex}(y_i-`\hat{y}`{=tex}*i)x*{ij} \]

\[ b `\leftarrow `{=tex}b + `\eta`{=tex}(y_i-`\hat{y}`{=tex}\_i) \]

Each weight is adjusted in proportion to its corresponding feature
value. The bias is adjusted by the same update amount, without
multiplying by a feature.

### Step 6 --- Count errors in the epoch

``` python
errors += int(update != 0.0)
```

An update is counted as an error. Since the update is zero when the
prediction is correct (for the expected binary targets), this counts the
number of misclassified training examples in that epoch.

The intended result is appended to `errors_`, so the list records one
count per epoch.

### Step 7 --- Return the trained object

``` python
return self
```

Returning `self` allows method chaining and makes the fitted model
available to the caller.

## 6. The `net_input(X)` method

``` python
def net_input(self, X):
    return np.dot(X, self.w_) + self.b_
```

This computes the linear combination of input features:

\[ z = Xw + b \]

For one example:

\[ z = x_1w_1+x_2w_2+`\cdots`{=tex}+x_nw_n+b \]

For a matrix of examples, NumPy calculates one net input per row.

The result is the model's raw score before the step function is applied.

## 7. The `predict(X)` method

``` python
def predict(self, X):
    return np.where(self.net_input(X) >= 0.0, 1, 0)
```

This applies a **unit-step decision rule**:

\[ `\hat{y}`{=tex} =
```{=tex}
\begin{cases}
1 & \text{if } z \geq 0\\
0 & \text{if } z < 0
\end{cases}
```
\]

The threshold is `0.0`. `np.where` supports both a single feature vector
and a batch of feature vectors.

## 8. Overall training workflow

1.  Create a `perceptron` object with a learning rate, epoch count, and
    random seed.
2.  Call `fit(X, y)` with the training features and labels.
3.  The model initializes its weights and bias.
4.  For each epoch, it predicts each training example.
5.  It updates weights and bias whenever a prediction is wrong.
6.  It records the number of updates in that epoch.
7.  Call `predict` on new examples to obtain class labels.

## 9. Important characteristics and limitations

-   The perceptron is a linear classifier. Its decision boundary is a
    line in two dimensions, a plane in three dimensions, or a hyperplane
    in higher dimensions.
-   The classic perceptron convergence guarantee applies when the
    training data is linearly separable.
-   If the data is not linearly separable, the algorithm may continue
    making mistakes and need not converge.
-   The algorithm uses a hard threshold for prediction; it does not
    output calibrated probabilities.
-   Feature scaling can be helpful when input features have very
    different numeric ranges.

## 10. Errors in the uploaded implementation

The following issues should be corrected before running the file:

  -------------------------------------------------------------------------------
  Uploaded code                   Problem                 Intended correction
  ------------------------------- ----------------------- -----------------------
  `self.random_number`            This attribute is never Use
                                  defined. The            `self.random_state`.
                                  constructor defines     
                                  `self.random_state`.    

  `self.iter`                     This attribute is never Use `self.n_iter` in
                                  defined. The            the epoch loop.
                                  constructor defines     
                                  `self.n_iter`.          

  `self.errors = []` followed by  The code initializes    Initialize
  `self.errors_.append(errors)`   `errors` but appends to `self.errors_ = []`.
                                  `errors_`.              

  `np.float(0.)`                  `np.float` was          Use `0.0` or
                                  deprecated and removed  `float(0.0)`.
                                  in NumPy 2.0.           
  -------------------------------------------------------------------------------

The corresponding corrected lines are:

``` python
rgen = np.random.RandomState(self.random_state)
self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
self.b_ = 0.0
self.errors_ = []

for _ in range(self.n_iter):
    errors = 0
    # retain the existing inner training loop
```

The rest of the inner loop can remain as written, provided
`self.errors_` is initialized as above.

## 11. Example usage

After fixing the issues:

``` python
import numpy as np

X = np.array([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 2.0],
    [1.0, 0.5]
])

y = np.array([0, 0, 1, 0])

model = perceptron(eta=0.1, n_iter=10, random_state=1)
model.fit(X, y)

predictions = model.predict(X)
print("Weights:", model.w_)
print("Bias:", model.b_)
print("Errors per epoch:", model.errors_)
print("Predictions:", predictions)
```

This is an illustrative usage example. The actual learned values depend
on the supplied data and training configuration.

## 12. Summary

This file implements the **Perceptron learning rule**. It calculates a
weighted sum plus bias, predicts with a step threshold at zero, and
changes its weights only when the current prediction differs from the
target. Its training history is intended to record the number of
mistakes in each epoch.
