# ADALINE Classifier --- README

## 1. Overview

This file implements **ADALINE (ADAptive LInear NEuron)**, a simple
linear classifier using NumPy.

ADALINE calculates a linear output and learns by minimizing the **mean
squared error (MSE)** between that output and the target values. Unlike
the perceptron implementation, its weight updates are based on the
continuous linear output, not on the thresholded class prediction.

The uploaded implementation is organized as a Python class named
`adaline`.

> **Important:** The uploaded code contains errors that prevent it from
> running correctly as written. They are listed in the final section.
> The explanations below describe the intended algorithm represented by
> the code.

## 2. Library used

``` python
import numpy as np
```

NumPy provides arrays, random initialization, dot products, matrix
multiplication, and mean calculations.

## 3. Class and constructor

``` python
class adaline:
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = 50
        self.random_state = random_state
```

The constructor is intended to configure the model.

  -----------------------------------------------------------------------
  Parameter                           Meaning
  ----------------------------------- -----------------------------------
  `eta`                               Learning rate controlling the size
                                      of gradient-descent updates.

  `n_iter`                            Number of training epochs.

  `random_state`                      Seed for reproducible random weight
                                      initialization.
  -----------------------------------------------------------------------

**Code-specific observation:** Although `n_iter` is accepted as an
argument, the uploaded constructor assigns `self.n_iter = 50` instead of
storing the supplied value. Therefore, the argument currently has no
effect.

## 4. Model parameters and attributes

  -----------------------------------------------------------------------
  Attribute                           Meaning
  ----------------------------------- -----------------------------------
  `w_`                                Learned weight for each input
                                      feature.

  `b_`                                Learned scalar bias.

  `losses_`                           List intended to store the mean
                                      squared error for every epoch.
  -----------------------------------------------------------------------

The trailing underscore indicates a value learned or produced during
model fitting.

## 5. The `fit(X, y)` method

The `fit` method trains ADALINE using the feature matrix `X` and target
array `y`.

### Input format

-   `X` has shape `(number_of_examples, number_of_features)`.
-   `y` has shape `(number_of_examples,)`.
-   The prediction method maps the model output to labels `0` and `1`,
    using a threshold of `0.5`.

For example:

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

The code intends to create a random-number generator using the
configured `random_state`. The uploaded expression has a typo, discussed
in the error section.

### Step 2 --- Initialize weights

``` python
self.w_ = rgen.normal(
    loc=0.0,
    scale=0.01,
    size=X.shape[1]
)
```

One small random weight is generated for every feature.

-   `loc=0.0`: mean of the normal distribution.
-   `scale=0.01`: standard deviation.
-   `size=X.shape[1]`: number of features.

### Step 3 --- Initialize bias and loss history

The bias is intended to start at zero. `losses_` is initialized as an
empty list to store the loss calculated after each epoch.

### Step 4 --- Calculate the linear net input

``` python
net_input = self.net_input(X)
```

The net input is:

\[ z = Xw+b \]

For each training example:

\[ z_i = x\_{i1}w_1+x\_{i2}w_2+`\cdots`{=tex}+x\_{im}w_m+b \]

### Step 5 --- Apply the activation function

``` python
output = self.activation(net_input)
```

The `activation` method returns its input unchanged. Therefore, ADALINE
uses a **linear activation function** during training:

\[ `\phi`{=tex}(z)=z \]

The output is a continuous numeric value. It is not converted to a class
label at this stage.

### Step 6 --- Calculate the errors

``` python
errors = (y - output)
```

For every training example:

\[ e_i=y_i-`\phi`{=tex}(z_i) \]

Here, the error is the difference between the target and the model's
continuous output.

This is an important distinction from the perceptron: ADALINE uses the
size and direction of the output error to update its weights.

### Step 7 --- Update the weights

``` python
self.w_ += self.eta * 2.0 * X.T.dot(errors) / X.shape[0]
```

The update is based on the gradient of the mean squared error.

The loss used by the code is:

\[
L=`\frac{1}{N}`{=tex}`\sum`{=tex}\_{i=1}\^{N}(y_i-`\hat{y}`{=tex}\_i)\^2
\]

where (N) is the number of training examples and (`\hat{y}`{=tex}\_i) is
the linear output.

The weight update can be written as:

\[ w
`\leftarrow `{=tex}w+`\eta`{=tex}`\frac{2}{N}`{=tex}X\^T(y-`\hat{y}`{=tex})
\]

Explanation of the terms:

-   `X.T`: transpose of the feature matrix.
-   `X.T.dot(errors)`: combines each feature's values with the
    corresponding errors.
-   `2.0`: comes from differentiating the squared error.
-   `X.shape[0]`: number of training examples, used to calculate the
    mean gradient.
-   `eta`: learning rate.

The `+=` sign is used because `errors` is defined as target minus
output. This is equivalent to moving in the negative direction of the
loss gradient.

### Step 8 --- Update the bias

``` python
self.b_ += self.eta * 2.0 * errors.mean()
```

The bias update is:

\[ b
`\leftarrow `{=tex}b+`\eta`{=tex}`\frac{2}{N}`{=tex}`\sum`{=tex}\_{i=1}\^{N}e_i
\]

The bias is adjusted using the mean error across the training examples.

### Step 9 --- Calculate and store the loss

``` python
loss = (errors**2).mean()
self.losses_.append(loss)
```

This calculates:

\[ L=`\frac{1}{N}`{=tex}`\sum`{=tex}\_{i=1}^{N}e_i^2 \]

The resulting scalar is appended to `losses_`. After training, this list
should contain one loss value per epoch.

A decreasing loss generally indicates that the model is reducing its
training error. It is not, by itself, proof of good performance on
unseen data.

### Step 10 --- Return the trained object

``` python
return self
```

This returns the fitted model object.

## 6. The `net_input(X)` method

``` python
def net_input(self, X):
    return np.dot(X, self.w_) + self.b_
```

This calculates the weighted sum of the input features plus the bias:

\[ z=Xw+b \]

It produces the raw linear output for each input example.

## 7. The `activation(X)` method

``` python
def activation(self, X):
    return X
```

This is the identity (linear) activation function:

\[ `\phi`{=tex}(z)=z \]

It does not change the input. This lets the training procedure compare
continuous model outputs directly with the target values when
calculating the squared error.

## 8. The `predict(X)` method

``` python
def predict(self, X):
    return np.where(
        self.activation(self.net_input(X)) >= 0.5,
        1,
        0
    )
```

Prediction applies a threshold to the linear output:

\[ `\hat{y}`{=tex}\_{class} =
```{=tex}
\begin{cases}
1 & \text{if } \phi(z)\geq 0.5\\
0 & \text{if } \phi(z)<0.5
\end{cases}
```
\]

The threshold in this file is **0.5**. This is the classification step;
it is not used to calculate the training errors inside `fit`.

## 9. Overall training workflow

1.  Create an `adaline` object.
2.  Pass the training data to `fit(X, y)`.
3.  Initialize small random weights and a zero bias.
4.  Calculate the linear output for all training examples.
5.  Calculate target-minus-output errors.
6.  Update weights and bias using the MSE gradient.
7.  Calculate and record the epoch's mean squared error.
8.  Repeat for the configured number of epochs.
9.  Use `predict` to convert linear outputs into class labels.

## 10. Important characteristics and limitations

-   ADALINE learns from a continuous linear output.
-   Its training objective in this implementation is mean squared error.
-   The code updates weights using the whole training dataset in each
    epoch. This is **batch gradient descent**.
-   The prediction method converts the continuous output to a binary
    class using a threshold of `0.5`.
-   The learning rate affects whether training converges smoothly,
    slowly, or unstably.
-   Feature scaling can be important because large feature values can
    produce large gradients.
-   The loss recorded in `losses_` is training MSE, not classification
    accuracy.

## 11. Errors in the uploaded implementation

  --------------------------------------------------------------------------------------------------------------------
  Uploaded code                                  Problem                 Intended correction
  ---------------------------------------------- ----------------------- ---------------------------------------------
  `self.n_iter = 50`                             Ignores the `n_iter`    Use `self.n_iter = n_iter`.
                                                 argument supplied by    
                                                 the caller.             

  `self.random.RandomState(self.random_state)`   `self.random` is not    Use
                                                 defined. `RandomState`  `np.random.RandomState(self.random_state)`.
                                                 belongs to NumPy's      
                                                 random module.          

  `np.float(0.)`                                 `np.float` was          Use `0.0` or `float(0.0)`.
                                                 deprecated and removed  
                                                 in NumPy 2.0.           
  --------------------------------------------------------------------------------------------------------------------

The corresponding corrected constructor and initialization lines are:

``` python
def __init__(self, eta=0.01, n_iter=50, random_state=1):
    self.eta = eta
    self.n_iter = n_iter
    self.random_state = random_state
```

``` python
rgen = np.random.RandomState(self.random_state)
self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
self.b_ = 0.0
self.losses_ = []
```

The rest of the training loop can remain as uploaded.

## 12. Example usage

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

model = adaline(eta=0.01, n_iter=20, random_state=1)
model.fit(X, y)

predictions = model.predict(X)
print("Weights:", model.w_)
print("Bias:", model.b_)
print("Loss per epoch:", model.losses_)
print("Predictions:", predictions)
```

This is an illustrative example. The actual weights, bias, losses, and
predictions depend on the data and training configuration.

## 13. Summary

This file implements ADALINE with a linear activation function and batch
gradient-descent updates. During training it calculates continuous
outputs, computes target-minus-output errors, updates weights and bias
to reduce mean squared error, and records the loss for each epoch. Only
the `predict` method applies the `0.5` threshold to produce class
labels.
