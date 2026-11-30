<head>
<script>
MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']]
  }
};
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>

# Logistic Regression
Reading
* Geron, Chapter 4 (pages 142-151)
* James et. al., 4.3 Logistic Regression

Gradient Descent can also be used in Logistic Regression.

Linear Regression is a *regression* model - it can be used to predict values (continuous model).

Logistic Regression is a *classification* model - it can be used to predict categories (discrete model).
* Binomial responses, such as Yes/No
* Based on probabilities

## How Logistic Regression works
Like linear regression, there is a linear equation used in the prediction.

$$f(X) = \beta_0 + \beta_1x_1 + \beta_2x_2 + \dots = \vec{\beta}\cdot \vec{x}$$

Unlike linear regression, however, a function is applied to this linear equation. Specifically, we apply the linear equation to a __logistic function__.

$$p(X) = \frac{e^{f(X)}}{1 + e^{f(X)}}$$

$$\to \qquad p(X)(1 + e^{f(X)}) = e^{f(X)}  \qquad \to \qquad p(X) + p(X)e^{f(X)} = e^{f(X)}$$

$$\to \qquad p(X) = e^{f(X)} - p(X)e^{f(X)} \qquad \to \qquad p(X) = (1-p(X))e^{f(X)}$$

$$\to \qquad \frac{p(X)}{1-p(X)} = e^{f(X)} \qquad \to \qquad \ln\left(\frac{p(X)}{1-p(X)}\right) = f(X)$$

The left-hand side is known as the *log odds* or *logit* function.

Consider the 2D Linear Regression case.

$$\ln\left(\frac{p(X)}{1 - p(X)}\right) = \beta_0 + \beta_1 x$$

* In Linear Regression, if $x$ increases by 1, then $Y$ increases by adding $\beta_1$
* In Logistic Regression, if $X$ increases by 1, then the logit function increases by adding $\beta_1$, which means the odds are multiplied by a factor of $e^{\beta_1}$

## Making Predictions from the Logistic Regression equation

$$p(X) = \frac{e^{f(x)}}{1+e^{f(x)}} = \frac{1}{1+e^{-f(x)}}$$


Our predictions are calculated as a probability based on the sigmoid function:

$$p = \sigma (\vec{\beta} \cdot \vec{x}) = \frac{1}{1+e^{-\beta_0-\beta_1x}}$$

> Plot on Desmos
>   * $f(x) = \beta_0 + \beta_1x$
>   * $y = 1/(1+e^f(x))$
>   * See how these functions change as $a$ and $b$ change


* If $\beta_0$ varies, the position of the transition changes
* If $\beta_1$ varies, the steepness of the transition changes
    * Sigmoid reverses direction if $\beta_1<0$

## Training the Logistic Regression model
What do we use for $\beta_0$ and $\beta_1$?
* Random numbers
* Use Gradient Descent to fine-tune

For Gradient Descent, we need a loss function

## The Log-Loss Function
Our Loss Function (sometimes called a Cost Function) is based on this piecewise function for an individual prediction:
$$L(\vec{\beta}) = \begin{cases}-\log(p(X)) & \text{if }y=1 \\ -log(1-p(X)) & \text{if }y = 0\end{cases}$$

> Plot on Desmos
> ```python
> f(x) = t0 + t1*x
> p(x) = 1 / (1 + exp(-f(x)))
> y = -log(p(x))
> y = -log(1-p(x))
> ```

* If $y=1$, then $-log(p(X))$ drops to 0 as x increases
* If $y=0$, then $-log(1-p(X))$ drops to 0 as x decreases

The Loss function itself combines these relationships:

$$J(\vec{\beta}) = -\frac{1}{m}\sum \left[y_i \log(p'_i) + (1-y_i) \log(1-p'_i)\right]$$

This is the function we want to minimize. So, we update our model using Gradient Descent:

$$\vec{\beta}_{i+1} = \vec{\beta}_i - \eta\nabla J(\vec{\beta}_i)$$

Working out the partial derivatives:

$$\frac{\partial J}{\partial \beta_0} = \frac{1}{m} \sum_i \left(\sigma(\vec{\beta}\cdot\vec{x}_i) - y_i\right) \qquad \frac{\partial J}{\partial \beta_1} = \frac{1}{m} \sum_i \left(\sigma(\vec{\beta}\cdot\vec{x}_i) - y_i\right)x_i$$

> Example using Iris flower dataset in [./Code/14_LogisticRegression.ipynb](https://github.com/drolsonmi/math3280/blob/master/Notes/Code/14_LogisticRegression.ipynb)
