<head>
<title>Exam 3 Review</title>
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

# Exam 3 (Final Exam) Review
__Math 3280 - Data Mining__ : Snow College : Dr. Michael E. Olson

The final exam covers the material after Exam 2: Singular Value Decomposition through Logistic Regression.

__Exam format__: There will be a variety of questions, such as multiple choice, short answer, and full calculations. Following is the value of each question unless otherwise indicated in the exam (show your work for partial credit):

* Multiple Choice: 2 points each
* Short Answer: 3 points each
* Full Calculation: 4 points each

You will have 2 hours to complete the exam. You are allowed to bring the following to the exam:

* a scientific calculator
* a pencil
* a 3x5 notecard

### Course outcome labels
Points tagged with a label below support that course learning outcome. Make sure you can do what each tagged point describes.

| Label | Students will be able to... |
| --- | --- |
| `#Outcome1` | discuss issues involved with large datasets and solutions to handling and processing large datasets |
| `#Outcome2` | use a variety of techniques to find similarities between large datasets |
| `#Outcome3` | explain the differences between types of machine learning models |
| `#Outcome4` | use a number of mathematical processes and models to predict the behavior of large datasets |
| `#Outcome5` | use evaluation methods to determine the accuracy of models |

-----

## 1. Singular Value Decomposition
Any $n\times m$ matrix $X$ can be decomposed as `#Outcome4`
$$X = U\Sigma V^T$$

| Matrix | Size | Properties |
| --- | --- | --- |
| $U$ | $n\times n$ | orthonormal and unitary: $U^TU = UU^T = \mathbb{I}$, so $U^{-1} = U^T$ |
| $\Sigma$ | $n\times m$ | diagonal, non-negative, ordered $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_m$ (the __singular values__); rows $m+1$ to $n$ are zeros |
| $V$ | $m\times m$ | orthonormal and unitary: $V^TV = VV^T = \mathbb{I}$ |

* __SVDs are guaranteed to exist__, so we can use them when other methods fail. `#Outcome4`
* __Orthogonal:__ all basis vectors are perpendicular. __Orthonormal:__ orthogonal, and each has length 1.
* __Unitary transformations__ only rotate the space; they keep lengths and angles ($\left<x,y\right> = \left<Ux,Uy\right>$), like a constellation moving across the sky.
* __Geometric picture:__ $X$ maps a sphere onto an ellipsoid. The singular values are the lengths of its axes; $U$ gives its orientation.

### Economy SVD 
`#Outcome1`

When $n > m$, columns $u_{m+1}, \dots, u_n$ of $U$ are only ever multiplied by the zero rows of $\Sigma$, so they don't contribute. Drop them:

$$X = \hat{U}\hat{\Sigma}V^T \qquad \hat{U}: n\times m \qquad \hat{\Sigma}: m\times m \qquad V: m\times m$$

* __Why no information is lost:__ the removed columns were multiplied by zeros, so the product is exactly the same $X$, with much less storage.
* $\hat{U}^T\hat{U} = \mathbb{I}$, but $\hat{U}\hat{U}^T \ne \mathbb{I}$ (since $\hat{U}$ is no longer square).

### Rank-$r$ approximation 
`#Outcome1` `#Outcome4`

$$X = \sigma_1 u_1 v_1^T + \sigma_2 u_2 v_2^T + \dots + \sigma_m u_m v_m^T$$

* Each $u_iv_i^T$ is an outer product (an $n\times m$ matrix). Since $\sigma_1$ is largest, the first terms carry the most information.
* Keep only the first $r$ terms (first $r$ columns of $U$, upper-left $r\times r$ of $\Sigma$, first $r$ rows of $V^T$): $X \approx \tilde{U}\tilde{\Sigma}\tilde{V}^T$. $r$ is the __rank__.
* __Eckart–Young Theorem (1936):__ the truncated SVD is the best rank-$r$ approximation of $X$, measured by the __Frobenius norm__ $\lVert A\rVert_F = \sqrt{\sum_{i,j} A_{ij}^2}$.

### Correlation matrices: where $U$ and $V$ come from 
`#Outcome4`

* $X^TX V = V\hat{\Sigma}^2$: $V$ holds the eigenvectors of the column-wise correlation matrix $X^TX$
* $XX^T\hat{U} = \hat{U}\hat{\Sigma}^2$: $\hat{U}$ holds the eigenvectors of the row-wise correlation matrix $XX^T$
* The singular values are the __square roots of the eigenvalues__ of these matrices
* Each entry of $X^TX$ is an inner product $x_i^Tx_j$: large means the two columns are highly correlated

### Big data notes 
`#Outcome1`

* __Method of snapshots:__ when $X$ is too large for memory, build $X^TX$ one inner product at a time, get $V$ from it, then $\hat{U} = XV\hat{\Sigma}^{-1}$.
* __Complex transpose__ $X^*$: transpose, then take the complex conjugate of each entry ($X = U\Sigma V^*$). For real data it is just $X^T$.

## 2. Image Compression
An image is a matrix of pixel values, so a rank-$r$ SVD can store it with far fewer numbers. `#Outcome1` `#Outcome4`
1. Convert the image to __grayscale__, so each pixel is one value from 0 to 255 (color images have three layers).
2. Take the SVD of the pixel matrix.
3. Plot the singular values and their __cumulative sum__. The first singular values drop quickly; that's where most of the information is.
4. Keep the first $r$ terms. In class, about 700 of 3000+ singular values restored over 95% of the image.

__Storage__ for a rank-$r$ approximation of an $n\times m$ image ($r$ columns of $U$, $r$ singular values, $r$ rows of $V^T$): `#Outcome1`

$$r(n + m + 1) \quad\text{numbers, instead of}\quad nm$$

* Small $r$ (5, 20): blurry image, little storage. Large $r$: sharp image, less savings. Choose the smallest $r$ that captures enough of the cumulative sum (e.g., 95%).
* The same idea (UV-decomposition) improved Netflix's recommendations by 7%.

## 3. Review of ML Model Types and Evaluation Techniques
### The machine learning process
1. Obtain the data
2. Preprocessing (cleaning and wrangling)
3. Exploratory data analysis (EDA)
4. Model the data
5. Evaluate the model `#Outcome5`

### Types of ML models 
`#Outcome3`

Three ways to categorize every model: supervision, online vs. batch learning, and instance-based vs. model-based. This semester we focused on __supervision__: does the training data have labels?

| Supervision | Training data | Output | Task | Example algorithms |
| --- | --- | --- | --- | --- |
| Supervised | labeled (input-output pairs) | discrete | __classification__ | k-NN, SVMs, decision trees, random forests, logistic regression, neural networks |
| Supervised | labeled | continuous | __regression__ | linear and multi-linear regression, Gaussian processes |
| Unsupervised | unlabeled | discrete | __clustering__ | K-Means, DBSCAN, hierarchical cluster analysis |
| Unsupervised | unlabeled | continuous | __dimensionality reduction__ (embedding) | PCA, autoencoders, diffusion maps |
| Semi-supervised | partly labeled | | generative models, reinforcement learning | GANs |

* Unsupervised learning also includes anomaly detection and association rule learning (frequent itemsets). `#Outcome3`
* Logistic regression has "regression" in its name, but it is a __classification__ model. `#Outcome3`
* Grouping customers by purchasing behavior with no labels is __clustering__ (unsupervised). `#Outcome3`

### Evaluating regression models 
`#Outcome5`

$y$ = true value, $y'$ = predicted value.

| Metric | Formula | Notes |
| --- | --- | --- |
| MAE | $\frac{1}{n}\sum\lvert y'-y\rvert$ | average size of the error, in the data's units |
| SSE | $\sum(y'-y)^2$ | squaring shrinks small errors and amplifies large ones; grows with sample size |
| MSE | $\frac{1}{n}\sum(y'-y)^2$ | removes the sample-size dependence; squared units |
| RMSE | $\sqrt{\frac{1}{n}\sum(y'-y)^2}$ | back in the data's units; the most common measure |
| RMSLE | $\sqrt{\frac{1}{n}\sum\left[\ln(y'+1) - \ln(y+1)\right]^2}$ | errors on a log scale |

__Is the error good?__ There is no fixed cutoff; compare it to a baseline: `#Outcome5`
* __RMSE / mean__ of the true values gives a percent error. RMSE = 153 is bad if the mean is 12 but good if the mean is 7,425.
* __RMSE vs. MAE:__ if RMSE is much larger than MAE, there are large errors or outliers.
* The error on test data should be similar to the error on training data.
* Check that the error is reasonable for the units.

### Evaluating classification models 
`#Outcome5`

Start from the __confusion matrix__ (rows = actual class, columns = predicted class). For one class:
* __TP:__ the diagonal cell
* __FP:__ the rest of that class's __column__ (predicted in the class, actually not)
* __FN:__ the rest of that class's __row__ (actually in the class, predicted otherwise)

| Metric | Formula | Meaning |
| --- | --- | --- |
| Accuracy | $\frac{\text{\# correct}}{\text{total}}$ (diagonal ÷ all) | fraction of all predictions that were right |
| Precision | $\frac{TP}{TP+FP}$ | of everything predicted as this class, how much was right? (down a column) |
| Recall | $\frac{TP}{TP+FN}$ | of everything actually in this class, how much did we find? (across a row) |
| F1-score | $\frac{2\cdot precision\cdot recall}{precision+recall}$ | harmonic mean; gives more weight to the lower value |

* Accuracy alone can mislead: with 95 cat images out of 100, guessing "cat" every time gives 95% accuracy and a useless model. `#Outcome5`

### Overfitting vs. underfitting 
`#Outcome5`

* __Underfitting:__ the model is too simple; error is high on both training and test data.
* __Overfitting:__ the model is so complex it is tailored to the training data (training error can reach 0), so the error on new data rises.
* Choose the complexity where the error on new (test) data is lowest.

## 4. Multi-linear Regression
Linear regression finds the parameters $\Theta$ that best fit the data, written as $X\Theta = Y$: `#Outcome4`

$$\begin{bmatrix}1 & x_{11} & x_{12} & \dots & x_{1m} \\ 1 & x_{21} & x_{22} & \dots & x_{2m} \\ \vdots & \vdots & \vdots & & \vdots \\ 1 & x_{n1} & x_{n2} & \dots & x_{nm}\end{bmatrix}\begin{bmatrix}\theta_0 \\ \theta_1 \\ \vdots \\ \theta_m\end{bmatrix} = \begin{bmatrix}y_1 \\ y_2 \\ \vdots \\ y_n\end{bmatrix}$$

* $\theta_0$ is the __bias__ (y-intercept); $\theta_1,\dots,\theta_m$ are the __parameters__ (slopes), one per variable
* Each row is one observation (e.g., a heart patient); each column is one variable (age, weight, diet, ...)
* Two-variable shortcut: $\theta_1 = r\frac{s_y}{s_x}$ and $\theta_0 = \bar{y} - \theta_1\bar{x}$

### Shapes of matrices 
`#Outcome4`

We could solve $\Theta = X^{-1}Y$ only if $X$ is square and invertible. Real data is almost never square, and a square $X$ would only fit as many points as it has columns.

| Shape of $A$ in $A\vec{x} = \vec{b}$ | Rows vs. columns | Usual number of solutions |
| --- | --- | --- |
| square | $n = m$ | one (if invertible) |
| __underdetermined__ | fewer rows than columns (wide) | infinitely many |
| __overdetermined__ | more rows than columns (tall) | none |

* One solution iff $\vec{b}\in col(A)$ and $\dim(\ker(A)) = 0$; infinitely many if $\vec{b}\in col(A)$ and $\dim(\ker(A)) \ne 0$; none if $\vec{b}\notin col(A)$.

### The Moore–Penrose pseudo-inverse 
`#Outcome4`

$$A = \hat{U}\hat{\Sigma}V^T \quad\Rightarrow\quad \tilde{x} = A^\dagger\vec{b} = V\hat{\Sigma}^{-1}\hat{U}^T\vec{b}$$

* Why it always works: the SVD always exists, $U$ and $V$ are unitary (inverse = transpose), and $\hat{\Sigma}$ is diagonal (inverse = $1/\sigma_i$ on the diagonal).
* __Overdetermined:__ $\tilde{x}$ is the __least-squares solution__, minimizing $\lVert A\tilde{x} - \vec{b}\rVert_2$.
* __Underdetermined:__ $\tilde{x}$ is the __minimum-norm solution__, the one with the smallest $\lVert\tilde{x}\rVert_2$.
* $A\tilde{x} = \hat{U}\hat{U}^T\vec{b}$: the projection of $\vec{b}$ onto the column space of $A$.
* For regression: $\Theta = X^\dagger Y$.

### Loss-function view (normal equations) 
`#Outcome4`

Minimize $E = \sum(\theta_0 + \theta_1x - y)^2$ by setting each partial derivative to 0:

$$\begin{bmatrix}n & \sum x \\ \sum x & \sum x^2\end{bmatrix}\begin{bmatrix}\theta_0 \\ \theta_1\end{bmatrix} = \begin{bmatrix}\sum y \\ \sum xy\end{bmatrix}$$

Each extra variable adds a row and a column ($\sum x_1x_2$, $\sum x_2y$, ...). For nonlinear models these derivatives get messy, which is why we use gradient descent.

## 5. Principal Component Analysis
PCA is the statistical interpretation of the SVD: it builds a coordinate system from the data, ordered by how much variance each direction captures. It is an __unsupervised dimensionality-reduction__ model. `#Outcome3` `#Outcome4`

Each row of $X$ is one experiment (observation).
1. __Mean row:__ $\bar{x} = \frac{1}{n}\sum_j x_j$; $\bar{X}$ is a matrix whose rows are all $\bar{x}$
2. __Subtract the mean__ (center the data): $B = X - \bar{X}$
3. __Covariance matrix:__ $C = \frac{1}{n-1}B^TB$ (variances on the diagonal, covariances off it)
4. __Eigenvectors and eigenvalues of $C$:__ $CV = VD$. $V$ = the __loadings__ (directions); the eigenvalues in $D$ = the variance along each direction
5. __Principal components:__ $T = BV = U\Sigma$ (using the SVD $B = U\Sigma V^T$)

* Eigenvalues and singular values: $\lambda = \sigma^2$ `#Outcome4`
* __Variance captured__ by the first $r$ components: `#Outcome1` `#Outcome5`

$$\frac{\sum_{k=1}^r \lambda_k}{\sum_{k=1}^n \lambda_k}$$

* Pick the smallest $r$ that captures a target amount (e.g., 95%). The components can then feed a regression with far fewer variables (as with the diabetes dataset in class). `#Outcome1`

## 6. Gradient Descent
Gradient descent minimizes a loss function by taking many small steps downhill. Like a boulder rolling down a mountain: the gradient points uphill (steepest ascent), so we step the opposite way. `#Outcome4`

$$x_{i+1} = x_i - \eta\nabla L(x_i)$$

| Symbol | Meaning | Role |
| --- | --- | --- |
| $x_i$ | current parameter values (e.g., $\theta_0, \theta_1$) | where we are now |
| $L(x)$ | loss function (e.g., MSE, log-loss) | what we want to minimize |
| $\nabla L(x)$ | gradient: the vector of partial derivatives | direction of steepest *increase* in the loss |
| $\eta$ | learning rate (sometimes $\delta$) | size of each step |
| $-\eta\nabla L(x)$ | the step | a small move downhill |
| $x_{i+1}$ | updated parameters | starting point for the next iteration |

* Gradient: $\nabla f = \frac{\partial f}{\partial x}\hat{x} + \frac{\partial f}{\partial y}\hat{y}$. Example: $f(x,y) = \frac{x^2}{3} + x^4 + \frac{y^2}{5}$ gives $\nabla f = \left(\frac{2}{3}x + 4x^3\right)\hat{x} + \frac{2}{5}y\,\hat{y}$.
* __Why use it instead of solving directly?__ Setting derivatives to 0 works for linear regression, but for nonlinear models (polynomials, exponentials, logistic regression) the equations are messy or impossible to solve. Gradient descent only needs the gradient, scales to many parameters and large datasets, and moves all parameters together in small steps so it doesn't overshoot. `#Outcome1` `#Outcome4`

### Learning rate 
`#Outcome4`

* __Too small:__ converges, but very slowly
* __Too large:__ overshoots the minimum and may fail to converge (diverge)
* __Plateau:__ the gradient is near 0 on a flat region, so progress stalls
* __Local minimum:__ it can get stuck in a local minimum instead of the global one. Convex losses like MSE have only one minimum.

### Stochastic gradient descent (SGD) 
`#Outcome1`

* Compute the gradient on a randomly selected fraction of the data each step: faster calculations, but a noisier path.
* The noise can knock it out of a local minimum, but not usually out of the global minimum.

### When to stop 
`#Outcome5`

* When $\frac{\partial L}{\partial\theta_k}$ is below a threshold (e.g., 0.05) for every $\theta_k$, or
* when the MSE or MAE of the partial derivatives stops shrinking.

## 7. Logistic Regression
Logistic regression is a __classification__ model: it predicts the __probability__ that an input belongs to a class (yes/no). It applies the sigmoid (logistic) function to a linear equation. `#Outcome3` `#Outcome4`

$$z = \beta_0 + \beta_1x_1 + \dots + \beta_nx_n \qquad\qquad p(x) = \sigma(z) = \frac{1}{1+e^{-z}} = \frac{e^z}{1+e^z}$$

* The output is always between 0 and 1. Predict class 1 when $p \ge 0.5$, which happens when $z \ge 0$.
* $\beta_0$ shifts where the S-curve transitions; $\beta_1$ sets its steepness. If $\beta_1 < 0$, the curve reverses.

### Log-odds (logit) `#Outcome4`

$$\ln\left(\frac{p}{1-p}\right) = \beta_0 + \beta_1x$$

* Linear regression: increasing $x$ by 1 __adds__ $\beta_1$ to $y$.
* Logistic regression: increasing $x$ by 1 adds $\beta_1$ to the log-odds, so the __odds are multiplied by $e^{\beta_1}$__.

### Training with log-loss and gradient descent `#Outcome4` `#Outcome5`
For one prediction, the loss is $-\log(p)$ if $y = 1$ and $-\log(1-p)$ if $y = 0$: a confident wrong answer gets a large loss. Over $m$ data points:

$$J(\vec{\beta}) = -\frac{1}{m}\sum_i\left[y_i\log(\hat{p}_i) + (1-y_i)\log(1-\hat{p}_i)\right]$$

Start with random $\beta$'s and update with $\vec{\beta}_{i+1} = \vec{\beta}_i - \eta\nabla J(\vec{\beta}_i)$:

$$\frac{\partial J}{\partial\beta_0} = \frac{1}{m}\sum_i(\hat{p}_i - y_i) \qquad\qquad \frac{\partial J}{\partial\beta_1} = \frac{1}{m}\sum_i(\hat{p}_i - y_i)x_i$$

Evaluate the trained model with a confusion matrix: accuracy, precision, recall and F1. `#Outcome5`

-----

## Practice Problems
### Multiple choice (2 pts each)
1. A data matrix $X$ has 200 rows and 5 columns. In $X\Theta = Y$, $X$ is:
   a. underdetermined  b. overdetermined  c. square  d. unitary
2. Which task is best suited to an unsupervised model?
   a. Predicting tomorrow's temperature from past data  b. Labeling emails as spam using tagged examples  c. Reducing 50 correlated sensor readings to a few components  d. Predicting a disease from labeled patient records
3. In the SVD $X = U\Sigma V^T$, the singular values in $\Sigma$ are:
   a. always negative  b. ordered from largest to smallest  c. the eigenvectors of $X^TX$  d. random
4. In logistic regression, if $\beta_1 = 0.8$, increasing $x$ by 1:
   a. adds 0.8 to the probability  b. multiplies the probability by 0.8  c. multiplies the odds by $e^{0.8}$  d. adds $e^{0.8}$ to the odds
5. In PCA, the eigenvalues of the covariance matrix represent:
   a. the mean of each variable  b. the variance captured by each principal component  c. the labels of the data  d. the learning rate
6. If the learning rate in gradient descent is set too high, the most likely outcome is that the algorithm:
   a. converges faster with no issues  b. overshoots the minimum and may fail to converge  c. becomes slower but still converges  d. finds the global minimum immediately

### Short answer (3 pts each)
7. Explain why the economy SVD stores less data than the full SVD without losing any information.
8. Your model's RMSE is noticeably larger than its MAE. What does that tell you?
9. Why do we subtract the mean before computing the covariance matrix in PCA?
10. Why can the Moore–Penrose pseudo-inverse solve $X\Theta = Y$ when $X^{-1}$ does not exist?
11. Classify each as supervised or unsupervised, and as classification, regression, clustering or dimensionality reduction: (a) predicting house sale prices from past labeled sales; (b) grouping news articles into topics with no labels; (c) flagging fraudulent transactions using labeled history; (d) reducing 100 sensor features to 5.

### Full calculation (4 pts each unless noted)
12. (10 pts) A classification model gives this confusion matrix. Find the accuracy, then the precision, recall and F1-score for __Dog__.

    | Actual \ Predicted | Cat | Dog | Bird |
    | --- | :---: | :---: | :---: |
    | Cat | 40 | 5 | 5 |
    | Dog | 6 | 36 | 3 |
    | Bird | 2 | 6 | 27 |

13. True values are 20, 25, 30, 35 and the predictions are 22, 24, 33, 34. Find the MAE and RMSE, then use the mean of the true values to judge whether the RMSE indicates a good model.
14. A disease screening test on 1,000 people gives TP = 30, FN = 20, FP = 10, TN = 940. Find the accuracy, precision, recall and F1. Why is accuracy misleading here, and which metric matters most for a screening test?
15. Fit $y = \theta_0 + \theta_1x$ to the points (1, 2), (2, 3), (3, 5), (4, 6) using the normal equations.
16. A grayscale image is $1000\times 800$ pixels. How many numbers are needed to store its rank-50 SVD approximation, and what percent of the original storage is that?
17. The singular values of a centered dataset are 6, 4, 2 and 1. What percent of the variance do the first two principal components capture?
18. Find the covariance matrix $C$ for the data points (1, 2), (3, 4), (5, 6). What can you say about the principal components?
19. Use gradient descent on $L(x) = 3(x+4)^2$ starting at $x_0 = 0$.
    a. Do two steps with $\eta = 0.1$.
    b. Do two steps with $\eta = 0.5$ and describe what happens.
20. A logistic regression model has $\beta_0 = -4$ and $\beta_1 = 0.8$.
    a. Find $p$ for $x = 6$.
    b. At what $x$ does the model switch from predicting 0 to predicting 1?
    c. If the true label at $x = 6$ is $y = 1$, what is the log-loss for that point (use $\ln$)?

### Answers
1. b. More rows (observations) than columns (variables).
2. c. Dimensionality reduction (PCA) needs no labels.
3. b. $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.
4. c. The log-odds increase by 0.8, so the odds are multiplied by $e^{0.8} \approx 2.23$.
5. b
6. b
7. When $n > m$, $\Sigma$ has only $m$ nonzero rows, so columns $m+1$ to $n$ of $U$ are multiplied only by zeros. Dropping them (and the zero rows of $\Sigma$) gives $\hat{U}$ ($n\times m$) and $\hat{\Sigma}$ ($m\times m$), whose product is exactly the same $X$.
8. Squaring amplifies large errors, so RMSE well above MAE means the model has some large errors or outliers.
9. Centering gives every variable a mean of 0, so $B^TB/(n-1)$ measures variance and covariance about the mean. The principal directions then describe the spread of the data, not its location.
10. Every matrix has an SVD. $U$ and $V$ are unitary (inverse = transpose) and $\hat{\Sigma}$ is diagonal (inverse = $1/\sigma_i$), so $X^\dagger = V\hat{\Sigma}^{-1}\hat{U}^T$ always exists. For a tall $X$ it gives the least-squares fit; for a wide $X$, the minimum-norm solution.
11. (a) supervised regression; (b) unsupervised clustering; (c) supervised classification; (d) unsupervised dimensionality reduction.
12. Accuracy = (40 + 36 + 27)/130 = 103/130 ≈ 0.792. Dog: TP = 36, FP = 5 + 6 = 11, FN = 6 + 3 = 9. Precision = 36/47 ≈ 0.766; recall = 36/45 = 0.800; F1 = 2(0.766)(0.800)/(0.766 + 0.800) ≈ 0.783.
13. Errors: 2, −1, 3, −1. MAE = 7/4 = 1.75. MSE = (4 + 1 + 9 + 1)/4 = 3.75, so RMSE ≈ 1.94. The mean is 27.5, so RMSE/mean ≈ 7.0%: a fairly good fit. RMSE is a little above MAE because of the error of 3.
14. Accuracy = 970/1000 = 0.97; precision = 30/40 = 0.75; recall = 30/50 = 0.60; F1 = 2(0.75)(0.60)/1.35 ≈ 0.667. Accuracy looks great only because most people are healthy; the test misses 40% of the sick people. For screening, recall matters most, because a missed case (false negative) is costly.
15. $n = 4$, $\sum x = 10$, $\sum x^2 = 30$, $\sum y = 16$, $\sum xy = 47$. Solve $\begin{bmatrix}4 & 10 \\ 10 & 30\end{bmatrix}\begin{bmatrix}\theta_0 \\ \theta_1\end{bmatrix} = \begin{bmatrix}16 \\ 47\end{bmatrix}$: determinant = 20, $\theta_0 = (16\cdot 30 - 10\cdot 47)/20 = 0.5$, $\theta_1 = (4\cdot 47 - 10\cdot 16)/20 = 1.4$. So $y = 0.5 + 1.4x$.
16. $50(1000 + 800 + 1) = 90{,}050$ numbers vs. 800,000, about 11.3% of the original.
17. $\lambda = \sigma^2$: 36, 16, 4, 1 (total 57). The first two capture 52/57 ≈ 91.2%.
18. Mean row (3, 4). $B$ has rows (−2, −2), (0, 0), (2, 2). $C = B^TB/2 = \begin{bmatrix}4 & 4 \\ 4 & 4\end{bmatrix}$. Eigenvalues 8 and 0: the first component, in the direction $(1,1)/\sqrt{2}$, captures 100% of the variance (the points lie on a line).
19. $\nabla L = 6(x+4)$.
    a. $x_1 = 0 - 0.1(24) = -2.4$; $x_2 = -2.4 - 0.1(9.6) = -3.36$, moving toward the minimum at $x = -4$.
    b. $x_1 = 0 - 0.5(24) = -12$; $x_2 = -12 - 0.5(-48) = 12$. It overshoots and lands farther away each step: it diverges.
20. a. $z = -4 + 0.8(6) = 0.8$; $p = 1/(1+e^{-0.8}) \approx 0.690$.
    b. $p = 0.5$ when $z = 0$: $x = 4/0.8 = 5$.
    c. $-\ln(0.690) \approx 0.371$.