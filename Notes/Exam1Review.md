<head>
<title>Exam 1 Review</title>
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

# Exam 1 Review
__Math 3280 - Data Mining__ : Snow College : Dr. Michael E. Olson

Exam 1 covers the course from the Introduction through Hash Functions.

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

## 1. Introduction
* __Data mining__ is the process of getting useful information (patterns and relationships) from data. `#Outcome1`
  * Originally "data dredging," then "big data," now extracting information to build models (machine learning)
  * This semester focuses on __big data__: handling and managing large amounts of data
* Ways to get information from large amounts of data: `#Outcome1`
  * Statistical modeling (MATH 3080)
  * Machine learning (MATH 3480)
  * Summarization, such as Google's PageRank (MATH 3280)
  * Feature extraction, such as frequent itemsets and recommendation systems (MATH 3280)

## 2. Cluster Computing
* __Big data__ is data so large or complex that one computer (and traditional tools) can't store or process it in a reasonable time. `#Outcome1`
* __Parallel processing:__ many processors work on parts of a problem at the same time. `#Outcome1`
* __Cluster computing__ divides the workload, and the storage, among many computers. `#Outcome1`
  * __Node:__ one processor and its storage
  * __Rack:__ holds 8–64 nodes connected by a local network (gigabit ethernet)
  * __Cluster:__ several racks connected by another network or switch
  * The software that manages the data is a __distributed file system (DFS)__

### Hardware failure
`#Outcome1`

* A node lasts about 3 years (about 1,000 days)
  * 1,000 nodes → about 1 failure per day
  * 1,000,000 nodes → about 1,000 failures per day
* Two requirements so failures don't disrupt the work:
  1. Files must be stored __redundantly__ (multiple copies)
  2. Computations must be divided into __smaller tasks__, so only a failed task restarts, not the whole program

### Distributed File System (DFS) 
`#Outcome1`

1. Files are divided into __chunks__ (typically 64 MB)
2. Each chunk is __replicated__ on different nodes, ideally on __different racks__, so one rack failure doesn't lose every copy
3. A __master node__ (name node) tracks where every chunk is; the master is also replicated

* If one node fails, the data can still be read because __copies are stored on other machines__.
* A DFS is best when files are __huge__ (terabytes) and __rarely updated__. Small files don't need distributing, and frequent updates (like daily price changes) make the system complicated.

## 3. Cluster Computing and SQL
### MapReduce 
`#Outcome1`

MapReduce is the style of computing used with a DFS. Implementations: Google File System (the original), Hadoop (HDFS, open source), Spark, Colossus.

Word-count example:
1. __Map tasks__ read chunks and create __key-value pairs__: $\left<w_1, 1\right>, \left<w_2, 1\right>, \dots$
2. The __master controller__ sorts and __groups__ the pairs by key: $\left<w_1, [v_1, v_2, \dots]\right>$
3. __Reduce tasks__ take one key at a time and __aggregate__ (combine) its values, such as summing the counts
   * A __combiner__ is a reduce function that is associative and commutative

The master controller:
* assigns each worker node either a Map task or a Reduce task, never both
* tracks the status of workers and assigns new tasks when they finish

Failures: best case, only one Map or Reduce task restarts. Worst case, the node running the master fails and the whole job restarts.

### Matrix-vector multiplication with MapReduce 
`#Outcome1`

To compute $M\vec{v} = \vec{x}$ when $M$ is too large for one node:
* __Map:__ create $\left<i, m_{ij}, v_j\right>$ with the row number $i$ as the key
* __Group__ by $i$
* __Reduce:__ $x_i = \sum_j m_{ij}v_j$

$$\begin{bmatrix} 2 & 8 & 14 \\ 4 & 10 & 16 \\ 6 & 12 & 18 \end{bmatrix}\begin{bmatrix} 7 \\ 5 \\ 3 \end{bmatrix}: \quad \left<0,[14,40,42]\right> \to \left<0, 96\right> \qquad \left<1,[28,50,48]\right> \to \left<1, 126\right> \qquad \left<2,[42,60,54]\right> \to \left<2, 156\right>$$

If $\vec{v}$ is too large for memory, split $\vec{v}$ and the matching columns of $M$ into stripes as well.

### SQL 
`#Outcome1`

* SQL (Structured Query Language) is the traditional language for databases: faster and more powerful than Python for queries.
* You can run SQL commands from inside Python.

## 4. Spark
Spark is a __workflow system__ that extends MapReduce with: `#Outcome1`
1. a more efficient way of coping with failures,
2. a more efficient way of grouping tasks, and
3. programming features such as loops and function libraries.

* Spark's data abstraction is the __Resilient Distributed Dataset (RDD)__ `#Outcome1`
  * *Distributed*: split into partitions and sent to different workers
  * *Resilient*: can be recovered if a node fails
* Two parts of execution: (1) __create the session__ (driver set up, cluster manager assigns workers) and (2) the __data logic__
* Spark is __lazy__: it collects commands and runs nothing until an __action__ (such as `.show()`), then finds the most efficient way to run all of them. `#Outcome1`

## 5. Measures of Distance
Treat each observation as a vector, then measure how close two observations are. `#Outcome2`

### Norms

$$\lVert x \rVert_n = \sqrt[n]{\sum_i |x_i|^n}$$

| Norm | Formula | $\vec{y} = (3, 2)$ |
| --- | --- | --- |
| $L_1$ (Manhattan) | $\sum_i \lvert x_i \rvert$ | $5$ |
| $L_2$ (Euclidean; the default) | $\sqrt{\sum_i x_i^2}$ | $\sqrt{13} = 3.606$ |
| $L_3$ | $\sqrt[3]{\sum_i \lvert x_i \rvert^3}$ | $\sqrt[3]{35} = 3.271$ |
| $L_\infty$ | $\max_i \lvert x_i \rvert$ | $3$ |

* Higher norms give more weight to the largest components; $L_\infty$ keeps only the largest. `#Outcome2`
* Use absolute values: a negative component still adds distance.

### Dot (inner) product 
`#Outcome2`

$$\vec{v}\cdot\vec{w} = \sum_i v_iw_i = \vec{v}^T\vec{w} = \lVert v\rVert_2\lVert w\rVert_2\cos\theta$$

* The result is a number: a projection, how much of one vector points in the direction of the other
* $\vec{v}\cdot\vec{v} = \lVert v \rVert_2^2$
* Unit (basis) vector: $\hat{v} = \vec{v}/\lVert v\rVert_2$

### Outer product 
`#Outcome2`

$$\vec{v}\otimes\vec{w} = \vec{v}\vec{w}^T \qquad \begin{bmatrix} 3 \\ 2\end{bmatrix}\begin{bmatrix}1 & 4\end{bmatrix} = \begin{bmatrix} 3 & 12 \\ 2 & 8\end{bmatrix}$$

The result is a matrix of every product $v_iw_j$.

### Cosine distance 
`#Outcome2`

Compares __direction__ instead of physical distance, so two points far apart can still have similar attributes.

$$\cos\theta = \frac{\vec{x}\cdot\vec{y}}{\lVert x \rVert\lVert y \rVert} \qquad\qquad \theta = \arccos\left(\frac{\vec{x}\cdot\vec{y}}{\lVert x \rVert\lVert y \rVert}\right)$$

| The two points are | $\theta$ | $\cos\theta$ |
| --- | :---: | :---: |
| in similar directions | $\approx 0$ | $\approx 1$ |
| perpendicular | $\approx \pi/2$ | $\approx 0$ |
| in opposite directions | $\approx \pi$ | $\approx -1$ |

* The angle $\theta$ is the cosine distance. The pair with the __smallest__ $\theta$ (largest $\cos\theta$) is closest.
* Used in k-Nearest Neighbors and recommendation systems.

### Matrices as transformations
* A matrix transforms a vector to a new coordinate system. The __columns of the matrix are the transformed basis vectors__. `#Outcome4`
* Rotation by 90° counter-clockwise: $R = \begin{bmatrix} 0 & -1 \\ 1 & 0\end{bmatrix}$, so $R\begin{bmatrix}3\\2\end{bmatrix} = \begin{bmatrix}-2\\3\end{bmatrix}$

### Eigenvectors and eigenvalues 
`#Outcome4`

* An __eigenvector__ keeps its direction under a transformation; only its length changes: $A\vec{x} = \lambda\vec{x}$
* $\lambda$ is the __eigenvalue__. Find it by solving $\det(A - \lambda I) = 0$.
* Example: $K = \begin{bmatrix} 3 & -1 \\ 4 & -2\end{bmatrix}$ has $\lambda = 2$ with $\vec{x} = (1, 1)$ and $\lambda = -1$ with $\vec{x} = (1, 4)$.

## 6. Linguistic Tools
### Jaccard similarity and distance 
`#Outcome2`

$$J(S,T) = \frac{|S\cap T|}{|S\cup T|} \qquad\qquad \text{Jaccard Distance} = 1 - J(S,T)$$

* $J$ runs from 0 (nothing in common) to 1 (identical); distance flips it (0 = close, 1 = far)
* $A = \{1, 3, 5\}$, $B = \{3, 4, 5, 6\}$: $J(A,B) = 2/5$
* __Jaccard bag similarity__ counts repeats; the union is both bags combined: $J_B(A,B) = 2/7$
* For 0/1 columns, count only the 1's: intersection = rows where both are 1; union = rows where either is 1
* Uses: similar documents, plagiarism, mirror pages, articles from the same source, collaborative filtering

### Regular Expressions (RegEx) 
`#Outcome1`

A set of rules that matches patterns in strings: fast find-and-replace and validation of strings, even on large text data. In Python, start the pattern with `r` and use the `re` module.

| Pattern | Meaning |
| --- | --- |
| `\d`, `\D` | a digit / not a digit |
| `\w`, `\W` | a word character (a-z, A-Z, 0-9) / not one |
| `\s`, `\S` | whitespace / not whitespace |
| `.` | wildcard (any character); `\.` is a literal period |
| `^`, `$` | anchor to the start / end of the string |
| `{3}`, `{3,7}`, `{3,}` | exactly 3 / between 3 and 7 / 3 or more |
| `+`, `*`, `?` | one or more / zero or more / zero or one |
| `[Aa]`, `[a-z]` | any ONE character from the set or range |
| `(PRD\|INV)` | a group: one whole word or the other |

* `[PRD|INV]` matches a single character (P, R, D, \|, I, N or V), not the word "PRD" or "INV". Use parentheses for words.
* `apple+` repeats only the e; `(apple)+` repeats the whole word.
* `re.search()` looks anywhere in the string; `re.match()` only at the start. Also know `re.findall()`, `re.sub()`, `re.split()`.

### TF.IDF 
`#Outcome2`

Finds the words that are important to a document: they appear often in that document but in few documents overall. Common "stop words" like "the" score 0.

$$TF_{ij} = \frac{f_{ij}}{\max_k f_{kj}} \qquad\qquad IDF_i = \log_2\left(\frac{N}{n_i}\right) \qquad\qquad TF.IDF_{ij} = TF_{ij}\times IDF_i$$

* $f_{ij}$ = count of word $i$ in document $j$; divide by the count of the __most frequent word in that document__
* A word in every document has $IDF = \log_2(1) = 0$
* $N$ = number of documents; $n_i$ = number of documents that contain word $i$
* Calculator tip: $\log_2(x) = \ln(x)/\ln(2)$

## 7. Hash Functions
* A __linear search__ checks every item: fine for small data, too slow for big data. `#Outcome1`
* A __hash function__ turns a key (ID, name, timestamp) into a __bucket number__ (hash-key), so data is stored and found directly. `#Outcome1`
* Common hash function: $f_h(x) = x \bmod n$, where $n$ is the number of buckets. ID 186 with $n = 10$ goes in bucket 6.
* __Collisions:__ if the bucket is full, move to the next empty bucket. To retrieve, start at the computed bucket and search forward.
* __Text keys:__ convert to a number first, e.g., add the ASCII codes: 'Jon' = 74 + 111 + 110 = 295, and $295 \bmod 5 = 0$.

### Tips for choosing a hash function 
`#Outcome1`

1. Make the array __larger__ than it needs to be: fewer collisions, and shorter searches when they happen.
2. Make the number of buckets a __prime__ number. If $n$ shares factors with many keys (all even IDs with $n = 10$), only some buckets fill; with $n = 11$, keys spread evenly. Avoid a prime that divides most of your keys.
3. When you design a hash function, say what the key is, how many buckets you use, and why.

-----

## Practice Problems
1. Which of the following best describes data mining?
   a. Storing large amounts of data across multiple servers
   b. Analyzing data to discover useful patterns and relationships
   c. Encrypting sensitive information before storage
   d. Compressing large datasets to save space
2. A distributed file system works best when files are:
   a. small and frequently updated  b. huge and rarely updated  c. stored on a single rack  d. kept only in RAM
3. (3 pts) A cluster has 2,000 nodes, each lasting about 1,000 days. About how many nodes fail per day? Name the two requirements that keep a job running despite failures.
4. (4 pts) Use MapReduce to compute $M\vec{v}$ for $M = \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6\end{bmatrix}$ and $\vec{v} = (2, 1)$. Show the key-value pairs, the grouping and the reduce output.
5. (4 pts) For $\vec{a} = (1, 2, 2)$, $\vec{b} = (2, 0, 1)$ and $\vec{c} = (3, 6, 6)$:
   a. Find the $L_1$, $L_2$ and $L_\infty$ norms of $\vec{a}$
   b. Find the outer product $\vec{a}\otimes\vec{b}$
   c. Find the cosine distance between $\vec{a}$ and $\vec{b}$, and between $\vec{a}$ and $\vec{c}$. What does the $\vec{a}$–$\vec{c}$ result show?
6. In a matrix that represents a linear transformation, what do the columns contain?
   a. The coordinates of the transformed basis vectors  b. All possible input vectors  c. The lengths of the basis vectors  d. The eigenvalues
7. (4 pts) Three students list skills: A = {Python, SQL, Spark, Statistics}, B = {Python, R, Statistics, Excel}, C = {SQL, Spark, Hadoop, Python}. Find the Jaccard similarity and distance for each pair. Which two are closest?
8. Student IDs look like `SC-2026-0451`: "SC", a hyphen, 4 digits, a hyphen, 4 digits, and nothing else. Which RegEx matches exactly these?
   a. `r"SC-\d+-\d+"`  b. `r"^SC-\d{4}-\d{4}$"`  c. `r"^[SC]-\d{4}-\d{4}$"`  d. `r"^SC\d{4}\d{4}$"`
9. (4 pts) Word counts in three documents:

   | Word | Doc 1 | Doc 2 | Doc 3 |
   | --- | :---: | :---: | :---: |
   | data | 6 | 2 | 3 |
   | mining | 3 | 4 | 0 |
   | hash | 0 | 1 | 6 |

   Find the TF.IDF of "mining" in Doc 2 and of "data" in Doc 1. Why is the second one 0?
10. (4 pts) Store the IDs 245, 287, 261, 295, 233 (in that order) in 7 buckets using $f_h(x) = x \bmod 7$, moving to the next bucket when one is full. Explain why 7 is a good number of buckets.

### Answers
1. b
2. b
3. $2000/1000 \approx 2$ failures per day. (1) Store files redundantly, on different racks; (2) divide computations into small tasks so only a failed task restarts.
4. Map: $\left<0,1,2\right>, \left<0,2,1\right>, \left<1,3,2\right>, \left<1,4,1\right>, \left<2,5,2\right>, \left<2,6,1\right>$. Group: $\left<0,[2,2]\right>, \left<1,[6,4]\right>, \left<2,[10,6]\right>$. Reduce: $\left<0,4\right>, \left<1,10\right>, \left<2,16\right>$, so $M\vec{v} = (4, 10, 16)$.
5. a. $L_1 = 5$, $L_2 = 3$, $L_\infty = 2$
   b. $\begin{bmatrix} 2 & 0 & 1 \\ 4 & 0 & 2 \\ 4 & 0 & 2\end{bmatrix}$
   c. $\vec{a}\cdot\vec{b} = 4$, $\cos\theta = 4/(3\sqrt{5}) \approx 0.596$, $\theta \approx 53.4°$. $\vec{a}\cdot\vec{c} = 27$, $\cos\theta = 27/(3\cdot 9) = 1$, $\theta = 0°$. Even though $\vec{c}$ is far from $\vec{a}$ (Euclidean distance 6), it points in exactly the same direction: its attributes are in the same proportions.
6. a
7. $J(A,B) = 2/6 = 0.333$ (distance 0.667); $J(A,C) = 3/5 = 0.600$ (distance 0.400); $J(B,C) = 1/7 \approx 0.143$ (distance 0.857). A and C are closest.
8. b. (a) allows any number of digits and extra text; (c) matches one character S or C; (d) has no hyphens.
9. "mining" in Doc 2: $TF = 4/4 = 1$; it appears in 2 of 3 documents, so $IDF = \log_2(3/2) \approx 0.585$ and $TF.IDF \approx 0.585$. "data" in Doc 1: $TF = 6/6 = 1$, but it appears in all 3 documents, so $IDF = \log_2(1) = 0$: a word in every document doesn't distinguish any of them.
10. $245 \to 0$; $287 \to 0$ (full) $\to 1$; $261 \to 2$; $295 \to 1$ (full), 2 (full) $\to 3$; $233 \to 2$ (full), 3 (full) $\to 4$. Buckets: [245, 287, 261, 295, 233, ___, ___]. A prime shares no factors with most keys, so keys spread evenly, and the extra buckets reduce collisions.