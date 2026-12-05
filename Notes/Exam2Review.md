<head>
<title>Exam 2 Review</title>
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

# Exam 2 Review
__Math 3280 - Data Mining__ : Snow College : Dr. Michael E. Olson

Exam 2 covers Similarities through TrustRank.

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

## 1. Similarities
### Shingling 
`#Outcome2`

* A __$k$-shingle__ is any string of $k$ characters in a document. Compare documents by comparing their sets of shingles with the Jaccard similarity.
* "John" ($k=2$): {Jo, oh, hn}; "Joan": {Jo, oa, an}; $J = 1/5$
* Choosing $k$:
  * Too small: common shingles appear in almost every document, so unrelated documents look similar
  * Too large: the data becomes very sparse (too many possible shingles that never occur)
  * Rule of thumb: about $20^k$ possible shingles; $k = 5$ for emails, $k = 9$ for long documents
* Saving space: hash each shingle to a 4-byte integer ($0$ to $2^{32}-1$). __Stop-word shingles__ (a stop word plus the next words, like "could save you") reduce sparsity further. `#Outcome1`

### Characteristic matrix and signatures 
`#Outcome1`

* Shingle sets take about 4 times the space of the documents themselves. With many documents they can't all fit in memory.
* Represent sets as columns of a 0/1 __characteristic matrix__ (rows = elements, $A_{ij} = 1$ if element $i$ is in set $S_j$). Real data is stored sparsely, as the locations of the 1's.
* Replace each set with a short __signature__ that still estimates the Jaccard similarity.

### Minhashing 
`#Outcome2`

* Permute the rows; the minhash of a column is the first row (in the new order) that has a 1. Repeat $n$ times to build the signature.
* __Key fact:__ the probability that two columns get the same minhash value equals their Jaccard similarity: $P[h(S_1) = h(S_2)] = \frac{x}{x+y} = J(S_1,S_2)$, where $x$ = rows where both are 1 and $y$ = rows where exactly one is 1.
* Estimated similarity = fraction of signature rows where the two columns agree. More rows → smaller error.

### Computing minhash signatures in practice 
`#Outcome2`

Permuting rows is too expensive, so use hash functions on the row index:
1. Set every signature value to a large number (larger than any hash value).
2. For each row $r$, compute every $h_i(r)$.
3. For each column $c$ with a 1 in row $r$, replace each signature value with $\min(\text{current}, h_i(r))$. Columns with a 0 in row $r$ don't change.

* Use hash functions that are true permutations (mod a prime equal to the number of rows). A bad hash such as $h(x) = (3x+2) \bmod 6$ repeats values and can make sets with $J = 0$ look similar.
* With only a few hash functions, the estimate can be far from the true Jaccard similarity.

## 2. Locality Sensitive Hashing
* Comparing every pair is too slow: 1,000,000 columns means $\binom{1{,}000{,}000}{2} \approx$ half a trillion pairs. `#Outcome1`
* __LSH:__ split the signature matrix into $b$ __bands__ of $r$ rows. Two columns that match exactly in __at least one band__ are a __candidate pair__; only candidate pairs are compared fully. `#Outcome1` `#Outcome2`

### Probabilities 
`#Outcome2`

With $s$ = the Jaccard similarity of two columns:
* All rows in one band agree: $s^r$
* At least one row in a band disagrees: $1 - s^r$
* Every band has a disagreement: $(1 - s^r)^b$
* __Becomes a candidate pair:__

$$P = 1 - (1 - s^r)^b$$

* The graph is an __S-curve__: pairs with low similarity rarely become candidates; pairs with high similarity almost always do. The threshold is roughly $(1/b)^{1/r}$.
* __False positive:__ a dissimilar pair that matches in some band. __False negative:__ a similar pair that matches in no band. `#Outcome5`
* Interpret your answer: e.g., with $b = 20$, $r = 5$, a pair with $s = 0.8$ becomes a candidate about 99.96% of the time, while a pair with $s = 0.3$ does only about 4.7% of the time.

## 3. Frequent Itemsets
* __Market-basket model:__ *items* and *baskets* (transactions). Itemsets look for items that are __associated__ (bought together), even when they aren't similar (milk and bread, hot dogs and mustard). `#Outcome2`
* __Support__ of itemset $I$: the number of baskets that contain all of $I$. $I$ is __frequent__ if its support is at least the threshold $s$. `#Outcome2`
  * Few items: a threshold near 1/2 of the baskets is reasonable; many items: maybe less than 1% of the baskets
* Applications: related concepts, plagiarism, biomarkers, store promotions, recommendations

### Association rules 
`#Outcome2` `#Outcome4`

$$Confidence(I\to j) = \frac{Support(I\cup\{j\})}{Support(I)}$$

$$Interest(I\to j) = Confidence(I\to j) - \frac{Support(\{j\})}{\#\text{ of baskets}} \qquad\qquad Lift(I\to j) = \frac{Confidence(I\to j)}{Support(\{j\})/\#\text{ of baskets}}$$

| | Interest | Lift |
| --- | :---: | :---: |
| $I$ encourages $j$ | clearly positive | greater than 1 |
| no real association ($I$ and $j$ roughly independent) | near 0 | near 1 |
| $I$ discourages $j$ | clearly negative | less than 1 |

Example with 8 baskets {A,B,C}, {B,C,F}, {B,C,D}, {C,D,E}, {B,C,E}, {A,C,D}, {B,E,F}, {B,C,E}:
* $Support(\{B,C\}) = 5$, $Support(\{B,C,E\}) = 2$, $Support(\{E\}) = 4$
* $Confidence(\{B,C\}\to E) = 2/5$: of the 5 baskets with B and C, 2 also have E
* $Interest = 2/5 - 4/8 = -0.10$ and $Lift = 0.40/0.50 = 0.80$: {B,C} slightly discourages E

## 4. Itemset Handling
### Memory 
`#Outcome1`

* For large companies the baskets don't fit in one computer's memory: use a DFS and MapReduce.
* Counting pairs: a basket of 20 items has $\binom{20}{2} = 190$ pairs, which is easy. The trouble is counting pairs across all $n$ items.

### Triangular-matrix method 
`#Outcome1`

* Count pair $\{i, j\}$ only when $i < j$ (the pair {A,B} is the same as {B,A}).
* Store the counts in a 1-D array at index $k = (i-1)\left(n - \frac{i}{2}\right) + j - i$ for $1 \le i < j \le n$.
* With 4-byte integers: about $2(n-1)^2$ bytes instead of $4n^2$.

### Triples method 
`#Outcome1`

* Store $[i, j, c]$ (pair and count) only for pairs that __actually occur__, located with a hash function.
* 12 bytes per occurring pair (vs. 4 bytes per possible pair for the triangular matrix).
* __Triples is better when fewer than 1/3 of the possible pairs occur__; otherwise the triangular matrix is better.

### A-Priori algorithm 
`#Outcome1` `#Outcome2`

* __Monotonicity:__ if an itemset is frequent, __all of its subsets__ are frequent. So a pair containing an infrequent item can't be frequent.
* __Pass 1:__ count each item; keep the frequent items ($L_1$).
* __Pass 2:__ in each basket, count only pairs made of frequent items; keep the frequent pairs ($L_2$).
* Continue: candidates $C_{k+1}$ are built only from frequent $k$-sets $L_k$. When $L_k$ is empty, the largest frequent itemsets are in $L_{k-1}$.
* Why it helps: eliminating 50% of the items leaves only about 25% of the pairs to count.
* Be able to explain how you'd apply A-Priori to a dataset in words: threshold, pass 1, pass 2, larger sets.

## 5. Recommendation Systems
* __Long-tail phenomenon:__ a physical store shelves only popular items, but an online store can offer a huge number of niche items. Users can't browse them all, so they need recommendations to find the ones they want. `#Outcome1`
* __Utility matrix:__ rows = users, columns = items, entries = ratings. It is very sparse; the goal is to predict the blanks. `#Outcome1` `#Outcome4`

### Content-based recommendations 
`#Outcome2`

"Inspired by your browsing history": recommend items whose __features__ match what the user liked.
1. __Item profile:__ a feature vector for each item (actors, genre, average rating, ...)
2. __User profile:__ weights for the same features, built from the items the user rated
   * Like/dislike data: e.g., if 20% of the movies a user likes star Julia Roberts, that component is 0.2
   * Star ratings: first __subtract the user's average rating__, so above-average ratings count as likes (positive) and below-average as dislikes (negative). This adjusts for users who rate everything high or everything low.
3. __Recommend__ the items whose profiles are closest to the user profile, usually by __cosine distance__

| Advantages | Disadvantages |
| --- | --- |
| No data from other users needed | Hard to find good features (images, music) |
| Caters to unique tastes | Overspecialization: never leaves the user's profile |
| Can recommend new or unpopular items | Can't use other users' quality judgments |
| Can explain itself ("because you liked A...") | No profile for a new user |

### Collaborative filtering 
`#Outcome2`

"Customers who bought this item also bought": compare rows (similar users) or columns (similar items) of the utility matrix directly.
* __Jaccard distance:__ ignores the rating values and works with sparse data, but users with opposite ratings can look similar
* __Cosine distance:__ easy to compute, but blank entries become 0, which acts like a bad rating
* __Rounding:__ high ratings → 1, low → 0 or blank, keeping some rating information for Jaccard
* __Normalizing:__ subtract each user's average rating; works very well with cosine distance
* __Duality:__ using similar users takes one pass per user; using similar items is more reliable but takes more computation

__Netflix Prize:__ $1,000,000 for beating Netflix's CineMatch by 10%. A UV-decomposition (SVD) approach improved predictions by 7%; the winner combined several algorithms, and the time of a rating turned out to matter. `#Outcome4`

## 6. PageRank
* Early search engines ranked pages by the terms on them, so they were fooled by __term spam__ (keywords repeated in hidden text). PageRank ranks pages by their __links__ instead. `#Outcome4`
* __Graph terms:__ nodes = pages; directed edges = links. Out-degree = links on a page; in-degree = links into it. __Strongly connected__ = every node can reach every other node.

### Basic PageRank 
`#Outcome4`

1. Build the __transition matrix $M$__: each __column__ is a starting page and each __row__ is a destination. A page with $k$ out-links gives each destination $1/k$. Each column sums to 1 (__stochastic__).
2. Start with $\mathbf{v_0}$, all entries $1/n$.
3. Iterate $\mathbf{v_{i+1}} = M\mathbf{v_i}$. The vector approaches the probability that a random surfer ends up on each page; higher probability = higher rank.

### Dead ends and spider traps 
`#Outcome4`

* __Dead end:__ a page with no out-links. Its column is all zeros (__substochastic__), so probability leaks out. Fix: drop dead ends (and pages that become dead ends), or use taxation.
* __Spider trap:__ a page (or group) that links only to itself. It absorbs all the probability.

### Taxation 
`#Outcome4`

With probability $\beta$ the surfer follows a link; with probability $1-\beta$ they __teleport__ to a random page ($\beta$ is usually 0.7 to 0.9):

$$\mathbf{v}' = \beta M\mathbf{v} + \frac{1-\beta}{n}\mathbf{e}$$

where $\mathbf{e}$ is a vector of 1's and $n$ is the number of pages. Know how to compute one iteration by hand.

### Efficient storage 
`#Outcome1`

* With billions of pages, $M$ has over $10^{18}$ entries, almost all 0.
* Store only each link as (destination, $1/\text{out-degree}$): space grows with the number of links instead of $n^2$.
* 500 sites with 5 links each: $500^2 = 250{,}000$ bytes for $M$ vs. $500\cdot 5\cdot 4 = 10{,}000$ bytes.

### Topic-sensitive PageRank 
`#Outcome4`

Bias the teleport toward a set $S$ of pages on the user's topic (e.g., "Diamondback" the snake, the bike or the baseball team):

$$\mathbf{v}' = \beta M\mathbf{v} + \frac{1-\beta}{|S|}\mathbf{e_S}$$

$\mathbf{e_S}$ has a 1 for each page in $S$ and 0 elsewhere.

## 7. TrustRank
### Link spam and spam farms 
`#Outcome4`

* __Link spam__ raises a spam page's PageRank using a __spam farm__.
* Three kinds of pages:
  1. __Inaccessible:__ the spammer can't affect them
  2. __Accessible:__ the spammer can't edit them but can add links (e.g., a blog comment linking to the target)
  3. __Own pages:__ the spammer's supporting pages, which link to the target, and the target links back to them
* With $x$ = PageRank from accessible pages, $m$ = pages in the farm and $n$ = pages on the web, the target's PageRank is

$$y = \frac{x}{1-\beta^2} + \frac{\beta}{1+\beta}\frac{m}{n}$$

With $\beta = 0.85$, the accessible contribution is multiplied by about 3.6, and the farm adds about $0.46\,m/n$.

### TrustRank 
`#Outcome4`

* A topic-sensitive PageRank where the teleport set is a set of __trusted pages__. Trusted pages rarely link to spam.
* Trusted sets: pages checked by humans, or controlled domains (.edu, .gov, .mil).
* __Topic-sensitive PageRank vs. TrustRank:__ both bias the teleport, one toward topic pages and the other toward trusted pages.
* Drawbacks: building the trusted set by hand is slow, and good pages not reachable from the trusted set get filtered out too.

### Spam mass 
`#Outcome4` `#Outcome5`

$$\text{Spam Mass} = \frac{r - t}{r} = 1 - \frac{t}{r} \qquad r = \text{PageRank},\; t = \text{TrustRank}$$

* Close to 1: very little trust, __likely spam__
* Close to 0: most of the rank comes from trusted pages
* Negative: TrustRank exceeds PageRank, a __trusted__ site

-----

## Practice Problems
1. (4 pts) The rows 0–4 of a characteristic matrix are below. Using $h_1(x) = (x+2) \bmod 5$ and $h_2(x) = (2x+1) \bmod 5$:
   a. Compute the minhash signature of each set.
   b. Estimate $J(S_1, S_2)$ from the signatures and compare it with the true Jaccard similarity.

   | Row | $S_1$ | $S_2$ | $S_3$ | $S_4$ |
   | :---: | :---: | :---: | :---: | :---: |
   | 0 | 1 | 0 | 1 | 0 |
   | 1 | 0 | 1 | 0 | 1 |
   | 2 | 1 | 1 | 0 | 0 |
   | 3 | 0 | 0 | 1 | 1 |
   | 4 | 1 | 0 | 0 | 1 |

2. (4 pts) A signature is split into $b = 10$ bands of $r = 4$ rows. Find the probability of becoming a candidate pair for $s = 0.7$ and $s = 0.2$. Explain what these results mean.
3. Use these five baskets for the questions below: {bread, milk}, {bread, diapers, beer, eggs}, {milk, diapers, beer, cola}, {bread, milk, diapers, beer}, {bread, milk, diapers, cola}.
   a. (4 pts) Compute the confidence, interest and lift of {diapers} → beer, and explain what they mean.
   b. (4 pts) With a support threshold of 3, use A-Priori to find $L_1$, $L_2$, the candidate triples and the largest frequent itemsets.
4. An association rule $I \to j$ has a lift close to 1. This suggests:
   a. $I$ and $j$ are roughly independent  b. the rule has very high confidence  c. $j$ almost never appears  d. $I$ and $j$ are strongly negatively correlated
5. There are 1,000 items and 100,000 distinct pairs actually occur. Which uses less memory: the triangular-matrix method (4 bytes per possible pair) or the triples method (12 bytes per occurring pair)?
6. Why do we subtract a user's average rating before building a content-based user profile?
   a. To make every weight positive  b. To fill the blanks with useful values  c. To adjust for users who rate high or low, so weights show likes and dislikes  d. To turn each rating into a binary value
7. (3 pts) Give one advantage and one disadvantage of using the cosine distance for collaborative filtering, and one of each for the Jaccard distance.
8. (4 pts) Links: A → B, C; B → C; C → A; D → A, C. Build the transition matrix and compute the first iteration of PageRank with $\beta = 0.8$, starting from $\mathbf{v_0} = (1/4, 1/4, 1/4, 1/4)$.
9. (4 pts) PageRank and TrustRank for four sites: P (0.40, 0.10), Q (0.20, 0.25), R (0.25, 0.20), S (0.15, 0.01). Find each spam mass. Which site is most likely spam, and which is trusted?
10. TrustRank differs from ordinary PageRank with taxation because it:
    a. removes all dead ends  b. teleports only to a set of trusted pages  c. uses $\beta = 1$  d. ignores links between pages

### Answers
1. a. $h_1$ for rows 0–4: 2, 3, 4, 0, 1; $h_2$: 1, 3, 0, 2, 4. Signatures $(h_1, h_2)$: $S_1 = (1, 0)$, $S_2 = (3, 0)$, $S_3 = (0, 1)$, $S_4 = (0, 2)$.
   b. Estimate: they agree on $h_2$ only, so $J \approx 1/2$. True: $S_1$ = rows {0, 2, 4}, $S_2$ = rows {1, 2}, so $J = 1/4$. Two hash functions give a rough estimate; more hash functions give a better one.
2. $s = 0.7$: $s^4 = 0.2401$, $P = 1 - (0.7599)^{10} \approx 0.936$. $s = 0.2$: $s^4 = 0.0016$, $P = 1 - (0.9984)^{10} \approx 0.016$. Similar pairs almost always become candidates (few false negatives), and dissimilar pairs almost never do (few false positives).
3. a. $Support(\text{diapers}) = 4$, $Support(\text{beer}) = 3$, $Support(\{\text{diapers, beer}\}) = 3$. Confidence = 3/4 = 0.75; Interest = 0.75 − 3/5 = 0.15; Lift = 0.75/0.60 = 1.25. Buying diapers makes buying beer more likely.
   b. $L_1$ = {bread (4), milk (4), diapers (4), beer (3)}; eggs (1) and cola (2) are dropped. Pair supports: bread–milk 3, bread–diapers 3, bread–beer 2, milk–diapers 3, milk–beer 2, diapers–beer 3, so $L_2$ = {bread–milk, bread–diapers, milk–diapers, diapers–beer}. The only candidate triple is {bread, milk, diapers} (every other triple contains an infrequent pair). Its support is 2, so $L_3$ is empty and the largest frequent itemsets are the four pairs in $L_2$.
4. a
5. Possible pairs = $1000\cdot 999/2 = 499{,}500$. Triangular: about $4 \times 499{,}500 \approx 2.0$ million bytes. Triples: $12 \times 100{,}000 = 1.2$ million bytes. Triples wins because 100,000 is less than 1/3 of the possible pairs (166,500).
6. c
7. Cosine: easy to compute and allows near matches, but blanks become 0 and act like bad ratings. Jaccard: works well with sparse data, but ignores the rating values, so users with opposite ratings can look similar.
8. Columns A, B, C, D: $M = \begin{bmatrix} 0 & 0 & 1 & 1/2 \\ 1/2 & 0 & 0 & 0 \\ 1/2 & 1 & 0 & 1/2 \\ 0 & 0 & 0 & 0\end{bmatrix}$. $M\mathbf{v_0} = (0.375, 0.125, 0.5, 0)$. $\mathbf{v_1} = 0.8M\mathbf{v_0} + 0.2/4 = (0.35, 0.15, 0.45, 0.05)$; the entries still sum to 1.
9. P: $1 - 0.10/0.40 = 0.75$; Q: $1 - 0.25/0.20 = -0.25$; R: $1 - 0.20/0.25 = 0.20$; S: $1 - 0.01/0.15 \approx 0.93$. S is most likely spam; Q (negative) is trusted.
10. b