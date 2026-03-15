## Review of Random Forests
* Random forests are a type of decision tree ensemble.
* Other key types of decision tree ensembles include gradient boosting machines (GBMs) and extremely randomized trees.
* **Benefits:**
    * Highly interpretable.
    * Scalable.
    * Flexible.
    * Works well for most data types.
* **Downsides:**
    * Does not extrapolate well to data outside the seen range.
* A good starting point for many machine learning problems.
### Why Random Forests and Neural Networks?
*   These two represent the two key classes of techniques that cover most practical needs.
*   Focus is on practical problem-solving rather than an exhaustive list of algorithms.
*   Avoidance of less useful techniques (e.g., Support Vector Machines - SVMs). SVMs are theoretically elegant but have limited practical use today.
*   Course will cover:
    *   Decision tree ensembles (Random Forests, GBMs).
    *   Neural Networks (including GLM, Ridge Regression, Elastic Net, Lasso, Logistic Regression etc).
### Academic Literature vs. Industry Practice
* Limited academic literature on random forests, partly due to creator Leo Bryman's passing.
* SVMs dominated academic interest for a period.
* Theoretical analysis of random forests is challenging.
* Recent resurgence in empirical machine learning, driven by industry and platforms like Kaggle.
* Industry is developing better software for decision tree ensembles (e.g., GBM, XGBoost, Ranger, scikit-learn).
* More academic focus on deep learning.
* The most popular and performant decision tree ensemble packages have emerged recently (last 3-5 years).
* Further research needed, such as better methods for identifying important interactions in random forests (there's an existing project for GBMs).
* Random forests are "harder to screw up" and easier to scale than GBMs.
## Validation Set Size
* The required size depends on the desired accuracy of the algorithm.
* How precisely do you need to know the accuracy? (e.g., 70% +/- 5% vs. 70% +/- 0.01%).
* Example: Dog vs. Cat image classification with 99.4% accuracy on a 2000-image validation set.
    * Implications of 0.2% change in accuracy (e.g., for fraud detection).
* Error reduction: A drop in error from 3% to 2% is a 33% improvement.
* General rule of thumb: aim for at least 22 observations of the "thing of interest" for statistical stability.
* If dealing with rare classes (e.g., lung cancer), ensure sufficient representation in the dataset.
* Validation, test, and training sets all need 22 samples minimum for each class.
### Statistical Considerations
* **Binomial Distribution:**
    * Mean: `n * p` (where n is the number of samples and p is the probability).
    * Standard Deviation: `n * p * (1 - p)`
    * Standard Error: `Standard Deviation / sqrt(n)`
* Standard Error: Represents the standard deviation of the mean if you trained multiple models.
* Determining sufficient validation set size:
    * Train model 5 times with same hyperparameters, observe validation set accuracy.
    * Calculate mean and standard deviation of the accuracy scores.
    * Use the binomial distribution and standard error to estimate the required validation set size.
* Consider using cross-validation if a larger validation set is impractical.
* The "right" validation set size depends on the specific problem, the prevalence of less common classes, and the model's accuracy.
### Less Common Classes and Imbalanced Datasets
* Address the "can I recognise something I've never seen before" problem with a class of models, one-shot learning and zero-shot learning.
* Validation and test sets should reflect real-world observation frequencies.
* The training set should ideally have an equal number of each class.
* **Oversampling:** Replicate less common classes until they match the size of the more common class.
* Utilise `class_weights` parameters in scikit-learn's Random Forest or stratified sampling in deep learning to address class imbalance.
## Building a Random Forest from Scratch
* Finishing the Random Forest implementation from the previous session.
* Homework: Add random forest interpretation algorithms (confidence, feature importance, partial dependence, tree interpreter).
### Code Implementation
* Using the bulldozers Kaggle competition dataset.
* Splitting into training and validation sets (last 12,000 records as validation).
* Selecting two columns for simplicity: `YearMade` and `MachineHoursCurrentMeter`.
* Review of previous steps:
    * Creating a `TreeEnsemble` class with a list of trees.
    * `CreateTree` method to generate random indexes (without replacement) for each tree. Sampling done without replacement.
    * Using `np.random.choice` for random sampling is also a good approach.
    * `DecisionTree` class, which receives specific data indices.
    * Prediction by averaging tree predictions.
#### Key Principles
* **Randomness:** Randomness is concentrated in the `TreeEnsemble` class.
* The `DecisionTree` class is deterministic.
* Building a regression model (taking the mean of tree outputs).
* Classification: The mean of the leaf node value will return the percentage of classes in that node.
#### Expanding the Decision Tree Class
* Avoid premature optimisation.
* Initialise with `x`, `y`, and `min_leaf_size`.
* `Indexes`: Keep track of row indices for subtrees.
* If `indexes` is `None`, initialise with the entire length of `y`.
* `value`: prediction for each node, the average of the dependent variable for the rows within that branch.
* `score`: Starts as infinity, will be updated when splits are performed.
* Find the variable to split on using `find_better_split`.
#### Class Representation
* Define a special Python method `__repr__` to provide a useful string representation of the object.
* Display `n` (number of rows), `val` (average dependent variable), and optionally `score`, `split`, and `var_idx` if it's not a leaf node.
* Use `@property` decorator to define a method (e.g., `is_leaf`) that can be accessed like a variable (without parentheses).
#### Decorators in Python
* Decorators (e.g., `@property`) are a way to tell Python more information about a method.
* Example: Web programming frameworks like Flask use decorators to map methods to specific URLs.
* Decorators can insert additional code around your methods.
#### Finding the best split
* `find_better_split` takes the index of a variable to split on and figures out the best split point.
* First, make sure that scikit-learn gets the same data as the current model:
    * Create an ensemble
    * Store which particular sample of X and Y each tree used and pass this information to scikit-learn.
* Finding split calculation:
    * Determine rows >3, <3 for example data point EMAID == 3.
    * Calculate a score
* Information Gain:
    * How much better does the score get from the split.
    * Lots of was to do this: Gini, cross entropy, root mean squared error.
* Alternative formulation to root mean squared error:
    * Find a split which causes the two groups to each have as lower standard deviation as possible.
    * Calculated as the weighted average of the two standard deviations, minimizing this is the same as minimizing root means squared error.
#### Implementation of find better split

```python
def find_better_split(self, var_idx):
    # X independent variables for this tree.
    x = self.x.values[self.idxs, var_idx]
    # Y is the dependent variable
    y = self.y[self.idxs]

    # Loop through every row and calculate the standard deviation
    for i in range(self.n):
        # LHS: values less than or equal to the value
        lhs = x <= x[i]
        # RHS: values greater than the value.
        rhs = x > x[i]

        if rhs.sum() <= 0: continue

        # calculate standard deviation for left hand side
        # and right hand side.

        # Score the current split based on std and see if it is better than before.
```

### Computational complexity
* Complexity == O(n<sup>2</sup>)
### Order N solution:
* Using **Standard Deviation** formula of: `Mean of Squares - Squared of Mean`.
* Calculate standard deviations by grabbing the column and squaring it.
#### Speeding things up:
1. Sort the data.
2. With sorting complete, each group is the same as the previous with one thing in it on the left, and one less thing in it on the right.
3. Keep track of `sum(x)` and `sum(x**2)`
4. Turned our O(n<sup>2</sup>) algorithm into an O(n) algorithm.
#### Implementing

```python
def find_better_split(self, var_idx):
    x = self.x.values[self.idxs, var_idx]
    y = self.y[self.idxs]
    idx_sort = np.argsort(x)
    x_sorted, y_sorted = x[idx_sort], y[idx_sort]

    right_count = self.n
    right_sum = y_sorted.sum()
    right_sum2 = (y_sorted**2).sum()

    left_count = 0
    left_sum = 0.0
    left_sum2 = 0.0

    # loop through the observation and check for better splits.
    for i in range(0, self.n-1):
      value = x_sorted[i]
      next_value = x_sorted[i+1]

      # add value to the left count, subtract value from the right count
      left_count += 1
      right_count -=1
      left_sum += y_sorted[i]
      right_sum -= y_sorted[i]
      left_sum2 += y_sorted[i]**2
      right_sum2 -= y_sorted[i]**2

      # make sure the next value is not the same as this value to avoid calculation of a split.
      if next_value != value:

        # calculate standard deviation for each left and right hand side.
        left_std = std_agg(left_count, left_sum, left_sum2)
        right_std = std_agg(right_count, right_sum, right_sum2)

        # calculate overall standard deviation
        current_score = (left_std*left_count + right_std*right_count) / self.n

        if current_score < self.score:
          self.var_idx = var_idx
          self.score = current_score
          self.split = value
```

1. Inserted split better split into decision tree class.
#### Going Deeper:
1. Max depth == 2.
#### Important considerations:
1. Go through every column to see if there is a better split in the node.
2. See if there is a better split in the left and right.
3. No difference between creating the original tree and sub-trees, just different size.
4. Circular recursion: The reason `find_best_tree` got called is because `find_best_tree` is called by the decision tree constructor.

```python
if self.score == float('inf'): return
        
        # Get a list of boolean values
        lhs = self.x.values[self.idxs, self.var_idx] <= self.split
        # indexes for the left and right hand side
        lhs_idxs = np.nonzero(lhs)[0]
        rhs_idxs = np.nonzero(~lhs)[0]
        
        # Create new decision tree for left and right.
        self.lhs = DecisionTree(self.x, self.y, self.min_leaf_size, idxs=self.idxs[lhs_idxs])
        self.rhs = DecisionTree(self.x, self.y, self.min_leaf_size, idxs=self.idxs[rhs_idxs])
```

#### Calculate predictions:
* Build a new method: `Tree.predict`
* Calculate a set of predictions for a tree by predicting a row for every row.

```python
def predict(self, x):
    return np.array([self.predict_row(xi) for xi in x])
```

1. `xi` is a matrix with each row from the leading axes.
2. Predict row by looping through and picking the left and right.
#### Calculating Prediction Row:

```python
def predict_row(self, xi):
    if self.is_leaf: return self.value
    t = self.lhs if xi[self.var_idx] <= self.split else self.rhs
    return t.predict_row(xi)
```

#### Full Random Forest code Complete
* Can now create a tree ensemble and calculate the predictions.
## Addressing Performance Bottlenecks with Cython
* Even with algorithm improvements, performance can still be an issue due to Python's function call overhead.
* A significant amount of overhead calling Numpy functions.
* Scikit-learn uses Cython for performance.
* Cython:
    * A superset of Python that compiles to C.
    * Can greatly improve performance.
### Using Cython in Jupyter Notebooks
* Load the Cython extension: `%load_ext Cython`.
* Use `%cython` magic to compile Cython code.
* `cdef`: Defines the data type of the return value and of each variable.
* Integrating with NumPy requires using the `cimport` statement.

```python
def func(t):
    return t + 1

%cython
def func(int t):
    return t + 1
```

## Homework Assignment
Implement the following interpretation techniques for your random forest:
* Confidence based on tree variance.
* Feature importance (using variable shuffling).
* Partial dependence (by replacing columns with constant values).
* Tree interpreter.
* Do **not** implement:
    * Removing redundant features (as it doesn't use a random forest).
    * Extrapolation (not an interpretation technique).
### Help Resources
* If stuck, ask on the forum.
* **How to ask for help**:
    * Search for your error.
    * Search for the area you are getting stuck.
    * Outline how you have attempted to fix the problem.
    * What do you think the problem is?
    * Computer, set up, versions of software.
    * Exactly what you typed and what happened (screenshot/gist).
        * `print()` for debugging.
### Useful tools
* Screenshot.
* Make sure to use a screenshot and code sharing software!
    * Jupyter extension:
	    1. Env extension
        2. Collapsible headings.
            * If you don't see them, search for Jupyter nbextensions (pip install).
## Introduction to Neural Networks
* Moving beyond random forests' limitations (e.g., no extrapolation).
* Neural networks provide the best of both worlds: extrapolation and calculation.
* Starting with unstructured data (pixels, sound waves, words).
* Later applying them to structured data.
* Deep learning course approaches from a different direction (complex CNNs with sophisticated optimisation schemes).
* Machine learning course focuses on stochastic gradient descent, single-layer models (logistic regression), regularisation (ridge regression, elastic net, lasso), and adding additional layers to handle complex problems.
* Focus on fully connected layers and understanding the matrices and calculations involved.
### Next Steps
* Classic MNIST problem (digit recognition).
* Random forests can be used for this problem, but have limitations in terms of data and computation.
* Neural networks can handle much larger amounts of computation and have fewer limitations due to regularisation techniques.