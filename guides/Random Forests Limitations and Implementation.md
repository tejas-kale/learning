## Generalisation Accuracy
In machine learning, the focus is on **generalisation accuracy** or **generalisation error**. This differs from most other fields, where the primary concern is how well the model maps to the observed data. Generalisation refers to the model's ability to accurately predict on unseen data, not just the data it was trained on. Scaling is important but crucial for production, rather than machine learning alone. 

**Generalisation Failure Examples:**
* A cat-dog classifier trained on five images of each is perfect, but performs poorly on a new set.
* A grocery sales model for toilet rolls in New Jersey works for last month's data but fails to generalise to future months or other locations.
## Test Sets
The initial method to assess generalisation involves setting aside a **test set**, which is a random sample of rows. The model is built on the remaining rows (training set). After modelling, the accuracy is checked against the test set. However, repeatedly adjusting the model based on the test set performance can lead to **overfitting** to the test set.
## Validation Sets
To address the overfitting issue, a **validation set** is introduced. The dataset is split into training, validation, and test sets. The model is trained, and its performance is assessed using the validation set multiple times. Once satisfactory generalisation is achieved on the validation set, the model is finally evaluated against the test set. If the validation set generalises well and test set does not, there may be some overfitting to the validation set. 

**Coherence:** The validation and test sets should be sufficiently large, randomly sampled from the same distribution.
## Out-of-Bag (OOB) Error
For random forests, the **OOB error** provides an alternative to a validation set. Each tree in a random forest is trained on a subset of the data, leaving out certain observations. The OOB error for each sample is calculated by averaging the predictions of each tree where the sample was held out during training.

**OOB vs. Validation Set:** OOB tends to be slightly less accurate than a validation set because each row is only predicted by a subset of the trees.
## Kaggle's Approach
Kaggle splits the test set into public and private portions. The public portion determines the leaderboard score during the competition, while the private portion determines the final score. This helps prevent overfitting to the public leaderboard.
## Temporal Considerations
In forecasting scenarios, random sampling for validation sets is inappropriate because the **temporal ordering** is crucial.
* **Time Series:** If the model relies on previous days' data, random sampling could lead to model failure.
* **Model Usage:** When the model is used at a later time than the data it was built on, it is subject to systematic error because the world has changed.
* **Solution:** A validation set that represents the future should be used. The validation set and test set are taken at the end of the dataset. The training set comes before that.
* **Retraining:** If the model looks good with the validation set, retrain on the entire training and validation sets before applying to the test set.
## Compromise: Data Amount vs. Recency
Experiment to find the best balance between using more data and using more recent data. Give greater weight to more recent rows by assigning probabilities. Test if the validation set is truly representative of the test set. Build five models on the training set, with varying levels of generalisation. Score the five models on the validation and test sets. Test if these points fall on a line. If they don't, there is not good enough feedback from the validation set, and it will need to be adjusted. 
**Groceries Competition Example:**
* Four validation sets were tested: random sample, last month of data, last two weeks of data, and same day range one month earlier.
* A perfect line was achieved with the same day range of the month earlier.

**Importance of Test Set:** The test set has to be close to production to reflect real-world production differences.
## Cross-Validation
Cross-validation is a technique that involves splitting the data into multiple groups and iteratively using each group as a validation set and the remaining groups as a training set. This is critical, as this involves randomly shuffling the data. The average accuracy across all iterations is then calculated.
* **Benefits:**
	* Uses all of the data.
    * Can be used to ensemble together different models.

* **Disadvantages:**
    * Time consuming because many models need to be built.
    * Random validation sets may be inappropriate because of temporal issues.
## Tree Interpretation
### Single Tree Analysis
* The top of a tree represents the average value for all observations in the training set.
* Subsequent splits refine the prediction based on specific features.
* Each decision contributes to an increase or decrease in the final prediction.
### Waterfall Plots
A **waterfall plot** is a visualisation that shows the cumulative effect of sequential positive or negative values. This is extremely useful for tree interpretation. 
### Random Forest Interpretation
By averaging the contributions of each feature across all trees in a random forest, we can understand the overall impact of each feature on the prediction.
* **Tree Interpreter:** Provides the prediction, the overall average prediction, and the contributions of each feature.
* **Practical Application:** Tree interpretation is useful for understanding the model's behaviour and ensuring that the predictions are intuitive and aligned with domain knowledge.

### Code Snippet

```python
import numpy as np

# Sample contributions
contributions = np.array([0.156, -0.395, 0.276])
feature_names = ['coupler', 'enclosure', 'model_id']

# Sort contributions by magnitude
sorted_idx = np.argsort(np.abs(contributions))[::-1]

print("Feature Contributions:")
for i in sorted_idx:
    print(f"{feature_names[i]}: {contributions[i]:.3f}")
```

## Extrapolation and Time-Dependent Features

Random forests struggle with extrapolation because they can only predict values within the range of the training data.
* **Temporal Challenge:** Random forests may struggle to predict values that are in the future because their predictions are limited to the range of data that they have already seen.
* **Solution:** Avoid using time variables as predictors. To identify time-dependent features, train a random forest to predict whether a data point belongs to the validation set. Features that strongly predict the validation set membership are likely time-dependent. If performance increases by removing a time-dependant feature, it is a good sign.

## Building Your Own Random Forest
### Testing
When re-implementing an algorithm that already exists, it is critical to compare the output to an existing implementation to verify correctness. It is important to start at the top and assume that there are screwed up things at every step.
### Top-Down Coding
Write everything from the top down. This means that you assume everything exists from the top. Delay any actual thought as long as possible, even delaying it forever. The idea is to avoid designing anything by creating the exact API.
### Object-Oriented Programming Primer
*   **Classes:** Blueprints for creating objects.
*   **Objects:** Instances of classes.
*   **Methods:** Functions defined within a class that operate on the object's data.
*   **Attributes:** Variables defined within a class that store the object's data.
*   **Constructor (`__init__`)**: A special method that is called when an object is created, allowing for initialisation.
*   **Self:** Represents the instance of the class.

### Code Snippets
```python
import numpy as np

class TreeEnsemble:
    def __init__(self, x, y, n_trees, sample_size, min_leaf=5, random_seed=42):
        np.random.seed(random_seed)
        self.x, self.y, self.n_trees, self.sample_size, self.min_leaf = x, y, n_trees, sample_size, min_leaf
        self.trees = [self.create_tree() for _ in range(n_trees)]

    def create_tree(self):
        # Create a decision tree from a random sample of the data
        idxs = np.random.permutation(len(self.y))[:self.sample_size]
        return DecisionTree(self.x[idxs], self.y[idxs], np.array(range(self.sample_size)), self.min_leaf)

    def predict(self, x):
        # Make a prediction by averaging the predictions of all trees
        return np.mean([t.predict(x) for t in self.trees], axis=0)


class DecisionTree:
    def __init__(self, x, y, idxs, min_leaf=5):
        self.x, self.y, self.idxs, self.min_leaf = x, y, idxs, min_leaf
        self.n, self.c = len(idxs), x.shape[1]
        self.value = np.mean(y[idxs])
```
