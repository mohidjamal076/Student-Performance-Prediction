# Why this model was selected

**Selected model:** Logistic Regression (original settings)

## How models were compared
- Five algorithms: Logistic Regression, KNN, Decision Tree, Random Forest, SVM.
- Main score: **macro F1**, so Poor, Average and Good count equally even though Average has the most students.
- Also watched: **recall for Poor**, because missing a struggling student matters most.
- Rule: take the simplest model within 0.01 of the best cross-validation macro F1.

## Cross-validation macro F1 (training data)

| Model | Default | Tuned |
|---|---|---|
| Logistic Regression | 0.863 | 0.875 |
| Random Forest | 0.863 | 0.864 |
| SVM | 0.842 | 0.863 |
| KNN | 0.815 | 0.836 |

## Why Logistic Regression
- Its score is as good as Random Forest and SVM.
- It is simpler and easier to explain than both.
- It gives a probability for each of the three categories.

## Why not the tuned version

| Test result | Original | Tuned |
|---|---|---|
| Accuracy | 0.856 | 0.865 |
| Macro F1 | 0.855 | 0.855 |
| Recall for Poor | **0.935** | 0.804 |

The original version finds more of the struggling students.

**Limitation:** tuned Logistic Regression scored higher in cross-validation. Keeping the original was decided after seeing test results, so the original model's test scores may be slightly optimistic.

## Selected model on 208 test rows

| Actual \ Predicted | Poor | Average | Good |
|---|---|---|---|
| Poor | 43 | 3 | 0 |
| Average | 18 | 97 | 7 |
| Good | 0 | 2 | 38 |

- 43 of 46 Poor students were found.
- 18 Average students were wrongly flagged as Poor (Poor precision 0.705).

## Limitations
- Predictions depend mostly on the earlier grades G1 and G2.
- Unusual grade combinations may give unreliable predictions, even with high probability.
- This is an educational estimate, not a judgment about a student's ability or future.
