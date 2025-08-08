# Sprint 9 - Project: Plan Classification - Megaline

This project applies knowledge to a real-world case study: developing a classification model to recommend mobile plans.

---

## Project Description

Megaline wants its customers to migrate from legacy plans to its new plans: **Smart** and **Ultra**. The goal is to build a classification model that recommends the most suitable plan for each customer based on their monthly behavior.

---

## Data

- **File:** `users_behavior.csv`

- **Column descriptions:**
  - `calls`: number of calls
  - `minutes`: total call duration (minutes)
  - `messages`: number of text messages
  - `mb_used`: Internet traffic used (MB)
  - `is_ultra`: current plan (1 = Ultra, 0 = Smart)

---

## Project Instructions

1. **Data loading and exploration**
   - Reading the CSV file
   - Initial exploratory analysis

2. **Data segmentation**
   - Division into training, validation, and test sets
   - Justification of the size of each set

3. **Model training**
   - Testing of multiple classification algorithms
   - Hyperparameter tuning
   - Evaluation with accuracy metrics

4. **Final evaluation**
   - Validating the model with the test set
   - Comparing results
   - Sanity testing to verify robustness

---

## Results

- **Models tested:** (Random Forest, Decision Tree, Logistic Regression)
- **Best model:** (Logistic Regression)
- **Accuracy achieved:** `0.75`

---

## Checklist

This project was developed following the established criteria:

- Data reading and exploration
- Proper segmentation of sets
- Evaluation of models and hyperparameters
- Accuracy and sanity testing
- Clean and structured code

---

## Tools

- Python
- Pandas
- Sklearn