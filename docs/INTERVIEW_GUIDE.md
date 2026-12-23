# Interview guide

## 30-second introduction
"I built a fraud detection app on 284,807 card transactions where only 492 were fraud. I compared
three models with cross-validation using PR-AUC, chose a Random Forest, and deployed it with Streamlit.
On unseen data it caught 69 of 95 frauds with 4 false alarms."

## Code walkthrough
| File | What it does | Point to mention |
|---|---|---|
| `src/config.py` | Paths, column names, random seed | One place to change settings |
| `src/data.py` `validate` | Checks columns, blanks, text, negatives | Used by both training and the app |
| `src/data.py` `load_training_data` | Drops duplicates, returns X and y | Outliers are kept on purpose |
| `src/data.py` `add_features` | Hour and LogAmount | Tested, not selected |
| `src/train.py` `make_pipeline` | Features, scaling, model | Prevents data leakage |
| `src/train.py` `main` step 1 | Cross-validates three models | Test set not touched |
| step 2 | `RandomizedSearchCV`, 6 combinations | Cheaper than a full grid |
| step 3 | Threshold from out-of-fold predictions, best F1 | Not chosen on test data |
| step 4 | Precision, recall, F1, PR-AUC | Final check |
| step 5 | Permutation importance | Score drop when one column is shuffled |
| `src/predict.py` | Score and decision | Separate from the UI |
| `app.py` | Single check, batch upload, dashboard | `st.cache_resource` loads the model once |

## Questions and answers
1. **Why is accuracy misleading?** Only about 0.17% is fraud, so predicting all genuine is about 99.8% accurate.
2. **Precision vs recall?** Precision: how many flags were really fraud (0.945). Recall: how many frauds were caught (0.726).
3. **Why PR-AUC?** It focuses on the rare fraud class across all thresholds.
4. **Why a stratified split?** It keeps the fraud ratio the same in train and test.
5. **How did you handle imbalance?** `class_weight="balanced"`, so fraud mistakes cost more, plus threshold choice.
6. **Why not SMOTE?** Class weights are simpler. I have not compared the two.
7. **Why did Random Forest beat one tree?** It averages many different trees, which reduces variance.
8. **Is it overfitting?** Yes, to a degree: about 0.99 on training and 0.81 on test. Next I would try stronger limits, judged by CV.
9. **What is data leakage and how did you avoid it?** Test information reaching training. I removed duplicates, split first and used a pipeline.
10. **Why is scaling there for a forest?** Trees don't need it. It is there for Logistic Regression in the shared pipeline.
11. **Why is the threshold 0.748, not 0.5?** It gave the best F1 on training predictions. A bank would choose it from the cost of each mistake.
12. **What are V1–V28?** Anonymised PCA components. V4, V14 and V12 matter most, but their meaning is unknown.
13. **Is the score a probability?** Not reliably, because class weights distort it. Calibration would be needed.
14. **What would you do before production?** Time-based validation, monitoring, retraining, an API, and access control.
15. **A limitation of your preprocessing?** PCA was applied by the data publisher before my split, and I can't redo it.

16. **Would it work on future transactions?** In a time-based check recall was 0.676 against 0.726 on the random split, so I would expect somewhat lower recall and would monitor it.
17. **How did you test the project?** Automated tests cover feature creation, bad input, model scores and an app prediction.

## Resume bullets (use after you have run and understood the project)
- Built a credit card fraud detection pipeline in Python and Scikit-learn on 284,807 transactions with severe class imbalance (492 frauds).
- Compared Logistic Regression, Decision Tree and Random Forest using stratified cross-validation and PR-AUC, with randomised hyperparameter search.
- Achieved 0.945 precision and 0.726 recall on held-out test data with a tuned Random Forest and a threshold chosen on training data.
- Developed a Streamlit app with single and batch scoring, input validation and a model performance dashboard.

After deploying on Render, you can change the last bullet to say "Developed and deployed".
