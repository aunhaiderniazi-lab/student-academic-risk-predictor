# Student Academic Risk Predictor

A Streamlit app that estimates whether a student is likely to pass or is at risk of failing.

The data is synthetic: 500 made-up students, generated in the code. I used synthetic data because real student records are private.

Built for the Introduction to Data Science Lab (IET 3082), Foundation University Islamabad (FUSST).

## What it does

- Cleans the data: 3% of two columns are blanked out on purpose, and the median fills them in.
- Compares Logistic Regression with Random Forest using 5-fold cross-validation on the training data.
- Scores the at-risk class (F1), because missing an at-risk student is the bigger mistake.
- Shows a dashboard with a predictor tab and an analysis tab.

## Results (from my run, random seed 42)

- Winner: Logistic Regression
- Cross-validation F1 (at-risk): LR 0.669, RF 0.551
- Test set (100 students): F1 0.679, recall 0.783, precision 0.600, accuracy 0.830

## Limitations

- The labels come from a formula, so the model mostly learns that formula. These results show the pipeline works. They do not show how well it would predict real students.
- The test set is small, so the scores change with the random seed.
- Precision is low (0.60), so many students are flagged who would pass.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

## What I found hardest

[Aun: 2-3 lines in your own words.]

## Author

Aun Haider Niazi, BS Information Engineering Technology, Foundation University Islamabad (FUSST)
