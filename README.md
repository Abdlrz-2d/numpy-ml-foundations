# Machine Learning from Scratch

Fit linear and logistic regression with vectorized batch gradient descent.

## Quick start

Use Python 3.12 from the repository root. A virtual environment is recommended.

```sh
python -m pip install -r requirements.txt
python app.py
python -m unittest -v
```


## How it works

LinearModel.fit learns feature scaling on training rows only. Squared error and binary cross-entropy share a gradient structure. Binary predict returns probabilities.

See [app.py](app.py) for `LinearModel.fit` and [test_app.py](test_app.py) for the 3 tests.

## Reference run

Synthetic regression MAE 0.1462 and binary accuracy 0.99 on 100 held-out rows.

## Scope

Linear decision boundaries only. No regularization or automatic stopping.
