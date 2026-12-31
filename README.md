# Does this person earn over $50,000 a year?

A short census form in, a stamp with the answer out. Three models vote and a fourth one weighs the votes (stacking).

| Tested on 15,216 unseen people | Always "under" | Education only | Stacking |
|---|---|---|---|
| Right answers | 75.2% | 77.0% | **85.8%** |
| AUC | 50 | 71.2 | **91.6** |

LightGBM alone reaches 91.6, the same as the stack: the three models make the same mistakes.

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To train again, run the tests or open the notebook:

```bash
pip install -r requirements-train.txt
python train/train.py            # downloads the data into data/raw
pytest
```

## Data

UCI Adult (1994 US census survey), CC BY 4.0, https://archive.ics.uci.edu/dataset/2/adult. The authors' test file is the test.
Sex, race, country and "relationship" (husband / wife) are not used.

## Limits

1994 wages and jobs. For learning, not for decisions about real people.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/income-prediction
