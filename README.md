# AI Data Quality

A Streamlit app for checking and cleaning CSV files. It uses pandas to find missing values and duplicates, and scikit-learn to flag unusual rows for review.

## Setup

Open PowerShell in the project folder. With Python 3.12 installed, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## How to use

1. Upload a CSV or load the demo dataset.
2. Open **Data Issues** to see which rows need attention.
3. Under **AI Repair**, choose **Show rule-based repairs** and select the fixes you want.
4. Apply the changes and download the cleaned CSV. The original file stays unchanged.

If you have Ollama running with a supported model such as `llama3.2:3b`, you can also select **Generate AI Repair Plan** for suggestions.

## Tests

```powershell
python -m unittest discover -s tests
```
