"""Small supervised router. Training uses labeled prompts."""
from copy import deepcopy
from functools import lru_cache
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

VECTORS = HashingVectorizer(analyzer="char_wb", ngram_range=(3,5), n_features=16384,
                            alternate_sign=False)
SEED = {
    "small": ["Explain duplicates", "Explain missing data", "Explain a null value",
              "Define a primary key", "What is an outlier", "What is IQR",
              "Summarize this report", "Brief overview of quality", "Describe data types",
              "Give a short definition", "List the columns", "Summarize missing values",
              "Why are duplicates harmful", "Explain anomalies simply", "What does validity mean"],
    "large": ["Plan repairs", "Create a repair plan", "Detect cross-column constraints",
              "Compare alternative corrections", "Reason about date relationships",
              "Design a cleaning workflow", "Recalculate inconsistent totals",
              "Investigate contradictions across fields", "Choose safe repairs for these issues",
              "Evaluate risk and propose fixes", "Validate a proposed plan", "Audit the repair plan",
              "Compare multiple datasets", "Resolve conflicting constraints", "Find root causes"]
}
@lru_cache(maxsize=1)
def base():
    rows = [(p,label) for label, prompts in SEED.items() for p in prompts]
    return SGDClassifier(loss="log_loss",random_state=42,alpha=.001,max_iter=300).fit(
        VECTORS.transform([p for p,_ in rows]),[label for _,label in rows])


def tune(model, examples):
    if not 1 <= len(examples) <= 500:
        raise ValueError("Supply 1–500 examples.")
    for prompt,label in examples:
        if not isinstance(prompt,str) or not 1 <= len(prompt.strip()) <= 1500 or label not in SEED:
            raise ValueError("Each prompt needs 1–1500 characters and tier small or large.")
    updated = deepcopy(model)
    x = VECTORS.transform([p for p,_ in examples])
    y = [label for _,label in examples]
    for _ in range(6):
        updated.partial_fit(x,y)
    return updated


def probability(model,prompt):
    return float(model.predict_proba(VECTORS.transform([prompt]))[0,list(model.classes_).index("large")])
