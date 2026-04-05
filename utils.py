
import json
import pandas as pd
from typing import Tuple, Dict, List
from sklearn.model_selection import train_test_split

DEFAULT_TARGET = "dropout"

def load_data(path: str, target: str = DEFAULT_TARGET) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset. Found: {list(df.columns)}")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def infer_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    cat = [c for c in df.columns if df[c].dtype == 'object']
    num = [c for c in df.columns if c not in cat]
    return {"categorical": cat, "numerical": num}
