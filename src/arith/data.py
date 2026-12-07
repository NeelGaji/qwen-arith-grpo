import pandas as pd

DIFFICULTIES = ("easy", "medium", "hard")


def load_split(data_dir: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(f"{data_dir}/{split}.csv")
    need = {"id", "expression", "difficulty"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{split}.csv missing columns {missing}")
    if "answer" in df.columns:
        df["answer"] = df["answer"].astype(int)
    return df
