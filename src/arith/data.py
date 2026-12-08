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


def held_out_expressions(data_dir):
    """Every val/test expression plus generated eval sets: never train on these."""
    import glob
    import os
    held = set(load_split(data_dir, "validation")["expression"])
    for path in [os.path.join(data_dir, "test.csv")] + glob.glob(os.path.join(data_dir, "synth_eval_*.csv")):
        if os.path.exists(path):
            held |= set(pd.read_csv(path)["expression"])
    return held
