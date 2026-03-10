import shared_assets
from shared_assets import score_res_file
import os
from shared_assets import init_output_files, append_prompt, append_config, append_res
import pandas as pd
import json

base_dir = os.path.dirname(os.path.abspath(__file__))
prompt_path, config_path, res_path, res_score_path = init_output_files(base_dir, clear=False)

score_res_file(res_path, res_score_path)
#


df = pd.read_json(res_score_path, lines=True)
df["rougeL"] = df["score"].apply(lambda s: s.get("rougeL", None)).astype(float)
print(df["rougeL"].describe())
df["gen_key"] = df["generation_config"].apply(lambda d: json.dumps(d, ensure_ascii=False, sort_keys=True))


group_cols = ["experiment", "shot_num", "cot_type", "gen_key"]


agg = (
    df.groupby(group_cols, dropna=False)
      .agg(
          n=("rougeL", "size"),
          total_score=("rougeL", "sum"),
          avg_score=("rougeL", "mean"),
      )
      .reset_index()
)
print(agg)