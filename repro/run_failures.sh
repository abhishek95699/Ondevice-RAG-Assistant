#!/usr/bin/env bash
set -euo pipefail
python -c "import pandas as pd; df=pd.read_csv('data/eval/run_hybrid.csv'); print('--- Verify Reason Counts ---'); print(df['verify_reason'].value_counts()); print('\n--- Failed Rows ---'); print(df[df['task_correct']==False][['id','difficulty','expected_answerable','abstained','grounded','verify_reason','cited_pages','retrieved_pages']].to_string(index=False))"
