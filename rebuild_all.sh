#!/bin/bash
echo "Starting completely fresh rebuild..." > logs/rebuild.out

echo "1. Training Model A on Full Dataset..." >> logs/rebuild.out
python3 -m src.model_a_train --rows 0 --val-rows 0 --max-features 5000 --ohe-vocab-size 2500 >> logs/rebuild.out 2>&1

echo "2. Training Model B on Full Dataset..." >> logs/rebuild.out
python3 -m src.model_b_train --distractor-rows 999999 --hint-rows 999999 --max-vocab 2500 >> logs/rebuild.out 2>&1

echo "3. Running Full Evaluation..." >> logs/rebuild.out
python3 -m src.evaluate --samples 200 --split test --model all >> logs/rebuild.out 2>&1

echo "4. Restarting UI..." >> logs/rebuild.out
nohup streamlit run ui/app.py > logs/streamlit.out 2>&1 &
echo "Done!" >> logs/rebuild.out
