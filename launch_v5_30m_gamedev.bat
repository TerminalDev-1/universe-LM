@echo off
cd /d C:\Users\user\BTT
python -u train_universe_v5.py --resume checkpoints/universe_v5_1b_moe.pt --time_budget_s 1800 --batch_size 2 --grad_accum 2 --seq_len 2048 --lr 1.0e-4 > C:\Users\user\BTT\run.log 2>&1
