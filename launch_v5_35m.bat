@echo off
cd /d C:\Users\user\BTT
python -u train_universe_v5.py --resume checkpoints/universe_v5_1b_moe.pt --time_budget_s 2100 --batch_size 4 --grad_accum 1 --seq_len 1024 --lr 1.2e-4 > C:\Users\user\BTT\run.log 2>&1
