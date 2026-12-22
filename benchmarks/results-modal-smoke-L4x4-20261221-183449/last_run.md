Time limit per run: 120 s. Training on NVIDIA L4, NCCL 2.32.3. PyTorch 2.16.0+cu132, Python 3.12.16, Linux 4.19.0-gvisor (x86_64), unknown.

| Case | Ranks | Tool | Found? | Seconds | Rank named | Cause (whyhang) | Outcome |
|---|---|---|---|---|---|---|---|
| case_a_custom_sampler | 4 | PyTorch normal | no | 120.0 | - | - | frozen: ranks [0, 1, 2, 3] still running at the time limit |
| case_a_custom_sampler | 4 | PyTorch detail-ddp | yes | 10.7 | 3 (correct); votes rank 0: 1, rank 3: 3 | - | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | 4 | PyTorch detail-ar | yes | 8.2 | 3 (correct); votes rank 0: 1, rank 3: 3 | - | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | 4 | whyhang | yes | 3.3 | [3] (correct) | custom_sampler | exit code 1 (problem) |
