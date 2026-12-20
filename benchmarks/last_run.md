Time limit per run: 60 s. PyTorch 2.16.0, Python 3.12.14, macOS 26.5.1 (arm64), Apple M5.

| Case | Tool | Found? | Seconds | Rank named | Outcome |
|---|---|---|---|---|---|
| case_a_custom_sampler | PyTorch normal | no | 60.0 | - | frozen: ranks [0, 1, 2] still running at the time limit; ranks [3] had exited with an error |
| case_a_custom_sampler | PyTorch detail-ddp | no | 1.6 | - | PyTorch crashed (segmentation fault) |
| case_a_custom_sampler | PyTorch detail-ar | yes | 1.9 | 3 (correct) | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | whyhang | yes | 0.6 | [3] (correct) | exit code 1 (problem) |
| case_b_stream_ends_early | PyTorch normal | no | 60.1 | - | frozen: ranks [0, 1, 3] still running at the time limit; ranks [2] had exited with an error |
| case_b_stream_ends_early | PyTorch detail-ddp | no | 1.5 | - | PyTorch crashed (segmentation fault) |
| case_b_stream_ends_early | PyTorch detail-ar | yes | 1.9 | 2 (correct) | mismatch reported by 4 of 4 ranks |
| case_b_stream_ends_early | whyhang | yes | 0.6 | [2] (correct) | exit code 1 (problem) |
| case_c_different_data_size | PyTorch normal | no | 60.0 | - | frozen: ranks [0, 2, 3] still running at the time limit; ranks [1] had exited with an error |
| case_c_different_data_size | PyTorch detail-ddp | no | 1.7 | - | PyTorch crashed (segmentation fault) |
| case_c_different_data_size | PyTorch detail-ar | yes | 1.5 | 1 (correct) | mismatch reported by 4 of 4 ranks |
| case_c_different_data_size | whyhang | yes | 0.6 | [1] (correct) | exit code 1 (problem) |
| case_d_different_operations | PyTorch normal | no | 60.0 | - | frozen: ranks [0, 1, 2, 3] still running at the time limit |
| case_d_different_operations | PyTorch detail-ddp | no | 1.6 | - | PyTorch crashed (segmentation fault) |
| case_d_different_operations | PyTorch detail-ar | yes | 1.5 | 0 (correct) | mismatch reported by 4 of 4 ranks |
| case_d_different_operations | whyhang | no | 0.6 | - | exit code 0 (ok) |
