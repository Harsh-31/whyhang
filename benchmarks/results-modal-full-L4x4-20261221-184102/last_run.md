Time limit per run: 900 s. Training on NVIDIA L4, NCCL 2.32.3. PyTorch 2.16.0+cu132, Python 3.12.16, Linux 4.19.0-gvisor (x86_64), unknown.

- report_4_skipped_faulty_samples: skipped, needs 8 GPUs, this machine has 4

| Case | Ranks | Tool | Found? | Seconds | Rank named | Cause (whyhang) | Outcome |
|---|---|---|---|---|---|---|---|
| case_a_custom_sampler | 4 | PyTorch normal | no | 612.3 | - | - | finished without any error |
| case_a_custom_sampler | 4 | PyTorch detail-ddp | yes | 10.4 | 3 (correct); votes rank 0: 1, rank 3: 3 | - | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | 4 | PyTorch detail-ar | yes | 8.8 | 3 (correct); votes rank 0: 1, rank 3: 3 | - | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | 4 | whyhang | yes | 3.7 | [3] (correct) | custom_sampler | exit code 1 (problem) |
| case_b_stream_ends_early | 4 | PyTorch normal | no | 611.9 | - | - | finished without any error |
| case_b_stream_ends_early | 4 | PyTorch detail-ddp | yes | 11.3 | 2 (correct); votes rank 0: 1, rank 2: 3 | - | mismatch reported by 4 of 4 ranks |
| case_b_stream_ends_early | 4 | PyTorch detail-ar | yes | 9.6 | 2 (correct); votes rank 0: 1, rank 2: 3 | - | mismatch reported by 4 of 4 ranks |
| case_b_stream_ends_early | 4 | whyhang | yes | 3.8 | [2] (correct) | iterable_dataset | exit code 1 (problem) |
| case_c_different_data_size | 4 | PyTorch normal | no | 900.0 | - | - | frozen: ranks [1] still running at the time limit |
| case_c_different_data_size | 4 | PyTorch detail-ddp | yes | 11.2 | 1 (correct); votes rank 0: 1, rank 1: 3 | - | mismatch reported by 4 of 4 ranks |
| case_c_different_data_size | 4 | PyTorch detail-ar | yes | 8.6 | 1 (correct); votes rank 0: 1, rank 1: 3 | - | mismatch reported by 4 of 4 ranks |
| case_c_different_data_size | 4 | whyhang | yes | 3.1 | [1] (correct) | different_data | exit code 1 (problem) |
| case_d_different_operations | 4 | PyTorch normal | no | 900.0 | - | - | frozen: ranks [0] still running at the time limit |
| case_d_different_operations | 4 | PyTorch detail-ddp | yes | 11.7 | 0 (correct); votes rank 0: 3, rank 1: 1 | - | mismatch reported by 4 of 4 ranks |
| case_d_different_operations | 4 | PyTorch detail-ar | yes | 9.5 | 0 (correct); votes rank 0: 3, rank 1: 1 | - | mismatch reported by 4 of 4 ranks |
| case_d_different_operations | 4 | whyhang | no | 3.4 | - | - | exit code 0 (ok) |
| report_1_parquet_files_per_worker | 4 | PyTorch normal | no | 623.6 | - | - | exited with errors [-6, -6, 0, 0]: Fatal Python error: Aborted |
| report_1_parquet_files_per_worker | 4 | PyTorch detail-ddp | yes | 12.3 | unclear (tie); votes rank 0: 2, rank 2: 2 | - | mismatch reported by 4 of 4 ranks |
| report_1_parquet_files_per_worker | 4 | PyTorch detail-ar | yes | 10.6 | unclear (tie); votes rank 0: 2, rank 2: 2 | - | mismatch reported by 4 of 4 ranks |
| report_1_parquet_files_per_worker | 4 | whyhang | yes | 8.0 | [2, 3] (correct) | iterable_dataset | exit code 1 (problem) |
| report_2_tar_files_by_rank | 2 | PyTorch normal | no | 900.0 | - | - | frozen: ranks [1] still running at the time limit; ranks [0] had exited with an error |
| report_2_tar_files_by_rank | 2 | PyTorch detail-ddp | yes | 11.7 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_2_tar_files_by_rank | 2 | PyTorch detail-ar | yes | 9.7 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_2_tar_files_by_rank | 2 | whyhang | yes | 3.1 | [1] (correct) | iterable_dataset | exit code 1 (problem) |
| report_3_split_dataset_by_node | 2 | PyTorch normal | no | 900.0 | - | - | frozen: ranks [1] still running at the time limit |
| report_3_split_dataset_by_node | 2 | PyTorch detail-ddp | yes | 10.3 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_3_split_dataset_by_node | 2 | PyTorch detail-ar | yes | 8.9 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_3_split_dataset_by_node | 2 | whyhang | yes | 3.2 | [1] (correct) | iterable_dataset | exit code 1 (problem) |
