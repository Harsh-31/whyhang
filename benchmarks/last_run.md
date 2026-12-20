Time limit per run: 60 s. PyTorch 2.16.0, Python 3.12.14, macOS 26.5.1 (arm64), Apple M5.

| Case | Ranks | Tool | Found? | Seconds | Rank named | Cause (whyhang) | Outcome |
|---|---|---|---|---|---|---|---|
| case_a_custom_sampler | 4 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 1, 2] still running at the time limit; ranks [3] had exited with an error |
| case_a_custom_sampler | 4 | PyTorch detail-ddp | no | 1.6 | - | - | PyTorch crashed (segmentation fault) |
| case_a_custom_sampler | 4 | PyTorch detail-ar | yes | 1.5 | 3 (correct); votes rank 0: 1, rank 3: 3 | - | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | 4 | whyhang | yes | 0.6 | [3] (correct) | custom_sampler | exit code 1 (problem) |
| case_b_stream_ends_early | 4 | PyTorch normal | no | 60.1 | - | - | frozen: ranks [0, 1, 3] still running at the time limit; ranks [2] had exited with an error |
| case_b_stream_ends_early | 4 | PyTorch detail-ddp | no | 1.5 | - | - | PyTorch crashed (segmentation fault) |
| case_b_stream_ends_early | 4 | PyTorch detail-ar | yes | 2.3 | 2 (correct); votes rank 0: 1, rank 2: 3 | - | mismatch reported by 4 of 4 ranks |
| case_b_stream_ends_early | 4 | whyhang | yes | 0.7 | [2] (correct) | iterable_dataset | exit code 1 (problem) |
| case_c_different_data_size | 4 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 2, 3] still running at the time limit; ranks [1] had exited with an error |
| case_c_different_data_size | 4 | PyTorch detail-ddp | no | 1.5 | - | - | PyTorch crashed (segmentation fault) |
| case_c_different_data_size | 4 | PyTorch detail-ar | yes | 1.7 | 1 (correct); votes rank 0: 1, rank 1: 3 | - | mismatch reported by 4 of 4 ranks |
| case_c_different_data_size | 4 | whyhang | yes | 0.5 | [1] (correct) | different_data | exit code 1 (problem) |
| case_d_different_operations | 4 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 1, 2, 3] still running at the time limit |
| case_d_different_operations | 4 | PyTorch detail-ddp | no | 1.5 | - | - | PyTorch crashed (segmentation fault) |
| case_d_different_operations | 4 | PyTorch detail-ar | yes | 1.7 | 0 (correct); votes rank 0: 3, rank 1: 1 | - | mismatch reported by 4 of 4 ranks |
| case_d_different_operations | 4 | whyhang | no | 0.6 | - | - | exit code 0 (ok) |
| report_1_parquet_files_per_worker | 4 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 1, 2] still running at the time limit; ranks [3] had exited with an error |
| report_1_parquet_files_per_worker | 4 | PyTorch detail-ddp | no | 1.3 | - | - | PyTorch crashed (segmentation fault) |
| report_1_parquet_files_per_worker | 4 | PyTorch detail-ar | yes | 12.7 | unclear (tie); votes rank 0: 2, rank 2: 2 | - | mismatch reported by 4 of 4 ranks |
| report_1_parquet_files_per_worker | 4 | whyhang | yes | 13.6 | [2, 3] (correct) | iterable_dataset | exit code 1 (problem) |
| report_2_tar_files_by_rank | 2 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [1] still running at the time limit; ranks [0] had exited with an error |
| report_2_tar_files_by_rank | 2 | PyTorch detail-ddp | no | 1.1 | - | - | PyTorch crashed (segmentation fault) |
| report_2_tar_files_by_rank | 2 | PyTorch detail-ar | yes | 2.3 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_2_tar_files_by_rank | 2 | whyhang | yes | 0.5 | [1] (correct) | iterable_dataset | exit code 1 (problem) |
| report_3_split_dataset_by_node | 2 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 1] still running at the time limit |
| report_3_split_dataset_by_node | 2 | PyTorch detail-ddp | no | 1.1 | - | - | PyTorch crashed (segmentation fault) |
| report_3_split_dataset_by_node | 2 | PyTorch detail-ar | yes | 1.1 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_3_split_dataset_by_node | 2 | whyhang | yes | 0.5 | [1] (correct) | iterable_dataset | exit code 1 (problem) |
| report_4_skipped_faulty_samples | 8 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [1, 3, 4, 5, 6, 7] still running at the time limit; ranks [0, 2] had exited with an error |
| report_4_skipped_faulty_samples | 8 | PyTorch detail-ddp | no | 2.7 | - | - | PyTorch crashed (segmentation fault) |
| report_4_skipped_faulty_samples | 8 | PyTorch detail-ar | yes | 2.2 | 0 (correct); votes rank 0: 6, rank 1: 2 | - | mismatch reported by 8 of 8 ranks |
| report_4_skipped_faulty_samples | 8 | whyhang | yes | 0.8 | [0, 2] (correct) | iterable_dataset | exit code 1 (problem) |
