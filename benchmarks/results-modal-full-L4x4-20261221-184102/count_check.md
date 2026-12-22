# whyhang's batch counts vs. the real runs: results-modal-full-L4x4-20261221-184102

Real steps: from `rank R: epoch 0 done after N steps` in the normal PyTorch run
(one step per batch).

| Case | Rank | whyhang batches | Real steps | Match |
|---|---|---|---|---|
| case_a_custom_sampler | 0 | 8 | 8 | yes |
| case_a_custom_sampler | 1 | 8 | 8 | yes |
| case_a_custom_sampler | 2 | 8 | 8 | yes |
| case_a_custom_sampler | 3 | 7 | 7 | yes |
| case_b_stream_ends_early | 0 | 8 | 8 | yes |
| case_b_stream_ends_early | 1 | 8 | 8 | yes |
| case_b_stream_ends_early | 2 | 7 | 7 | yes |
| case_b_stream_ends_early | 3 | 8 | 8 | yes |
| case_c_different_data_size | 0 | 8 | 8 | yes |
| case_c_different_data_size | 1 | 7 | 7 | yes |
| case_c_different_data_size | 2 | 8 | 8 | yes |
| case_c_different_data_size | 3 | 8 | 8 | yes |
| case_d_different_operations | 0 | 8 | 8 | yes |
| case_d_different_operations | 1 | 8 | 8 | yes |
| case_d_different_operations | 2 | 8 | 8 | yes |
| case_d_different_operations | 3 | 8 | 8 | yes |
| report_1_parquet_files_per_worker | 0 | 93 | - | not observed: froze while waiting; whyhang: more batches than the shortest rank |
| report_1_parquet_files_per_worker | 1 | 93 | - | not observed: froze while waiting; whyhang: more batches than the shortest rank |
| report_1_parquet_files_per_worker | 2 | 62 | 62 | yes |
| report_1_parquet_files_per_worker | 3 | 62 | 62 | yes |
| report_2_tar_files_by_rank | 0 | 683 | - | not observed: froze while waiting; whyhang: more batches than the shortest rank |
| report_2_tar_files_by_rank | 1 | 640 | 640 | yes |
| report_3_split_dataset_by_node | 0 | 2 | 2 | yes |
| report_3_split_dataset_by_node | 1 | 1 | 1 | yes |

Matched 21 of 21 ranks whose real count is in the logs. 3 ranks froze before reaching the end of their data, so their real count is not known; whyhang had said 3 of them have more batches than the shortest rank.
