Time limit per run: 60 s. Training on CPU, Gloo. PyTorch 2.16.0+cu132, Python 3.12.16, Linux 4.19.0-gvisor (x86_64), unknown.

| Case | Ranks | Tool | Found? | Seconds | Rank named | Cause (whyhang) | Outcome |
|---|---|---|---|---|---|---|---|
| case_a_custom_sampler | 4 | PyTorch normal | no | 8.0 | - | - | exited with errors [1, 1, 1, -6]: [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:545] Read error [127.0.0.1]:401: Connection reset by peer. This is typically caused by a remote worker hanging or bugs in the application. Check the logs of the remote worker before reporting an error. GLHF! 🏖️ |
| case_a_custom_sampler | 4 | PyTorch detail-ddp | no | 6.2 | - | - | PyTorch crashed (segmentation fault) |
| case_a_custom_sampler | 4 | PyTorch detail-ar | yes | 6.8 | 3 (correct); votes rank 0: 1, rank 3: 3 | - | mismatch reported by 4 of 4 ranks |
| case_a_custom_sampler | 4 | whyhang | yes | 3.7 | [3] (correct) | custom_sampler | exit code 1 (problem) |
| case_b_stream_ends_early | 4 | PyTorch normal | no | 7.7 | - | - | exited with errors [1, 1, -6, 1]: [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:561] Connection closed by peer [127.0.0.1]:12260. This is typically caused by a remote worker crashing. Check the logs of the remote worker before reporting an error. GLHF! 🏖️ |
| case_b_stream_ends_early | 4 | PyTorch detail-ddp | no | 6.4 | - | - | PyTorch crashed (segmentation fault) |
| case_b_stream_ends_early | 4 | PyTorch detail-ar | yes | 6.8 | 2 (correct); votes rank 0: 1, rank 2: 3 | - | mismatch reported by 4 of 4 ranks |
| case_b_stream_ends_early | 4 | whyhang | yes | 3.5 | [2] (correct) | iterable_dataset | exit code 1 (problem) |
| case_c_different_data_size | 4 | PyTorch normal | no | 7.7 | - | - | exited with errors [1, -6, 1, 1]: [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:561] Connection closed by peer [127.0.0.1]:36936. This is typically caused by a remote worker crashing. Check the logs of the remote worker before reporting an error. GLHF! 🏖️ |
| case_c_different_data_size | 4 | PyTorch detail-ddp | no | 6.2 | - | - | PyTorch crashed (segmentation fault) |
| case_c_different_data_size | 4 | PyTorch detail-ar | yes | 6.3 | 1 (correct); votes rank 0: 1, rank 1: 3 | - | mismatch reported by 4 of 4 ranks |
| case_c_different_data_size | 4 | whyhang | yes | 3.4 | [1] (correct) | different_data | exit code 1 (problem) |
| case_d_different_operations | 4 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 1, 2, 3] still running at the time limit |
| case_d_different_operations | 4 | PyTorch detail-ddp | no | 5.9 | - | - | PyTorch crashed (segmentation fault) |
| case_d_different_operations | 4 | PyTorch detail-ar | yes | 6.6 | 0 (correct); votes rank 0: 3, rank 1: 1 | - | mismatch reported by 4 of 4 ranks |
| case_d_different_operations | 4 | whyhang | no | 3.2 | - | - | exit code 0 (ok) |
| report_1_parquet_files_per_worker | 4 | PyTorch normal | no | 8.7 | - | - | exited with errors [1, 1, 1, -6]: [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:545] Read error [127.0.0.1]:14698: Connection reset by peer. This is typically caused by a remote worker hanging or bugs in the application. Check the logs of the remote worker before reporting an error. GLHF! 🏖 |
| report_1_parquet_files_per_worker | 4 | PyTorch detail-ddp | no | 6.2 | - | - | PyTorch crashed (segmentation fault) |
| report_1_parquet_files_per_worker | 4 | PyTorch detail-ar | yes | 7.2 | unclear (tie); votes rank 0: 2, rank 2: 2 | - | mismatch reported by 4 of 4 ranks |
| report_1_parquet_files_per_worker | 4 | whyhang | yes | 6.8 | [2, 3] (correct) | iterable_dataset | exit code 1 (problem) |
| report_2_tar_files_by_rank | 2 | PyTorch normal | no | 6.2 | - | - | exited with errors [1, -6]: [rank0]: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:545] Read error [127.0.0.1]:34459: Connection reset by peer. This is typically caused by a remote worker hanging or bugs in the application. Check the logs of the remote worker before reporting an error. GLHF! 🏖 |
| report_2_tar_files_by_rank | 2 | PyTorch detail-ddp | no | 4.7 | - | - | PyTorch crashed (segmentation fault) |
| report_2_tar_files_by_rank | 2 | PyTorch detail-ar | yes | 7.3 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_2_tar_files_by_rank | 2 | whyhang | yes | 3.0 | [1] (correct) | iterable_dataset | exit code 1 (problem) |
| report_3_split_dataset_by_node | 2 | PyTorch normal | no | 60.0 | - | - | frozen: ranks [0, 1] still running at the time limit |
| report_3_split_dataset_by_node | 2 | PyTorch detail-ddp | no | 5.4 | - | - | PyTorch crashed (segmentation fault) |
| report_3_split_dataset_by_node | 2 | PyTorch detail-ar | yes | 4.9 | unclear (tie); votes rank 0: 1, rank 1: 1 | - | mismatch reported by 2 of 2 ranks |
| report_3_split_dataset_by_node | 2 | whyhang | yes | 2.7 | [1] (correct) | iterable_dataset | exit code 1 (problem) |
| report_4_skipped_faulty_samples | 8 | PyTorch normal | no | 9.6 | - | - | exited with errors [-6, 1, -6, 1, 1, 1, 1, 1]: Fatal Python error: Aborted |
| report_4_skipped_faulty_samples | 8 | PyTorch detail-ddp | no | 7.1 | - | - | PyTorch crashed (segmentation fault) |
| report_4_skipped_faulty_samples | 8 | PyTorch detail-ar | yes | 7.3 | 0 (correct); votes rank 0: 6, rank 1: 2 | - | mismatch reported by 8 of 8 ranks |
| report_4_skipped_faulty_samples | 8 | whyhang | yes | 4.0 | [0, 2] (correct) | iterable_dataset | exit code 1 (problem) |
