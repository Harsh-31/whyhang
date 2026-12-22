# whyhang's batch counts vs. the real runs: results-modal-smoke-L4x4-20261221-183449

Real steps: from `rank R: epoch 0 done after N steps` in the normal PyTorch run
(one step per batch).

| Case | Rank | whyhang batches | Real steps | Match |
|---|---|---|---|---|
| case_a_custom_sampler | 0 | 8 | 8 | yes |
| case_a_custom_sampler | 1 | 8 | 8 | yes |
| case_a_custom_sampler | 2 | 8 | 8 | yes |
| case_a_custom_sampler | 3 | 7 | 7 | yes |

Matched 4 of 4 ranks whose real count is in the logs. 0 ranks froze before reaching the end of their data, so their real count is not known; whyhang had said 0 of them have more batches than the shortest rank.
