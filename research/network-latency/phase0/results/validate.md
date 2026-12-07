RTT added by the proxy: 50 ms. slope = (ms per unit at that RTT - at 0) / RTT.

| Case | B in-process | B over TLS | ms/unit at 0 | ms/unit at RTT | slope (measured B) |
|---|---:|---:|---:|---:|---:|
| basic:capture_read_every_step | 1 | 1 | 0.5 | 51.2 | 1.01 |
| basic:capture_read_every_20 | 0.05 | 0.05 | 0.4 | 2.9 | 0.05 |
| basic:capture_fetch_async | 0 | 0 | 0.5 | 25.6 | 0.50 |
| library_probe:gradscaler_sgd | 1 | 1 | 3.7 | 54.4 | 1.01 |
| library_probe:nan_guard_isnan_or_isinf | 2 | 2 | 2.7 | 104.6 | 2.04 |
| shapes:bool_mask_index | 3 | 3 | 3.8 | 156.0 | 3.04 |
| shapes:unique | 1 | 1 | 2.9 | 53.7 | 1.02 |
| torchvision_ref:fp32 | 3 | 3 | 7.6 | 159.5 | 3.04 |
| nanogpt_loop:bf16_log1 | 1 | 1 | 50.8 | 100.5 | 0.99 |
| hf_trainer:defaults | 3.2 | 3.2 | 23.2 | 186.9 | 3.27 |
| hf_trainer:nan_filter_off | 1.2 | 1.2 | 25.5 | 86.6 | 1.22 |
| lightning_fit:log_prog_bar | 2 | 2 | 5.5 | 107.3 | 2.04 |
| lightning_fit:log_defaults | 0 | 0 | 3.7 | 3.3 | -0.01 |
| hf_generate:hf_greedy | 3.17 | 3.17 | 6.8 | 167.7 | 3.22 |
| rl_reinforce:sample_on_server | 5 | 5 | 6.1 | 260.9 | 5.09 |
| rl_reinforce:sample_on_server_no_validate | 1 | 1 | 4.7 | 55.3 | 1.01 |
