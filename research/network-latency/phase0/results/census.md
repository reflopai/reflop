| Program | Variant | B | Units | Requests/unit | Top sources (count x op at caller) |
|---|---|---|---:|---:|---|
| basic | eager_read_every_step | 1 per step | 40 | 3 | 40x _local_scalar_dense at programs/basic.py:43 one |
| basic | capture_read_every_step | 1 per step | 40 | 2 | 40x _local_scalar_dense at programs/basic.py:43 one |
| basic | capture_read_every_20 | 0.05 per step | 40 | 1.05 | 2x _local_scalar_dense at programs/basic.py:43 one |
| basic | capture_fetch_async | 0 per step | 40 | 2 |  |
| library_probe | sgd_momentum | 0 per step | 40 | 2 |  |
| library_probe | adam | 0 per step | 40 | 2 |  |
| library_probe | adamw | 0 per step | 40 | 2 |  |
| library_probe | adamw_fused | 0 per step | 40 | 2 |  |
| library_probe | adamw_foreach | 0 per step | 40 | 2 |  |
| library_probe | gradscaler_sgd | 1 per step | 40 | 4 | 40x _local_scalar_dense at torch/amp/grad_scaler.py:371 <genexpr> |
| library_probe | gradscaler_adamw | 1 per step | 40 | 4 | 40x _local_scalar_dense at torch/amp/grad_scaler.py:371 <genexpr> |
| library_probe | gradscaler_adamw_fused | 0 per step | 40 | 2 |  |
| library_probe | gradscaler_clip | 1 per step | 40 | 4 | 40x _local_scalar_dense at torch/amp/grad_scaler.py:371 <genexpr> |
| library_probe | clip_grad_norm | 0 per step | 40 | 2 |  |
| library_probe | clip_grad_norm_nonfinite_error | 1 per step | 40 | 4 | 40x _local_scalar_dense at torch/nn/utils/clip_grad.py:109 _get_total_norm |
| library_probe | clip_grad_norm_logged | 1 per step | 40 | 4 | 40x _local_scalar_dense at programs/library_probe.py:67 _clip_logged |
| library_probe | clip_grad_value | 0 per step | 40 | 2 |  |
| library_probe | nan_guard_isfinite | 1 per step | 40 | 3 | 40x _local_scalar_dense at programs/library_probe.py:71 _nan_guard |
| library_probe | nan_guard_isnan_or_isinf | 2 per step | 40 | 5 | 80x _local_scalar_dense at programs/library_probe.py:76 _nan_guard_any |
| library_probe | meter_item | 1 per step | 40 | 2 | 40x _local_scalar_dense at programs/library_probe.py:115 <lambda> |
| library_probe | sched_onecycle | 0 per step | 40 | 2 |  |
| library_probe | sched_cosine_warm | 0 per step | 40 | 2 |  |
| library_probe | sched_plateau_each_step | 1 per step | 40 | 2 | 40x _local_scalar_dense at torch/optim/lr_scheduler.py:1699 step |
| library_probe | lambda_lr_math | 0 per step | 40 | 2 |  |
| shapes | control | 0 per step | 40 | 2 |  |
| shapes | bool_mask_index | 3 per step | 40 | 8 | 80x index.Tensor at programs/shapes.py:42 _bool_mask; 40x index_put at (autograd thread) |
| shapes | ignore_index | 0 per step | 40 | 2 |  |
| shapes | masked_select | 1 per step | 40 | 4.53 | 40x masked_select at programs/shapes.py:50 _masked_select |
| shapes | nonzero | 1 per step | 40 | 4 | 40x nonzero at programs/shapes.py:54 _nonzero |
| shapes | unique | 1 per step | 40 | 8 | 40x _unique2 at torch/overrides.py:1897 handle_torch_function |
| shapes | where_weights | 0 per step | 40 | 2 |  |
| shapes | accuracy_item | 1 per step | 40 | 4 | 40x _local_scalar_dense at programs/shapes.py:69 _accuracy_sum_item |
| shapes | accuracy_on_device | 0 per step | 40 | 2 |  |
| shapes | mlm_bool_mask | 3 per step | 40 | 9.22 | 80x index.Tensor at programs/shapes.py:89 one; 40x index_put at (autograd thread) |
| torchvision_ref | fp32 | 3 per step | 40 | 6 | 40x _local_scalar_dense at programs/torchvision_ref.py:77 one; 40x _local_scalar_dense at programs/torchvision_ref.py:79 one; 40x _local_scalar_dense at programs/torchvision_ref.py:80 one |
| torchvision_ref | amp_clip | 4 per step | 40 | 9.03 | 40x _local_scalar_dense at torch/amp/grad_scaler.py:371 <genexpr>; 40x _local_scalar_dense at programs/torchvision_ref.py:77 one; 40x _local_scalar_dense at programs/torchvision_ref.py:79 one |
| timm_loop | amp_ema | 2 per step | 40 | 7.97 | 40x _local_scalar_dense at torch/amp/grad_scaler.py:371 <genexpr>; 40x _local_scalar_dense at programs/timm_loop.py:50 one |
| timm_loop | fp32 | 1 per step | 40 | 3.98 | 40x _local_scalar_dense at programs/timm_loop.py:50 one |
| nanogpt_loop | bf16_log10 | 0.1 per iteration | 40 | 10 | 4x _local_scalar_dense at programs/nanogpt_loop.py:82 one |
| nanogpt_loop | fp16_log10 | 1.1 per iteration | 40 | 12.1 | 40x _local_scalar_dense at torch/amp/grad_scaler.py:371 <genexpr>; 4x _local_scalar_dense at programs/nanogpt_loop.py:82 one |
| nanogpt_loop | bf16_log1 | 1 per iteration | 40 | 10 | 40x _local_scalar_dense at programs/nanogpt_loop.py:82 one |
| nanogpt_loop | bf16_eval20x10 | 0.6 per iteration | 40 | 12.1 | 20x _local_scalar_dense at programs/nanogpt_loop.py:51 estimate_loss; 4x _local_scalar_dense at programs/nanogpt_loop.py:82 one |
| hf_trainer | defaults | 3.2 per step | 40 | 8.62 | 80x _local_scalar_dense at transformers/trainer.py:1959 _run_epoch; 40x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate |
| hf_trainer | nan_filter_off | 1.2 per step | 40 | 4.62 | 40x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate; 4x _local_scalar_dense at transformers/trainer.py:2301 _maybe_log_save_evaluate |
| hf_trainer | no_clip | 3.2 per step | 40 | 8.62 | 80x _local_scalar_dense at transformers/trainer.py:1959 _run_epoch; 40x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate |
| hf_trainer | grad_accum4 | 11.8 per step | 40 | 31.5 | 308x _local_scalar_dense at transformers/trainer.py:1959 _run_epoch; 154x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate |
| hf_trainer | bf16 | 3.2 per step | 40 | 8.62 | 80x _local_scalar_dense at transformers/trainer.py:1959 _run_epoch; 40x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate |
| hf_trainer | attention_mask | 3.2 per step | 40 | 9.62 | 80x _local_scalar_dense at transformers/trainer.py:1959 _run_epoch; 40x _local_scalar_dense at transformers/masking_utils.py:291 _ignore_causal_mask_sdpa; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate |
| hf_trainer | attention_mask_nan_filter_off | 1.2 per step | 40 | 5.62 | 40x _local_scalar_dense at transformers/masking_utils.py:291 _ignore_causal_mask_sdpa; 4x _local_scalar_dense at transformers/trainer.py:2294 _maybe_log_save_evaluate; 4x _local_scalar_dense at transformers/trainer.py:2301 _maybe_log_save_evaluate |
| hf_generate | hf_greedy | 3.17 per token | 24 | 7.42 | 24x _local_scalar_dense at torch/overrides.py:1897 handle_torch_function; 24x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 24x _local_scalar_dense at transformers/generation/utils.py:399 __call__ |
| hf_generate | hf_sample_topk_topp | 3.17 per token | 24 | 7.42 | 24x _local_scalar_dense at torch/overrides.py:1897 handle_torch_function; 24x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 24x _local_scalar_dense at transformers/generation/utils.py:399 __call__ |
| hf_generate | hf_greedy_batch4 | 3.21 per token | 24 | 7.46 | 24x _local_scalar_dense at torch/overrides.py:1897 handle_torch_function; 24x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 24x _local_scalar_dense at transformers/generation/utils.py:399 __call__ |
| hf_generate | hf_greedy_attention_mask | 3.17 per token | 24 | 7.46 | 24x _local_scalar_dense at torch/overrides.py:1897 handle_torch_function; 24x _local_scalar_dense at transformers/masking_utils.py:760 find_packed_sequence_indices; 24x _local_scalar_dense at transformers/generation/utils.py:399 __call__ |
| hf_generate | hand_nanogpt | 0 per token | 24 | 1.12 |  |
| hf_generate | hand_eos_check | 1 per token | 24 | 3.08 | 24x _local_scalar_dense at programs/hf_generate.py:57 generate |
| lightning_fit | trainer_defaults | 0 per step | 40 | 3.17 |  |
| lightning_fit | log_defaults | 0 per step | 40 | 3.17 |  |
| lightning_fit | log_prog_bar | 2 per step | 40 | 6.25 | 40x _local_scalar_dense at lightning/fabric/utilities/apply_func.py:134 to_item; 39x _local_scalar_dense at lightning/fabric/utilities/apply_func.py:134 to_item; 1x _local_scalar_dense at lightning/fabric/utilities/apply_func.py:134 to_item |
| lightning_fit | csv_logger_every_10 | 0.1 per step | 40 | 3.42 | 4x _local_scalar_dense at lightning/fabric/utilities/apply_func.py:134 to_item |
| lightning_fit | csv_logger_every_50 | 0 per step | 40 | 3.17 |  |
| lightning_fit | clip_norm | 0 per step | 40 | 3.17 |  |
| lightning_fit | epoch_metric | 0 per step | 40 | 3.35 |  |
| rl_reinforce | sample_on_server | 5 per env step | 82 | 10 | 82x _is_all_true at torch/distributions/distribution.py:19 _all_true_or_runtime_assert; 82x _local_scalar_dense at torch/distributions/distribution.py:19 _all_true_or_runtime_assert; 82x _local_scalar_dense at programs/rl_reinforce.py:55 episode |
| rl_reinforce | probs_to_guest | 5 per env step | 82 | 11 | 82x _is_all_true at torch/distributions/distribution.py:19 _all_true_or_runtime_assert; 82x _local_scalar_dense at torch/distributions/distribution.py:19 _all_true_or_runtime_assert; 82x _to_copy at programs/rl_reinforce.py:57 episode |
| rl_reinforce | sample_on_server_no_validate | 1 per env step | 82 | 3.05 | 82x _local_scalar_dense at programs/rl_reinforce.py:55 episode |
