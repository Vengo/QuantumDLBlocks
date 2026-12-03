"""JAX, Equinox, Haliax, Optax, and Levanter Quantum-Geometric Library (qdlblocks_jax)."""

from __future__ import annotations

try:
    import jax
    import jax._src.numpy.einsum as _je
    import jax._src.numpy.lax_numpy as _lax_numpy
    import jax._src.tree_util as _jtu

    if not hasattr(_jtu, "BuiltInKeyEntry"):
        _jtu.BuiltInKeyEntry = getattr(_jtu, "KeyEntry", object)  # type: ignore[attr-defined]
    if not hasattr(jax.core, "is_constant_dim"):
        setattr(jax.core, "is_constant_dim", lambda d: isinstance(d, int))
    for _attr in ("_einsum", "_poly_einsum_handlers", "_default_poly_einsum_handler"):
        if not hasattr(_lax_numpy, _attr) and hasattr(_je, _attr):
            setattr(_lax_numpy, _attr, getattr(_je, _attr))
except (ImportError, AttributeError):
    pass

try:
    from .functional import (
        apply_unitary_rope,
        bipartite_entanglement_entropy,
        effective_quantum_rank,
        empirical_state_density,
        ensure_complex,
        kraus_transform,
        l2_normalize,
        normalize_trace,
        partial_trace_qubits,
        povm_measure,
        power_purify,
        precompute_rope_cos_sin,
        purity_participation_ratio,
        riemannian_center,
        state_to_density,
        stiefel_isometry_error,
        von_neumann_entropy,
        zeropower_via_newtonschulz5,
    )
    from .fused_povm_ce import (
        estimate_povm_head_roofline_jax,
        fused_tiled_povm_cross_entropy_jax,
    )
    from .kraus_readout import (
        compute_logit_matrix_effective_rank_jax,
        init_multibeam_kraus_params,
        multibeam_kraus_forward_jax,
    )
    from .overcomplete_frame import (
        frame_coherence_metrics_jax,
        tight_frame_penalty_jax,
        welch_bound_coherence_jax,
    )
    from .overcomplete_two_beam import (
        overcomplete_two_beam_metrics_jax,
        two_beam_frame_penalty_jax,
    )
    from .pallas_flash_born import flash_born_attention_jax
    from .seed_adapter import overcomplete_seed_adapter_forward_jax
    from .seed_scaling_diagnostics import (
        compute_coupled_seed_pullback_rank_jax,
        compute_cross_beam_coherence_jax,
        compute_effective_seed_utilization_ratio_jax,
        compute_interference_feature_rank_jax,
        compute_paired_beam_orthogonality_stats_jax,
        single_beam_signed_born_features_jax,
        two_beam_bilinear_born_features_jax,
    )
    from .tangent_stiefel import (
        newton_schulz_5_jax,
        project_stiefel_tangent_jax,
        stiefel_quadratic_retract_jax,
        tangent_stiefel_muon_step_jax,
    )
    from .two_beam_seed_adapter import two_beam_seed_adapter_forward_jax
    from .fineweb_stream import (
        compute_memorization_gap_metrics_jax,
        extract_shard_batch_jax,
    )
    from .parameter_scaling import (
        compute_depth_fidelity_and_geodesic_profile_jax,
        compute_depth_residual_scale_jax,
        default_overcomplete_target_iso_scale_jax,
    )
    from .dynamic_povm_purity import (
        compute_logit_norm_variation_metrics_jax,
        contextual_bloch_purity_beta_jax,
    )
    from .early_epoch_quantum import (
        compute_self_repetition_metrics_jax,
        purified_born_attention_weights_jax,
    )
    from .value_residual_and_norm_control import (
        compute_cross_layer_v_orthogonality_metrics_jax,
        compute_mlp_attn_homogeneity_metrics_jax,
    )
    from .speedrun_primitives import (
        compute_document_ids_jax,
        half_truncated_rope_cos_sin_jax,
        zeropower_via_newtonschulz5_batched_jax,
    )
except (ImportError, AttributeError):
    pass

try:
    from .haliax_modules import (
        HaxIsometricHilbertLift,
        HaxProjectivePOVMHead,
        HaxQuantumBornBlock,
        HaxQuantumBornGPT,
        HaxQuantumBornMoE,
        HaxSubspaceBornAttention,
        hax_l2_normalize,
        orthogonal_init,
    )
    from .distributed import (
        build_quantum_axis_mapping,
        distributed_stiefel_muon_step,
        make_quantum_device_mesh,
        partition_stiefel_leaves,
        shard_quantum_model,
    )
    from .levanter_model import (
        HAS_LEVANTER,
        HaxQuantumBornLM,
        HaxQuantumBornLMConfig,
    )
    from .optim import (
        StiefelMuonState,
        build_quantum_optax_optimizer,
        scale_by_stiefel_muon,
        wsd_lr_schedule_jax,
    )
except (ImportError, AttributeError):
    pass

try:
    from .wave102_pallas_kernels import (
        HAS_JAX,
        HAS_PALLAS_TPU,
        WAVE102_BIPARTITE_MAT_DIM,
        WAVE102_BIPARTITE_TILE_TOKENS,
        WAVE102_BORN_BLOCK_K,
        WAVE102_BORN_BLOCK_Q,
        WAVE102_BORN_EPS,
        WAVE102_COMPACT_WY_CHUNK,
        WAVE102_COMPACT_WY_HEAD_DIM,
        JaxBornAttnConfig,
        jax_ref_bipartite_32x32,
        jax_ref_born_attention,
        jax_ref_compact_wy_householder,
        pallas_bipartite_32x32,
        pallas_compact_wy_householder,
        pallas_flash_born_attention,
    )
    from .wave102_pallas_quantum_gpt import (
        Wave102JaxModelConfig,
        Wave102JaxReadoutConfig,
        compute_wave102_jax_analytical_flops_per_token,
        count_jax_parameter_breakdown,
        init_wave102_jax_params,
        jax_params_to_torch_state_dict,
        load_torch_pt_into_jax,
        resolve_bipartite_layout,
        resolve_topology_spec,
        resolve_window_schedule,
        save_jax_checkpoint_as_torch_pt,
        torch_state_dict_to_jax_params,
        wave102_jax_forward_features,
        wave102_jax_forward_loss,
        wave102_jax_readout_loss,
    )
    from .wave102_optax_muon import (
        HAS_OPTAX,
        Wave102JaxCPUEmaOffloader,
        Wave102JaxOptimConfig,
        build_wave102_jax_train_state,
        compute_beta_lr_multiplier,
        make_wave102_jax_train_step,
        partition_jax_params_by_path,
    )
except (ImportError, AttributeError):
    pass

try:
    from .wave104_emeans_adaptive_povm import (
        Wave104AdaptivePOVMConfig,
        Wave104EMeansConfig,
        Wave104SphericalEMeansTracker,
        compute_a2_full_vocab_probs_np,
        compute_emeans_cosine_alpha,
        init_wave104_a2_aux_state,
        permute_fine_table_lossless_np,
        wave104_adaptive_povm_loss_jax,
    )
    from .wave104_sharpening_and_model import (
        WAVE104_12L_RESID_SCALE,
        WAVE104_S1_SQUEEZE_ALPHA,
        WAVE104_S2_COINC_INIT_RAW,
        WAVE104_S2_COINC_MAX,
        Wave104JaxModelConfig,
        Wave104JaxReadoutConfig,
        compute_wave104_analytical_flops_per_token,
        export_wave104_int8_tables,
        init_wave104_aux_state,
        init_wave104_jax_params,
        load_torch_pt_into_wave104_jax,
        load_wave104_int8_tables_,
        prepare_wave104_step_weights,
        quantize_wave104_readout_int8_,
        save_wave104_checkpoint_as_torch_pt,
        wave104_forward_features_from_hoisted,
        wave104_forward_loss_from_hoisted,
    )
    from .wave104_optax_muon import (
        Wave104JaxOptimConfig,
        apply_a2_emeans_assignment_step,
        build_wave104_jax_train_state,
        make_wave104_jax_train_step,
        partition_wave104_jax_params,
    )
except (ImportError, AttributeError):
    pass

__all__ = [
    "l2_normalize",
    "riemannian_center",
    "precompute_rope_cos_sin",
    "apply_unitary_rope",
    "zeropower_via_newtonschulz5",
    "stiefel_isometry_error",
    "ensure_complex",
    "normalize_trace",
    "state_to_density",
    "power_purify",
    "kraus_transform",
    "povm_measure",
    "von_neumann_entropy",
    "partial_trace_qubits",
    "bipartite_entanglement_entropy",
    "empirical_state_density",
    "effective_quantum_rank",
    "purity_participation_ratio",
    "flash_born_attention_jax",
    "fused_tiled_povm_cross_entropy_jax",
    "estimate_povm_head_roofline_jax",
    "compute_logit_matrix_effective_rank_jax",
    "init_multibeam_kraus_params",
    "multibeam_kraus_forward_jax",
    "welch_bound_coherence_jax",
    "tight_frame_penalty_jax",
    "frame_coherence_metrics_jax",
    "two_beam_frame_penalty_jax",
    "overcomplete_two_beam_metrics_jax",
    "overcomplete_seed_adapter_forward_jax",
    "two_beam_seed_adapter_forward_jax",
    "compute_memorization_gap_metrics_jax",
    "extract_shard_batch_jax",
    "default_overcomplete_target_iso_scale_jax",
    "compute_depth_residual_scale_jax",
    "compute_depth_fidelity_and_geodesic_profile_jax",
    "compute_logit_norm_variation_metrics_jax",
    "contextual_bloch_purity_beta_jax",
    "compute_self_repetition_metrics_jax",
    "purified_born_attention_weights_jax",
    "compute_cross_layer_v_orthogonality_metrics_jax",
    "compute_mlp_attn_homogeneity_metrics_jax",
    "zeropower_via_newtonschulz5_batched_jax",
    "half_truncated_rope_cos_sin_jax",
    "compute_document_ids_jax",
    "single_beam_signed_born_features_jax",
    "two_beam_bilinear_born_features_jax",
    "compute_interference_feature_rank_jax",
    "compute_cross_beam_coherence_jax",
    "compute_paired_beam_orthogonality_stats_jax",
    "compute_coupled_seed_pullback_rank_jax",
    "compute_effective_seed_utilization_ratio_jax",
    "project_stiefel_tangent_jax",
    "stiefel_quadratic_retract_jax",
    "newton_schulz_5_jax",
    "tangent_stiefel_muon_step_jax",
    "StiefelMuonState",
    "scale_by_stiefel_muon",
    "build_quantum_optax_optimizer",
    "wsd_lr_schedule_jax",
    "build_quantum_axis_mapping",
    "make_quantum_device_mesh",
    "shard_quantum_model",
    "partition_stiefel_leaves",
    "distributed_stiefel_muon_step",
    "hax_l2_normalize",
    "orthogonal_init",
    "HaxIsometricHilbertLift",
    "HaxSubspaceBornAttention",
    "HaxQuantumBornMoE",
    "HaxQuantumBornBlock",
    "HaxProjectivePOVMHead",
    "HaxQuantumBornGPT",
    "HAS_LEVANTER",
    "HaxQuantumBornLMConfig",
    "HaxQuantumBornLM",
    "HAS_JAX",
    "HAS_PALLAS_TPU",
    "HAS_OPTAX",
    "JaxBornAttnConfig",
    "WAVE102_BIPARTITE_MAT_DIM",
    "WAVE102_BIPARTITE_TILE_TOKENS",
    "WAVE102_BORN_BLOCK_K",
    "WAVE102_BORN_BLOCK_Q",
    "WAVE102_BORN_EPS",
    "WAVE102_COMPACT_WY_CHUNK",
    "WAVE102_COMPACT_WY_HEAD_DIM",
    "jax_ref_bipartite_32x32",
    "jax_ref_born_attention",
    "jax_ref_compact_wy_householder",
    "pallas_bipartite_32x32",
    "pallas_compact_wy_householder",
    "pallas_flash_born_attention",
    "Wave102JaxModelConfig",
    "Wave102JaxReadoutConfig",
    "compute_wave102_jax_analytical_flops_per_token",
    "count_jax_parameter_breakdown",
    "init_wave102_jax_params",
    "jax_params_to_torch_state_dict",
    "load_torch_pt_into_jax",
    "resolve_bipartite_layout",
    "resolve_topology_spec",
    "resolve_window_schedule",
    "save_jax_checkpoint_as_torch_pt",
    "torch_state_dict_to_jax_params",
    "wave102_jax_forward_features",
    "wave102_jax_forward_loss",
    "wave102_jax_readout_loss",
    "Wave102JaxCPUEmaOffloader",
    "Wave102JaxOptimConfig",
    "build_wave102_jax_train_state",
    "compute_beta_lr_multiplier",
    "make_wave102_jax_train_step",
    "partition_jax_params_by_path",
    "Wave104AdaptivePOVMConfig",
    "Wave104EMeansConfig",
    "Wave104SphericalEMeansTracker",
    "permute_fine_table_lossless_np",
    "compute_a2_full_vocab_probs_np",
    "compute_emeans_cosine_alpha",
    "init_wave104_a2_aux_state",
    "wave104_adaptive_povm_loss_jax",
    "WAVE104_12L_RESID_SCALE",
    "WAVE104_S1_SQUEEZE_ALPHA",
    "WAVE104_S2_COINC_INIT_RAW",
    "WAVE104_S2_COINC_MAX",
    "Wave104JaxModelConfig",
    "Wave104JaxReadoutConfig",
    "compute_wave104_analytical_flops_per_token",
    "export_wave104_int8_tables",
    "init_wave104_aux_state",
    "init_wave104_jax_params",
    "load_torch_pt_into_wave104_jax",
    "load_wave104_int8_tables_",
    "prepare_wave104_step_weights",
    "quantize_wave104_readout_int8_",
    "save_wave104_checkpoint_as_torch_pt",
    "wave104_forward_features_from_hoisted",
    "wave104_forward_loss_from_hoisted",
    "Wave104JaxOptimConfig",
    "apply_a2_emeans_assignment_step",
    "build_wave104_jax_train_state",
    "make_wave104_jax_train_step",
    "partition_wave104_jax_params",
]



