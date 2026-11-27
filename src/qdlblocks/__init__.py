"""qdlblocks: Density-Matrix, Complex Hilbert-Space, and Stiefel/Born Quantum Deep Learning in PyTorch."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Any


def _is_slim_server_mode() -> bool:
    if os.environ.get("QDL_SLIM_SERVER", "").strip() == "1":
        return True
    if "torch" in sys.modules and sys.modules["torch"] is None:
        return True
    return importlib.util.find_spec("torch") is None


_SLIM_SERVER_MODE: bool = _is_slim_server_mode()
from . import benchmarks

__version__ = "0.1.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset(('functional', 'kernels', 'layers', 'metrics', 'models', 'optim', 'qnas', 'telemetry'))

_LAZY_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {'.benchmarks.fineweb_stream': ('FINEWEB10B_BASE_URL',
                                'FINEWEB_SHARD_HEADER_BYTES',
                                'FINEWEB_TRAIN_SHARD_BYTES',
                                'FINEWEB_VAL_SHARD_BYTES',
                                'FineWebMultiShardStream',
                                'compute_empirical_bigram_coverage',
                                'compute_memorization_gap_metrics',
                                'compute_tapered_mtp_weight',
                                'find_bos_aligned_starts',
                                'generate_contextual_zipf_shard'),
 '.benchmarks.entanglement_impurity_auditor': ('EntanglementTelemetry',
                                               'audit_model_entanglement_and_impurity',
                                               'classify_entanglement_quadrant',
                                               'meets_winning_q4_acceptance'),
 '.benchmarks.qubit_ensemble_eval': ('evaluate_qubit_ensemble_rep64k',
                                     'evaluate_qubit_ensemble_shard0_validation'),
 '.benchmarks.qubit_ensemble_runner': ('QubitEnsembleRunConfig',
                                       'run_qubit_ensemble_experiment'),
 '.benchmarks.qubit_v8_opt_helpers': ('compute_token_invariant_ema_rate',),
 '.functional': ('ANVIL_QUINTIC_MAPS',
                 'COMPLEX_POLAR_EXPRESS_QUINTIC_MAPS',
                 'COMPLEX_POLAR_NORM_EPS',
                 'DEFAULT_COMPLEX_POLAR_ITERS',
                 'STATIONARY_NEWTON_SCHULZ_QUINTIC',
                 'apply_unitary_rope',
                 'bipartite_entanglement_entropy',
                 'complex_polar_express_orth',
                 'convex_density_mixture',
                 'effective_quantum_rank',
                 'empirical_state_density',
                 'ensure_complex',
                 'kraus_transform',
                 'l2_normalize',
                 'normalize_trace',
                 'normuon_equalize',
                 'normuon_equalize_complex',
                 'partial_trace_qubits',
                 'povm_measure',
                 'power_purify',
                 'purity_participation_ratio',
                 'retract_complex_stiefel_pair',
                 'riemannian_center',
                 'state_to_density',
                 'zeropower_via_newtonschulz5',
                 'zeropower_via_newtonschulz5_batched',
                 'zeropower_via_polarexpress5',
                 'zeropower_via_polarexpress5_batched',
                 'zeropower_via_polarexpress5_complex_2d',
                 'zeropower_via_polarexpress5_complex_batched'),
 '.kernels': ('BornDocSWAttnConfig',
             'HAS_TRITON',
             'flash_born_attention',
             'flash_causal_pboson_doc_sw_attn_triton',
             'flash_purified_born_attention'),
 '.kernels.fused_povm_ce': ('estimate_povm_head_roofline',
                            'fused_tiled_povm_cross_entropy',
                            'measure_povm_ce_roofline'),
 '.layers': ('BIGRAM_ROW_MULS',
             'BIGRAM_SIGN_MULS',
             'TRIGRAM_ROW_MULS',
             'TRIGRAM_SIGN_MULS',
             'Axis2HouseholderConfig',
             'Axis2HouseholderEntangler',
             'CausalBigramKetSmear',
             'ComplexLinear',
             'ComplexRegisterVEProj',
             'ComplexSuperpositionAttention',
             'ConditioningBlockConfig',
             'ContinuousBottleneckVEBank',
             'ContinuousBottleneckVEGenerator',
             'ControlledMcWeenyPurifier',
             'ConvexHeadMixture',
             'DepolarizingNoise',
             'FP8LinearWrapper',
             'ForwardSmearGate',
             'HashedNgramEmbedding',
             'Hierarchical16QubitEmbedder',
             'Hierarchical16QubitPOVMReadout',
             'InputChannelGate',
             'Int8EquatorialPhaseTable',
             'IsometricHilbertLift',
             'KrausChannel',
             'MPSRegisterState',
             'MUDDDynamicSkip',
             'MultiFiberFrameLift',
             'MultiHeadComplexProjection',
             'POVMMeasurement',
             'PowerPurification',
             'ProjectivePOVMHead',
             'Psi0HighwayGate',
             'PureQuantumAttention',
             'QuantumBornBlock',
             'QuantumBornMoE',
             'QuantumConditioningBlock',
             'QubitEnsembleReadIn',
             'QubitEnsembleReadout',
             'QubitPhaseLiftConfig',
             'QubitReadoutConfig',
             'RationalGatedChannelMLP',
             'ReLUSquared',
             'SPAMNoise',
             'Sparse64QubitDensityLayer',
             'Sparse64QubitNgramEmbedder',
             'Sparse64QubitPOVMReadout',
             'SparseKrausMoE',
             'SphericalResidual',
             'SplitRealUnconstrainedLinear',
             'SubspaceProjectorBornAttention',
             'TEBDBondDiagnostics',
             'TEBDBrickworkConfig',
             'TEBDBrickworkLayer',
             'TwoBeamQuantumInterference',
             'UnitSphereEmbedding',
             'UnitaryRoPE',
             'WelchCopyGate',
             'YaRNRotarySchedule',
             '_DirectChunkedPOVMCEFn',
             '_DirectChunkedSoftcapLinearCEFn',
             '_DirectChunkedTwoBeamKBosonCEFn',
             'apply_compact_wy_householder',
             'apply_factorized_two_body_unitary',
             'apply_gated_xsa',
             'apply_partial_key_offset',
             'build_64qubit_pair_index_tables',
             'build_sampled_candidate_set',
             'compute_collocation_coherence_metrics',
             'compute_doc_ids_from_tokens',
             'compute_document_ids',
             'compute_double_phase_bot_amplitudes',
             'compute_mps_transfer_factors',
             'compute_ngram_hashes_and_signs',
             'compute_ppmi_svd_embeddings',
             'compute_two_beam_kboson_logits',
             'convert_linear_layers_to_fp8',
             'direct_chunked_povm_ce',
             'direct_chunked_softcap_linear_ce',
             'direct_chunked_two_beam_kboson_ce',
             'extract_mps_site_summary',
             'from_multi_fiber_registers',
             'from_product_registers',
             'initialize_classical_with_ppmi_svd',
             'initialize_hierarchical_16qubit_with_ppmi_svd',
             'initialize_quantum_born_with_ppmi_svd',
             'initialize_sparse_64qubit_with_ppmi_svd',
             'inject_purified_to_mps_sites',
             'is_fp8_scaled_mm_supported',
             'make_complex_or_split_linear',
             'mgs2_truncated_schmidt_split',
             'sampled_povm_ce',
             'sampled_softcap_linear_ce',
             'to_single_site_purifications'),
 '.layers.dynamic_povm_purity': ('ContextualBlochPurityGate',
                                 'compute_logit_norm_variation_metrics'),
 '.layers.early_epoch_quantum': ('apply_orthogonal_highway_decoupling',
                                 'compute_born_attention_snr_metrics',
                                 'compute_self_repetition_metrics',
                                 'purified_born_attention_weights'),
 '.layers.kraus_readout': ('MultiBeamKrausReadout', 'compute_logit_matrix_effective_rank'),
 '.layers.overcomplete_frame': ('OvercompleteFrameInterference',
                                'frame_coherence_metrics',
                                'optimize_overcomplete_tight_frame',
                                'tight_frame_penalty',
                                'welch_bound_coherence'),
 '.layers.overcomplete_two_beam': ('OvercompleteTwoBeamInterference',
                                   'optimize_orthogonal_pair_tight_frames',
                                   'overcomplete_two_beam_metrics',
                                   'two_beam_frame_penalty'),
 '.layers.parameter_scaling': ('compute_depth_fidelity_and_geodesic_profile',
                               'compute_depth_residual_scale',
                               'compute_parameter_scaling_breakdown',
                               'default_overcomplete_target_iso_scale'),
 '.layers.seed_adapter': ('OvercompleteSeedReadoutAdapter',
                          'compute_input_sensitivity_effective_rank'),
 '.layers.seed_scaling_diagnostics': ('compute_coupled_seed_pullback_rank',
                                      'compute_cross_beam_coherence',
                                      'compute_cross_subspace_regression_mse',
                                      'compute_effective_seed_utilization_ratio',
                                      'compute_interference_feature_rank',
                                      'compute_paired_beam_orthogonality_stats',
                                      'single_beam_signed_born_features',
                                      'two_beam_bilinear_born_features'),
 '.layers.stereographic_lift': ('ClassicalSoftmaxMLP',
                                'NaiveBornClassifier',
                                'StereographicHilbertLift',
                                'StereographicSingleBeamKBoson',
                                'StereographicTwoBeamKBoson',
                                'apply_dimension_preserving_stereographic_rotation',
                                'build_concentric_shells_dataset',
                                'load_fisher_iris_dataset',
                                'run_iris_and_shells_benchmark'),
 '.layers.two_beam_seed_adapter': ('TwoBeamSeedReadoutAdapter',
                                   'compute_nullspace_antipodal_separation'),
 '.layers.value_residual_and_norm_control': ('compute_cross_layer_v_orthogonality_metrics',
                                             'compute_mlp_attn_homogeneity_metrics'),
 '.metrics': ('attention_entropy_and_sparsity',
              'effective_rank',
              'hs_inner_product',
              'is_valid_density_matrix',
              'logit_margin_stats',
              'model_isometry_error',
              'model_quantum_scale_telemetry',
              'purity',
              'stiefel_isometry_error',
              'von_neumann_entropy'),
 '.models': ('ClassicalModdedBlock',
             'ClassicalModdedGPT',
             'ClassicalSpeechCTCBaseline',
             'ComplexPhaseAcousticStem',
             'ComplexQuantumSpeechCTC',
             'ComplexSuperpositionAudioClassifier',
             'DeepPureQuantumNetwork',
             'HybridQuantumClassifier',
             'Int8PhaseVEBank',
             'QuantumBornGPT',
             'QuantumBornViT',
             'QuantumCoherentBlock',
             'QubitEnsembleEntangledGPT',
             'QubitEnsembleModelConfig',
             'SU2QuantumKetBridge',
             'build_qubit_ensemble_model',
             'classify_qubit_ensemble_parameters'),
 '.optim': ('DEFAULT_MUON_REFERENCE_BATCH_TOKENS',
            'DistributedStiefelMuon',
            'KroneckerParameterPartition',
            'MAX_MUON_LR_SCALE',
            'MIN_COMPLEX_MUON_MATRIX_DIM',
            'MIN_MUON_LR_SCALE',
            'ProgressiveSequenceCurriculum',
            'StiefelMuon',
            'StiefelMuonConfig',
            'TailWeightAverager',
            'branch_wsd_cooldown_multiplier',
            'classify_kronecker_model_parameters',
            'collect_named_complex_muon_pairs',
            'compute_large_batch_muon_lr_scale',
            'cosine_lr_multiplier',
            'polar_snap_weights',
            'retract_complex_kraus_generators',
            'split_muon_adamw_params',
            'wsd_lr_multiplier'),
 '.optim.tangent_stiefel_muon': ('TangentStiefelMuon',
                                 'project_stiefel_tangent',
                                 'stiefel_quadratic_retract'),
 '.telemetry': ('inspect_quantum_model',)}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _LAZY_MODULE_EXPORTS.items() for sym in syms
}

if _SLIM_SERVER_MODE:
    __all__ = ["__version__", "benchmarks"]
else:
    __all__ = ['__version__', 'benchmarks']


def __getattr__(name: str) -> Any:
    """Lazily load heavy PyTorch submodules and symbols on first attribute access (PEP 562)."""
    if _SLIM_SERVER_MODE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r} in slim server mode")
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    mod_rel = _SYMBOL_TO_MODULE.get(name)
    if mod_rel is not None:
        mod = importlib.import_module(mod_rel, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    base = set(globals())
    if not _SLIM_SERVER_MODE:
        base |= set(_LAZY_SUBMODULES) | set(_SYMBOL_TO_MODULE)
    return sorted(base)
