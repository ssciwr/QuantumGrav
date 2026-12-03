import QuantumGrav as QG
import pytest

import jsonschema

import torch


# -------------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------------

def _maybe_dense(L: torch.Tensor) -> torch.Tensor:
    return L.to_dense() if L.is_sparse else L


# -------------------------------------------------------------------------
# GNN-based decoder fixtures (global defaults)
# -------------------------------------------------------------------------

@pytest.fixture
def gru_args():
    # GRUCell(input_dim=32, hidden_dim=32)
    return [32, 32]

@pytest.fixture
def gru_kwargs():
    return {
        "bias": True
    }

@pytest.fixture
def parent_logit_mlp_type():
    return QG.models.LinearSequential

@pytest.fixture
def parent_logit_mlp_args():
    # dims, activations
    return [
        [[32 + 32, 1]],           # dims list
        [torch.nn.Identity],  # activations list
    ]

@pytest.fixture
def parent_logit_mlp_kwargs():
    return {
        "linear_kwargs": [{"bias": True}],
        "activation_kwargs": [{}],
    }

@pytest.fixture
def teacher_forcing_targets_full():
    return torch.tensor([
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ], dtype=torch.float32)

@pytest.fixture
def teacher_forcing_targets_small():
    return torch.tensor([
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ], dtype=torch.float32)

@pytest.fixture
def decoder_init_type():
    return QG.models.LinearSequential

@pytest.fixture
def decoder_init_args():
    return [
        [[32, 32]],          # dims list: latent_dim=32 → hidden_dim=32
        [torch.nn.ReLU],     # activations list
    ]

@pytest.fixture
def decoder_init_kwargs():
    return {
        "linear_kwargs": [{"bias": True}],
        "activation_kwargs": [{}],
    }

@pytest.fixture
def node_feature_decoder_type():
    return QG.models.LinearSequential

@pytest.fixture
def node_feature_decoder_args():
    return [
        [[32, 4]],            # dims list
        [torch.nn.ReLU],     # activations list
    ]

@pytest.fixture
def node_feature_decoder_kwargs():
    return {
        "linear_kwargs": [{"bias": True}],
        "activation_kwargs": [{}],
    }


@pytest.fixture
def bad_gru_args():
    # gru_args must be a list; here we deliberately provide an invalid type
    return "this_is_not_a_valid_arg_list"


@pytest.fixture
def deep_parent_logit_mlp_type():
    return QG.models.LinearSequential

@pytest.fixture
def deep_parent_logit_mlp_args():
    # dims, activations
    return [
        [
            [64, 64],
            [64, 32],
            [32, 1],
        ],
        [
            torch.nn.ReLU,
            torch.nn.ReLU,
            torch.nn.Identity,
        ],
    ]

@pytest.fixture
def deep_parent_logit_mlp_kwargs():
    return {
        "linear_kwargs": [{"bias": True}, {"bias": True}, {"bias": True}],
        "activation_kwargs": [{}, {}, {}],
    }


# -------------------------------------------------------------------------
# Realistic decoder_init (latent → hidden state)
# -------------------------------------------------------------------------

@pytest.fixture
def deep_decoder_init_type():
    return QG.models.LinearSequential

@pytest.fixture
def deep_decoder_init_args():
    return [
        [
            [32, 64],
            [64, 32],
        ],
        [
            torch.nn.ReLU,
            torch.nn.ReLU,
        ],
    ]

@pytest.fixture
def deep_decoder_init_kwargs():
    return {
        "linear_kwargs": [{"bias": True}, {"bias": True}],
        "activation_kwargs": [{}, {}],
    }


# -------------------------------------------------------------------------
# Realistic node_feature_decoder
# -------------------------------------------------------------------------

@pytest.fixture
def deep_node_feature_decoder_type():
    return QG.models.LinearSequential

@pytest.fixture
def deep_node_feature_decoder_args():
    return [
        [
            [32, 32],
            [32, 8],
        ],
        [
            torch.nn.ReLU,
            torch.nn.ReLU,
        ],
    ]

@pytest.fixture
def deep_node_feature_decoder_kwargs():
    return {
        "linear_kwargs": [{"bias": True}, {"bias": True}],
        "activation_kwargs": [{}, {}],
    }

@pytest.fixture
def full_decoder_config(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    decoder_init_type, decoder_init_args, decoder_init_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs
):
    return {
        "gru_args": gru_args,
        "gru_kwargs": gru_kwargs,
        "parent_logit_mlp_type": parent_logit_mlp_type,
        "parent_logit_mlp_args": parent_logit_mlp_args,
        "parent_logit_mlp_kwargs": parent_logit_mlp_kwargs,
        "decoder_init_type": decoder_init_type,
        "decoder_init_args": decoder_init_args,
        "decoder_init_kwargs": decoder_init_kwargs,
        "node_feature_decoder_type": node_feature_decoder_type,
        "node_feature_decoder_args": node_feature_decoder_args,
        "node_feature_decoder_kwargs": node_feature_decoder_kwargs,
        "ancestor_suppression_strength": 1.0,
    }

# -------------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------------

# -------------------------------------------------------------------------
# Construction of minimal model
# -------------------------------------------------------------------------

def test_minimal_construction(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    """
    Minimal valid decoder configuration:
    - a trivial decoder backbone (LinearSequential)
    - a trivial parent_logit_mlp (producing a single logit)
    This verifies that the class can be instantiated without optional components.
    """
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    assert isinstance(dec, QG.models.AutoregressiveDecoder)
    assert isinstance(dec.node_updater, torch.nn.Module)
    assert isinstance(dec.parent_logit_mlp, torch.nn.Module)
    assert dec.node_feature_decoder is None
    assert dec.ancestor_suppression_strength == 1.0
    assert dec.node_updater.hidden_dim == 32

# -------------------------------------------------------------------------
# from_config equivalence with standard constructor
# -------------------------------------------------------------------------


def test_from_config_equivalence_full(
    full_decoder_config,
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    decoder_init_type, decoder_init_args, decoder_init_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs,
    teacher_forcing_targets_small
):
    # Direct construction
    direct = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
        decoder_init_type=decoder_init_type,
        decoder_init_args=decoder_init_args,
        decoder_init_kwargs=decoder_init_kwargs,
        node_feature_decoder_type=node_feature_decoder_type,
        node_feature_decoder_args=node_feature_decoder_args,
        node_feature_decoder_kwargs=node_feature_decoder_kwargs,
        ancestor_suppression_strength=1.0,
    )

    # Config construction
    cfg_model = QG.models.AutoregressiveDecoder.from_config(full_decoder_config)

    # Assert hidden_dim is correct for both models
    assert direct.node_updater.hidden_dim == 32
    assert cfg_model.node_updater.hidden_dim == 32

    # Compare parameter structures
    direct_params = {k: v.shape for k, v in direct.named_parameters()}
    cfg_params = {k: v.shape for k, v in cfg_model.named_parameters()}

    assert direct_params == cfg_params

    # ancestor_suppression_strength equality
    assert direct.ancestor_suppression_strength == cfg_model.ancestor_suppression_strength

    # Types of components must match
    assert type(direct.node_updater) == type(cfg_model.node_updater)
    assert type(direct.parent_logit_mlp) == type(cfg_model.parent_logit_mlp)
    assert type(direct.decoder_init) == type(cfg_model.decoder_init)
    assert type(direct.node_feature_decoder) == type(cfg_model.node_feature_decoder)

    # Forward pass outputs must have matching shapes
    dummy_latent = torch.randn(1, 32)
    teacher_forcing_targets = teacher_forcing_targets_small.unsqueeze(0)

    direct.train()
    cfg_model.train()
    direct_out = direct(dummy_latent, teacher_forcing_targets=teacher_forcing_targets)
    cfg_out = cfg_model(dummy_latent, teacher_forcing_targets=teacher_forcing_targets)
    
    # Both outputs are lists of length 1
    assert isinstance(direct_out, list)
    assert isinstance(cfg_out, list)
    assert len(direct_out) == 1
    assert len(cfg_out) == 1
    dL, dX, dlogp = direct_out[0]
    cL, cX, clogp = cfg_out[0]
    assert dL.shape == cL.shape
    if dX is not None and cX is not None:
        assert dX.shape == cX.shape
    assert (dX is None) == (cX is None)
    if dlogp is not None and clogp is not None:
        assert dlogp.shape == clogp.shape
    assert (dlogp is None) == (clogp is None)
    

# -------------------------------------------------------------------------
# Config validation: missing required keys
# -------------------------------------------------------------------------

def test_missing_gru_args_raises(
    parent_logit_mlp_type,
    parent_logit_mlp_args,
    parent_logit_mlp_kwargs,
):
    cfg = {
        # gru_args missing
        "parent_logit_mlp_type": parent_logit_mlp_type,
        "parent_logit_mlp_args": parent_logit_mlp_args,
        "parent_logit_mlp_kwargs": parent_logit_mlp_kwargs,
    }

    with pytest.raises(jsonschema.ValidationError):
        QG.models.AutoregressiveDecoder.from_config(cfg)


def test_missing_parent_logit_mlp_type_raises(
    gru_args, gru_kwargs
):
    cfg = {
        "gru_args": gru_args,
        "gru_kwargs": gru_kwargs,
        # missing "parent_logit_mlp_type"
    }

    with pytest.raises(jsonschema.ValidationError):
        QG.models.AutoregressiveDecoder.from_config(cfg)
        
# -------------------------------------------------------------------------
# malformed decoder args or kwargs must raise schema validation error
# -------------------------------------------------------------------------

def test_malformed_decoder_args_raises(
    bad_gru_args,
    gru_kwargs,
    parent_logit_mlp_type,
    parent_logit_mlp_args,
    parent_logit_mlp_kwargs,
):
    # invalid config: gru_args must be a list, not a string
    cfg = {
        "gru_args": bad_gru_args,       # malformed
        "gru_kwargs": gru_kwargs,
        "parent_logit_mlp_type": parent_logit_mlp_type,
        "parent_logit_mlp_args": parent_logit_mlp_args,
        "parent_logit_mlp_kwargs": parent_logit_mlp_kwargs,
    }

    with pytest.raises(jsonschema.ValidationError):
        QG.models.AutoregressiveDecoder.from_config(cfg)

 # -------------------------------------------------------------------------
 # training mode requires teacher_forcing_targets
 # -------------------------------------------------------------------------

def test_training_requires_teacher_forcing(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    """
    The decoder must raise ValueError if called in training mode without
    teacher_forcing_targets.
    """
    latent_z = torch.randn(1, 32)
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.train()  # training mode enforces teacher forcing

    with pytest.raises(ValueError):
        dec(latent_z, teacher_forcing_targets=None)
 
# -------------------------------------------------------------------------
# forward pass with teacher forcing -- training mode
# -------------------------------------------------------------------------

def test_forward_training_with_teacher_forcing_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_full
):
    latent_vector_tf = torch.randn(32)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.train()
    L, X, logp = dec(latent_vector_tf, teacher_forcing_targets=teacher_forcing_targets_full)

    assert L.shape[0] == teacher_forcing_targets_full.shape[0]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is None
    assert logp is not None

def test_forward_training_with_teacher_forcing_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_full
):
    latent_vector_tf = torch.randn(2, 32)

    teacher_forcing_targets_full = teacher_forcing_targets_full.unsqueeze(0).repeat(2, 1, 1)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.train()
    L, X, logp = dec(latent_vector_tf, teacher_forcing_targets=teacher_forcing_targets_full)[0]

    assert L.shape[0] == teacher_forcing_targets_full.shape[1]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is None
    assert logp is not None

# -------------------------------------------------------------------------
# forward pass with teacher forcing -- evaluation mode
# -------------------------------------------------------------------------

def test_forward_eval_with_teacher_forcing_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_full
):
    latent_vector_tf = torch.randn(32)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.eval()
    L, X, logp = dec(latent_vector_tf, teacher_forcing_targets=teacher_forcing_targets_full)

    assert L.shape[0] == teacher_forcing_targets_full.shape[0]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is None
    assert logp is not None

def test_forward_eval_with_teacher_forcing_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_full
):
    latent_vector_tf = torch.randn(2, 32)

    teacher_forcing_targets_full = teacher_forcing_targets_full.unsqueeze(0).repeat(2, 1, 1)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.eval()
    L, X, logp = dec(latent_vector_tf, teacher_forcing_targets=teacher_forcing_targets_full)[0]

    assert L.shape[0] == teacher_forcing_targets_full.shape[1]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is None
    assert logp is not None

# -------------------------------------------------------------------------
# forward pass without teacher forcing (& evaluation mode)
# -------------------------------------------------------------------------

def test_eval_autoregressive_sampling_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    latent_eval_z = torch.randn(32)
    eval_atom_count = 5
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.eval()

    L, X, logp = dec(latent_eval_z, atom_count=eval_atom_count)

    assert L.shape == (eval_atom_count, eval_atom_count)
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is None
    assert logp is None

def test_eval_autoregressive_sampling_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    latent_eval_z = torch.randn(2, 32)
    eval_atom_count = 5
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.eval()

    L, X, logp = dec(latent_eval_z, atom_count=eval_atom_count)[0]

    assert L.shape == (eval_atom_count, eval_atom_count)
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is None
    assert logp is None

# -------------------------------------------------------------------------
# forward: eval mode without teacher_forcing requires atom_count
# -------------------------------------------------------------------------

def test_eval_requires_atom_count_when_no_teacher_forcing(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    z = torch.randn(1, 32)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.eval()

    # No teacher forcing and no atom_count → must raise
    import pytest
    with pytest.raises(ValueError):
        dec(z, teacher_forcing_targets=None, atom_count=None)

# -------------------------------------------------------------------------
# forward: atom_count must agree with teacher_forcing_targets
# -------------------------------------------------------------------------

def test_atom_count_must_match_teacher_forcing_target(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_small
):
    z = torch.randn(32)

    teacher_forcing_targets = teacher_forcing_targets_small

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.train()

    with pytest.raises(ValueError, match="atom_count 10 does not match target size 3"):
        dec(z, teacher_forcing_targets=teacher_forcing_targets, atom_count=10)

    L, X, logp = dec(z, teacher_forcing_targets=teacher_forcing_targets, atom_count=3)

    assert L.shape[0] == teacher_forcing_targets.shape[0]
    assert L.shape[1] == teacher_forcing_targets.shape[0]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))

    # logp must be computed in training mode
    assert logp is not None

    # node features are disabled here
    assert X is None

# -------------------------------------------------------------------------
# node_feature_decoder forward pass -- training mode with teacher forcing
# -------------------------------------------------------------------------

def test_node_feature_decoder_forward_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs,
    teacher_forcing_targets_small
):
    z = torch.randn(1, 32)
    teacher_forcing_targets = teacher_forcing_targets_small.unsqueeze(0)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
        node_feature_decoder_type=node_feature_decoder_type,
        node_feature_decoder_args=node_feature_decoder_args,
        node_feature_decoder_kwargs=node_feature_decoder_kwargs,
    )
    dec.train()

    L, X, logp = dec(z, teacher_forcing_targets=teacher_forcing_targets)[0]

    # Node feature decoder must produce feature matrix
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is not None
    assert X.shape[0] == teacher_forcing_targets.shape[1]
    # Must have positive feature dimension
    assert X.shape[1] == 4  # as per node_feature_decoder_args
    # log-likelihood must still be computed
    assert logp is not None

def test_node_feature_decoder_forward_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs,
    teacher_forcing_targets_small
):
    z = torch.randn(32)
    teacher_forcing_targets = teacher_forcing_targets_small

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
        node_feature_decoder_type=node_feature_decoder_type,
        node_feature_decoder_args=node_feature_decoder_args,
        node_feature_decoder_kwargs=node_feature_decoder_kwargs,
    )
    dec.train()

    L, X, logp = dec(z, teacher_forcing_targets=teacher_forcing_targets)

    # Node feature decoder must produce feature matrix
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X is not None
    assert X.shape[0] == teacher_forcing_targets.shape[0]
    # Must have positive feature dimension
    assert X.shape[1] == 4  # as per node_feature_decoder_args
    # log-likelihood must still be computed
    assert logp is not None

# -------------------------------------------------------------------------
# Full construction and forward pass with realistic deep nets and all optional components
# -------------------------------------------------------------------------

def test_full_construction_with_deep_components(
    gru_args, gru_kwargs,
    deep_parent_logit_mlp_type, deep_parent_logit_mlp_args, deep_parent_logit_mlp_kwargs,
    deep_decoder_init_type, deep_decoder_init_args, deep_decoder_init_kwargs,
    deep_node_feature_decoder_type, deep_node_feature_decoder_args, deep_node_feature_decoder_kwargs,
    teacher_forcing_targets_small
):
    latent = torch.randn(1, 32)
    teacher = teacher_forcing_targets_small.unsqueeze(0)

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,

        parent_logit_mlp_type=deep_parent_logit_mlp_type,
        parent_logit_mlp_args=deep_parent_logit_mlp_args,
        parent_logit_mlp_kwargs=deep_parent_logit_mlp_kwargs,

        decoder_init_type=deep_decoder_init_type,
        decoder_init_args=deep_decoder_init_args,
        decoder_init_kwargs=deep_decoder_init_kwargs,

        node_feature_decoder_type=deep_node_feature_decoder_type,
        node_feature_decoder_args=deep_node_feature_decoder_args,
        node_feature_decoder_kwargs=deep_node_feature_decoder_kwargs,

        ancestor_suppression_strength=1.0,
    )

    # Structural checks
    assert isinstance(dec, QG.models.AutoregressiveDecoder)
    assert isinstance(dec.node_updater, torch.nn.Module)
    assert isinstance(dec.parent_logit_mlp, torch.nn.Module)
    assert isinstance(dec.decoder_init, torch.nn.Module)
    assert isinstance(dec.node_feature_decoder, torch.nn.Module)
    assert dec.node_updater.hidden_dim == 32

    # Forward behaviour
    dec.train()
    out = dec(latent, teacher_forcing_targets=teacher)
    assert isinstance(out, list)
    assert len(out) == 1

    L, X, logp = out[0]
    assert L.shape == teacher.shape[1:]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert X.shape[0] == teacher.shape[1]
    assert X.shape[1] == 8   # from deep_node_feature_decoder_args
    assert logp is not None

# -------------------------------------------------------------------------
# Backward pass gradient flow through full decoder with deep components
# -------------------------------------------------------------------------


def test_full_decoder_gradient_flow_deep_components(
    gru_args, gru_kwargs,
    deep_parent_logit_mlp_type, deep_parent_logit_mlp_args, deep_parent_logit_mlp_kwargs,
    deep_decoder_init_type, deep_decoder_init_args, deep_decoder_init_kwargs,
    deep_node_feature_decoder_type, deep_node_feature_decoder_args, deep_node_feature_decoder_kwargs,
    teacher_forcing_targets_small
):
    """
    Ensure that the FULL decoder (deep parent MLP, deep init, deep node-feature decoder)
    has proper end-to-end gradient flow. All parameters must receive a non-None gradient.
    """

    # Build full model
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,

        parent_logit_mlp_type=deep_parent_logit_mlp_type,
        parent_logit_mlp_args=deep_parent_logit_mlp_args,
        parent_logit_mlp_kwargs=deep_parent_logit_mlp_kwargs,

        decoder_init_type=deep_decoder_init_type,
        decoder_init_args=deep_decoder_init_args,
        decoder_init_kwargs=deep_decoder_init_kwargs,

        node_feature_decoder_type=deep_node_feature_decoder_type,
        node_feature_decoder_args=deep_node_feature_decoder_args,
        node_feature_decoder_kwargs=deep_node_feature_decoder_kwargs,

        ancestor_suppression_strength=1.0,
    )

    dec.train()

    # Latent batch
    z = torch.randn(1, 32, requires_grad=True)

    # Teacher forcing batch (must match N × N)
    teacher = teacher_forcing_targets_small.unsqueeze(0)

    # Forward
    out = dec(z, teacher_forcing_targets=teacher)
    assert isinstance(out, list) and len(out) == 1
    L, X, logp = out[0]
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))

    # Scalar loss that pulls on ALL modules
    # Combine link reconstruction + node features + likelihood
    loss = L.sum()
    if X is not None:
        loss = loss + X.sum()
    if logp is not None:
        loss = loss - logp.sum()

    loss.backward()

    # Check every parameter receives gradient
    for name, p in dec.named_parameters():
        assert p.grad is not None, f"Parameter {name} did not receive gradient"

# -------------------------------------------------------------------------
# reconstruct_link_matrix
# -------------------------------------------------------------------------

def test_reconstruct_link_matrix_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    z = torch.randn(2, 32)
    atom_count = 4

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )
    dec.eval()

    L = dec.reconstruct_link_matrix(z, atom_count)[0]

    assert isinstance(L, torch.Tensor)
    assert L.shape == (atom_count, atom_count)
    assert L.dtype == torch.float32
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert torch.all((L_dense == 0) | (L_dense == 1))


def test_reconstruct_link_matrix_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
):
    z = torch.randn(32)
    atom_count = 4

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )
    dec.eval()

    L = dec.reconstruct_link_matrix(z, atom_count)

    assert isinstance(L, torch.Tensor)
    assert L.shape == (atom_count, atom_count)
    assert L.dtype == torch.float32
    L_dense = _maybe_dense(L)
    assert torch.allclose(L_dense, torch.triu(L_dense))
    assert torch.all((L_dense == 0) | (L_dense == 1))

# -------------------------------------------------------------------------
# reconstruct_node_features
# -------------------------------------------------------------------------

def test_reconstruct_node_features_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs
):
    z = torch.randn(1, 32)
    atom_count = 4

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
        node_feature_decoder_type=node_feature_decoder_type,
        node_feature_decoder_args=node_feature_decoder_args,
        node_feature_decoder_kwargs=node_feature_decoder_kwargs,
    )
    dec.eval()

    L, X = dec.reconstruct_node_features(z, atom_count)[0]

    # L must be a square adjacency matrix
    assert L.shape == (atom_count, atom_count)
    L_dense = _maybe_dense(L)
    assert torch.all((L_dense == 0) | (L_dense == 1))

    # X must exist because node_feature_decoder is configured
    assert X is not None
    assert X.shape[0] == atom_count
    assert X.shape[1] == 4 

def test_reconstruct_node_features_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs
):
    z = torch.randn(32)
    atom_count = 4

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
        node_feature_decoder_type=node_feature_decoder_type,
        node_feature_decoder_args=node_feature_decoder_args,
        node_feature_decoder_kwargs=node_feature_decoder_kwargs,
    )
    dec.eval()

    L, X = dec.reconstruct_node_features(z, atom_count)

    # L must be a square adjacency matrix
    assert L.shape == (atom_count, atom_count)
    L_dense = _maybe_dense(L)
    assert torch.all((L_dense == 0) | (L_dense == 1))

    # X must exist because node_feature_decoder is configured
    assert X is not None
    assert X.shape[0] == atom_count
    assert X.shape[1] == 4 

# -------------------------------------------------------------------------
# reconstruct_node_features must raise without node_feature_decoder
# -------------------------------------------------------------------------

def test_reconstruct_node_features_without_decoder_raises(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs
):
    z = torch.randn(1, 32)
    atom_count = 4

    # Construct decoder WITHOUT node_feature_decoder
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.eval()

    # Must raise because node_feature_decoder is None
    with pytest.raises(RuntimeError):
        dec.reconstruct_node_features(z, atom_count)

# -------------------------------------------------------------------------
# compute_normalized_log_likelihood
# -------------------------------------------------------------------------

def test_compute_normalized_log_likelihood_single(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_small
):
    z = torch.randn(32)

    teacher = teacher_forcing_targets_small

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.train()

    ll = dec.compute_normalized_log_likelihood(z, teacher)

    assert isinstance(ll, torch.Tensor)
    assert ll.numel() == 1
    # Normalized log-likelihood must be finite
    assert torch.isfinite(ll)
    score = dec.score(z, teacher)
    assert score.decision_count == 2
    torch.testing.assert_close(ll * score.decision_count, score.log_prob)


def test_compute_normalized_log_likelihood_batched(
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    teacher_forcing_targets_small
):
    z = torch.randn(2, 32)

    teacher_batch = torch.stack(
        [teacher_forcing_targets_small, teacher_forcing_targets_small], dim=0
    )

    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
    )

    dec.train()

    ll_batch = dec.compute_normalized_log_likelihood(z, teacher_batch)

    assert isinstance(ll_batch, torch.Tensor)
    assert ll_batch.shape == (2,)
    assert torch.isfinite(ll_batch).all()

# -------------------------------------------------------------------------
# save/load equivalence test
# -------------------------------------------------------------------------

def test_save_and_load_equivalence(
    tmp_path,
    full_decoder_config,
    gru_args, gru_kwargs,
    parent_logit_mlp_type, parent_logit_mlp_args, parent_logit_mlp_kwargs,
    decoder_init_type, decoder_init_args, decoder_init_kwargs,
    node_feature_decoder_type, node_feature_decoder_args, node_feature_decoder_kwargs
):
    # Build model
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=parent_logit_mlp_type,
        parent_logit_mlp_args=parent_logit_mlp_args,
        parent_logit_mlp_kwargs=parent_logit_mlp_kwargs,
        decoder_init_type=decoder_init_type,
        decoder_init_args=decoder_init_args,
        decoder_init_kwargs=decoder_init_kwargs,
        node_feature_decoder_type=node_feature_decoder_type,
        node_feature_decoder_args=node_feature_decoder_args,
        node_feature_decoder_kwargs=node_feature_decoder_kwargs,
        ancestor_suppression_strength=full_decoder_config["ancestor_suppression_strength"],
    )

    # Save
    save_path = tmp_path / "decoder_test_weights.pt"
    dec.save(str(save_path))

    # Load
    dec2 = QG.models.AutoregressiveDecoder.load(str(save_path), full_decoder_config)

    # Compare parameter shapes and values
    for (n1, p1), (n2, p2) in zip(dec.named_parameters(), dec2.named_parameters()):
        assert n1 == n2
        assert p1.shape == p2.shape
        assert torch.allclose(p1, p2)


def test_named_parameters_include_expected_modules(
    gru_args, gru_kwargs,
    deep_parent_logit_mlp_type, deep_parent_logit_mlp_args, deep_parent_logit_mlp_kwargs,
    deep_decoder_init_type, deep_decoder_init_args, deep_decoder_init_kwargs,
    deep_node_feature_decoder_type, deep_node_feature_decoder_args, deep_node_feature_decoder_kwargs,
):
    dec = QG.models.AutoregressiveDecoder(
        gru_args=gru_args,
        gru_kwargs=gru_kwargs,
        parent_logit_mlp_type=deep_parent_logit_mlp_type,
        parent_logit_mlp_args=deep_parent_logit_mlp_args,
        parent_logit_mlp_kwargs=deep_parent_logit_mlp_kwargs,
        decoder_init_type=deep_decoder_init_type,
        decoder_init_args=deep_decoder_init_args,
        decoder_init_kwargs=deep_decoder_init_kwargs,
        node_feature_decoder_type=deep_node_feature_decoder_type,
        node_feature_decoder_args=deep_node_feature_decoder_args,
        node_feature_decoder_kwargs=deep_node_feature_decoder_kwargs,
    )

    param_names = [name for name, _ in dec.named_parameters()]
    for module_name in ("node_updater", "parent_logit_mlp", "decoder_init", "node_feature_decoder"):
        module = getattr(dec, module_name)
        assert module is not None
        assert any(name.startswith(f"{module_name}.") for name in param_names)


@pytest.fixture
def contract_decoder():
    return QG.models.AutoregressiveDecoder(
        gru_args=[4, 4],
        parent_logit_mlp_type=torch.nn.Linear,
        parent_logit_mlp_args=[8, 1],
    ).eval()


def test_chain_round_trips_with_binary_target_dtypes(contract_decoder):
    z = torch.randn(4)
    chain = torch.tensor([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    _, _, expected_score = contract_decoder(z, chain.float())
    for target in (chain, chain.bool(), chain.double()):
        links, _, score = contract_decoder(z, target)
        torch.testing.assert_close(links.to_dense(), chain.float())
        torch.testing.assert_close(score, expected_score)

    with pytest.raises(ValueError, match="orientation"):
        contract_decoder(z, chain.T)


@pytest.mark.parametrize(
    ("target", "error"),
    [
        (torch.eye(2), "orientation"),
        (torch.tensor([[0., 0.5], [0., 0.]]), "finite binary"),
        (torch.tensor([[0., float("nan")], [0., 0.]]), "finite binary"),
        (torch.tensor([[0., float("inf")], [0., 0.]]), "finite binary"),
        (torch.zeros(2, 3), "square shape"),
        (torch.zeros(0, 0), "nonempty square shape"),
        (torch.zeros(2, 2).to_sparse(), "to_dense"),
    ],
)
def test_invalid_target_rejected(contract_decoder, target, error):
    with pytest.raises(ValueError, match=error):
        contract_decoder.autoregressive_decode(torch.randn(4), target)


@pytest.mark.parametrize("count", [0, -1, 2.5, 2.0, True, "2", torch.tensor(2)])
def test_invalid_atom_count_rejected(contract_decoder, count):
    with pytest.raises(ValueError, match="positive integer"):
        contract_decoder(torch.randn(4), atom_count=count)


@pytest.mark.parametrize("z", [torch.zeros(4, dtype=torch.int64), torch.zeros(1, 2, 4), torch.zeros(0, 4)])
def test_invalid_latent_rejected(contract_decoder, z):
    with pytest.raises(ValueError, match="latent"):
        contract_decoder(z, atom_count=2)


@pytest.mark.parametrize("size", [1, 3])
def test_batched_target_and_count_cardinalities(contract_decoder, size):
    z = torch.randn(2, 4)
    targets = [torch.zeros(2, 2)] * size
    for batch_targets in (targets, torch.stack(targets)):
        with pytest.raises(ValueError, match=f"Expected 2 teacher-forcing targets, got {size}"):
            contract_decoder(z, batch_targets)
    with pytest.raises(ValueError, match=f"Expected 2 atom counts, got {size}"):
        contract_decoder(z, atom_count=[2] * size)


def test_batch_validates_every_graph_before_growth(contract_decoder, monkeypatch):
    def unexpected_growth(_):
        pytest.fail("Graph growth started before validation finished")

    monkeypatch.setattr(contract_decoder, "init_state", unexpected_growth)
    z = torch.randn(2, 4)
    targets = [torch.zeros(1, 1), torch.zeros(4, 4)]
    with pytest.raises(ValueError, match="graph 1: atom_count 3 does not match target size 4"):
        contract_decoder(z, targets, atom_count=[1, 3])
    with pytest.raises(ValueError, match="graph 1: atom_count must be a positive integer"):
        contract_decoder(z, atom_count=[1, False])


@pytest.mark.parametrize("with_features", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_singleton_and_edgeless_graphs_in_mixed_batch(contract_decoder, with_features, device):
    if with_features:
        contract_decoder.node_feature_decoder = torch.nn.Linear(4, 2)
    contract_decoder.to(device)
    z = torch.randn(2, 4, device=device)
    targets = [torch.zeros(1, 1), torch.zeros(4, 4)]
    forced = contract_decoder(z, targets, atom_count=[1, 4])
    sampled = contract_decoder(z, atom_count=(1, 4))
    for outputs in (forced, sampled):
        for size, (links, features, _) in zip((1, 4), outputs):
            assert links.shape == (size, size)
            assert links.device == z.device
            if with_features:
                assert features.shape == (size, 2)
                assert features.device == z.device
            else:
                assert features is None
        assert outputs[0][0]._nnz() == 0

    assert forced[1][0]._nnz() == 0
    assert sampled[0][2] is None
    assert forced[0][2].shape == ()
    assert forced[0][2].item() == 0
    assert forced[1][2].item() < 0
    assert all(score.device == z.device for _, _, score in forced)
    scores = contract_decoder.score(z, targets, atom_count=[1, 4])
    assert [score.decision_count for score in scores] == [0, 6]
    for score, (links, features, log_prob) in zip(scores, forced):
        torch.testing.assert_close(score.links, links)
        torch.testing.assert_close(score.node_features, features)
        torch.testing.assert_close(score.log_prob, log_prob)
    normalized = contract_decoder.compute_normalized_log_likelihood(z, targets)
    torch.testing.assert_close(normalized, torch.stack((forced[0][2], forced[1][2] / 6)))
    contract_decoder.train()
    singleton_score = contract_decoder.compute_normalized_log_likelihood(z[0], targets[0])
    torch.testing.assert_close(singleton_score, z.new_zeros(()))

    singleton_scores = contract_decoder.compute_normalized_log_likelihood(z, [targets[0], targets[0]])
    torch.testing.assert_close(singleton_scores, z.new_zeros(2))


def _cover_decoder(logit=0, dtype=torch.float64, **kwargs):
    decoder = QG.models.AutoregressiveDecoder(
        parent_logit_mlp_type=torch.nn.Linear,
        parent_logit_mlp_args=[8, 1],
        gru_args=[4, 4],
        **kwargs,
    ).to(dtype).eval()
    with torch.no_grad():
        decoder.parent_logit_mlp.weight.zero_()
        decoder.parent_logit_mlp.bias.fill_(logit)
    return decoder


def _cover_target(size, edges):
    target = torch.zeros(size, size, dtype=torch.bool)
    for parent, child in edges:
        target[parent, child] = True
    return target


def _reduce_closure(links):
    closure = links.clone()
    for middle in range(len(closure)):
        closure |= closure[:, middle, None] & closure[None, middle, :]
    reachability = closure.to(torch.int64)
    return closure & ((reachability @ reachability) == 0)


@pytest.mark.parametrize("strength", [0.0, 0.7, 2.0])
def test_legacy_suppression_strength_requires_migration(strength, full_decoder_config):
    with pytest.raises(ValueError, match="Remove ancestor_suppression_strength.*set it to 1.0"):
        _cover_decoder(ancestor_suppression_strength=strength)
    with pytest.raises(ValueError, match="Remove ancestor_suppression_strength.*set it to 1.0"):
        QG.models.AutoregressiveDecoder.from_config(
            {**full_decoder_config, "ancestor_suppression_strength": strength}
        )


@pytest.mark.parametrize("has_prefix_edge", [False, True])
def test_zero_logits_column_distribution(has_prefix_edge):
    decoder = _cover_decoder()
    z = torch.zeros(4, dtype=torch.float64)
    prefix_edges = [(0, 1)] if has_prefix_edge else []
    prefix = decoder.score(z, _cover_target(2, prefix_edges))
    parent_sets = [(), (0,), (1,), (0, 1)]
    expected = [0.25, 0.25, 0.5] if has_prefix_edge else [0.25] * 4

    with torch.no_grad():
        probabilities = []
        for parents, probability in zip(parent_sets, expected):
            target = _cover_target(3, prefix_edges + [(parent, 2) for parent in parents])
            score = decoder.score(z, target, atom_count=3)
            assert isinstance(score, QG.models.GraphScore)
            assert score.node_features is None
            assert score.log_prob.shape == ()
            assert score.log_prob.dtype == torch.float64
            assert score.decision_count == (2 if has_prefix_edge and parents == (1,) else 3)
            assert torch.equal(score.links.to_dense().bool(), target)
            conditional = (score.log_prob - prefix.log_prob).exp()
            torch.testing.assert_close(conditional, z.new_tensor(probability))
            probabilities.append(conditional)
        torch.testing.assert_close(torch.stack(probabilities).sum(), z.new_tensor(1))
        if has_prefix_edge:
            target = _cover_target(3, [(0, 1), (0, 2), (1, 2)])
            with pytest.raises(ValueError, match=r"graph 0, column 2: redundant parent 0"):
                decoder.score(z, target)


def test_ordered_cover_scores_sum_to_one_through_four_nodes():
    decoder = _cover_decoder()
    z = torch.arange(4, dtype=torch.float64)
    with torch.no_grad():
        # Nonconstant logits depend on the accepted node states as well as z.
        decoder.parent_logit_mlp.weight.copy_(z.new_tensor([[
            0.5, 0.3, -0.5, 0.2, 0.4, -0.3, -0.15, 0.25,
        ]]))
        for size in range(1, 5):
            slots = [(parent, child) for child in range(size) for parent in range(child)]
            probabilities = []
            for bits in range(1 << len(slots)):
                target = _cover_target(size, [edge for i, edge in enumerate(slots) if bits & (1 << i)])
                if torch.equal(target, _reduce_closure(target)):
                    score = decoder.score(z, target)
                    probabilities.append(score.log_prob.exp())
                else:
                    with pytest.raises(ValueError, match="redundant parent"):
                        decoder.score(z, target)
            torch.testing.assert_close(
                torch.stack(probabilities).sum(), z.new_tensor(1), atol=1e-12, rtol=0
            )


def test_diamond_and_long_chain_shortcut():
    decoder = _cover_decoder()
    z = torch.zeros(2, 4, dtype=torch.float64)
    diamond = _cover_target(4, [(0, 1), (0, 2), (1, 3), (2, 3)])
    chain = _cover_target(6, [(i, i + 1) for i in range(5)])
    scores = decoder.score(z, [diamond, chain], atom_count=[4, 6])
    assert [score.decision_count for score in scores] == [5, 5]
    for score, target in zip(scores, (diamond, chain)):
        assert torch.equal(score.links.to_dense().bool(), target)

    chain[0, 5] = True
    with pytest.raises(ValueError, match=r"graph 1, column 5: redundant parent 0"):
        decoder.score(z, [diamond, chain])


def test_rollout_samples_only_covers_and_matches_zero_logit_scores():
    decoder = _cover_decoder()
    z = torch.zeros(4, dtype=torch.float64)
    conditional_counts = {(): 0, (0,): 0, (1,): 0}

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(791)
        for _ in range(512):
            links, _, log_prob = decoder(z, atom_count=3)
            assert log_prob is None
            target = links.to_dense().bool()
            assert torch.equal(target, _reduce_closure(target))
            if target[0, 1]:
                parent_set = tuple(target[:, 2].nonzero().flatten().tolist())
                conditional_counts[parent_set] += 1
        for _ in range(32):
            links, _, _ = decoder(z, atom_count=6)
            target = links.to_dense().bool()
            assert torch.equal(target, _reduce_closure(target))

    prefix_count = sum(conditional_counts.values())
    for parents, expected in zip(conditional_counts, (0.25, 0.25, 0.5)):
        assert conditional_counts[parents] / prefix_count == pytest.approx(expected, abs=0.10)


@pytest.mark.parametrize("logit, observed, gradient", [(100, False, -1), (-100, True, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_wrong_saturated_logits_have_finite_score_and_gradient(logit, observed, gradient, dtype):
    decoder = _cover_decoder(logit, dtype=dtype)
    z = torch.zeros(4, dtype=dtype)
    target = _cover_target(2, [(0, 1)] if observed else [])
    result = decoder.score(z, target)
    assert result.decision_count == 1
    torch.testing.assert_close(result.log_prob, torch.tensor(-100.0))
    result.log_prob.backward()
    torch.testing.assert_close(decoder.parent_logit_mlp.bias.grad, z.new_tensor([gradient]))


def test_blocked_parent_logit_has_zero_gradient():
    decoder = _cover_decoder()
    z = torch.zeros(4, dtype=torch.float64)
    column_logits = []

    def retain_logit_gradients(module, inputs, output):
        output.retain_grad()
        column_logits.append(output)

    decoder.parent_logit_mlp.register_forward_hook(retain_logit_gradients)
    result = decoder.score(z, _cover_target(3, [(0, 1), (1, 2)]))
    result.log_prob.backward()
    assert len(column_logits) == 2
    torch.testing.assert_close(column_logits[1].grad, z.new_tensor([[0], [0.5]]))


def test_cover_score_under_cpu_bfloat16_autocast():
    decoder = _cover_decoder(100, dtype=torch.float32)
    z = torch.zeros(4)
    head_dtypes = []
    decoder.parent_logit_mlp.register_forward_hook(
        lambda module, inputs, output: head_dtypes.append(output.dtype)
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = decoder.score(z, _cover_target(3, [(0, 1), (1, 2)]))
    assert head_dtypes == [torch.bfloat16, torch.bfloat16]
    assert result.decision_count == 2
    torch.testing.assert_close(result.log_prob, torch.tensor(0.0))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = decoder.score(z, _cover_target(2, []))
    torch.testing.assert_close(result.log_prob, torch.tensor(-100.0))
    result.log_prob.backward()
    torch.testing.assert_close(decoder.parent_logit_mlp.bias.grad, torch.tensor([-1.0]))


def test_decoder_requires_equal_gru_widths():
    with pytest.raises(ValueError, match="equal input_dim and hidden_dim"):
        QG.models.AutoregressiveDecoder(gru_args=[3, 2], parent_logit_mlp_type=torch.nn.Identity())


@pytest.mark.parametrize("from_config", [False, True])
def test_decoder_rejects_unknown_aggregation_method(from_config):
    config = {
        "gru_args": [2, 2],
        "gru_aggregation_method": "median",
        "parent_logit_mlp_type": torch.nn.Linear(4, 1),
    }
    decoder_type = QG.models.AutoregressiveDecoder
    if from_config:
        with pytest.raises(jsonschema.ValidationError, match="gru_aggregation_method"):
            decoder_type.from_config(config)
    else:
        with pytest.raises(ValueError, match="aggregation_method"):
            decoder_type(**config)


@pytest.mark.parametrize("initializer", [None, torch.nn.Linear(3, 4), lambda z: z[:2][None]])
def test_decoder_validates_initial_hidden_vector(initializer):
    decoder = QG.models.AutoregressiveDecoder(
        gru_args=[2, 2],
        parent_logit_mlp_type=torch.nn.Linear(5, 1),
        decoder_init_type=initializer,
    )
    with pytest.raises(ValueError, match=r"decoder_init.*shape \[2\]"):
        decoder.score(torch.ones(3), _cover_target(1, []))


def test_vector_and_column_logit_heads_agree_for_single_candidate():
    def column_head(inputs):
        return inputs[:, :1]

    decoder = QG.models.AutoregressiveDecoder(gru_args=[2, 2], parent_logit_mlp_type=column_head)
    latent = torch.tensor([0.75, -0.5])
    target = _cover_target(2, [(0, 1)])
    column_score = decoder.score(latent, target)
    decoder = QG.models.AutoregressiveDecoder(gru_args=[2, 2], parent_logit_mlp_type=lambda x: x[:, 0])
    vector_score = decoder.score(latent, target)
    assert vector_score.decision_count == column_score.decision_count == 1
    torch.testing.assert_close(vector_score.log_prob, column_score.log_prob)


@pytest.mark.parametrize("head", [lambda x: x[:, :2], lambda x: x[0, 0], lambda x: x[:, :1, None]])
def test_decoder_rejects_incorrect_parent_logit_shapes(head):
    decoder = QG.models.AutoregressiveDecoder(gru_args=[2, 2], parent_logit_mlp_type=head)
    with pytest.raises(ValueError, match="parent_logit_mlp.*shape"):
        decoder.score(torch.ones(2), _cover_target(2, []))


@pytest.mark.parametrize("head", [lambda x: x[:, 0], lambda x: x[:1]])
def test_decoder_rejects_incorrect_node_feature_shapes(head):
    decoder = QG.models.AutoregressiveDecoder(
        gru_args=[2, 2],
        parent_logit_mlp_type=torch.nn.Linear(4, 1),
        node_feature_decoder_type=head,
    )
    with pytest.raises(ValueError, match="node_feature_decoder.*one row per node"):
        decoder.score(torch.ones(2), _cover_target(2, []))


def test_decoder_feature_states_include_roots_and_final_node():
    decoder = QG.models.AutoregressiveDecoder(
        gru_args=[2, 2],
        parent_logit_mlp_type=torch.nn.Linear(5, 1),
        decoder_init_type=lambda z: z[:2],
        node_feature_decoder_type=torch.nn.Identity,
    )
    latent = torch.tensor([0.4, 0.6, 0.8])
    singleton = decoder.score(latent, _cover_target(1, []))
    torch.testing.assert_close(singleton.node_features, latent[:2][None])

    result = decoder.score(latent, _cover_target(3, [(0, 2), (1, 2)]))
    root_states = latent[:2].expand(2, -1)
    final_state = decoder.node_updater(root_states)
    torch.testing.assert_close(result.node_features, torch.cat([root_states, final_state[None]]))


def test_actual_branching_score_trains_active_decoder_weights():
    class Pool(torch.nn.Linear):
        def forward(self, parent_states):
            return super().forward(parent_states.mean(dim=0))

    pool = Pool(2, 2)
    decoder = QG.models.AutoregressiveDecoder(
        gru_args=[2, 2],
        gru_aggregation_method="mlp",
        gru_pooling_mlp_type=pool,
        parent_logit_mlp_type=torch.nn.Linear(5, 1),
        decoder_init_type=torch.nn.Linear(3, 2),
    )
    with torch.no_grad():
        for parameter in decoder.parameters():
            parameter.fill_(0.2)

    updater = decoder.node_updater
    pool_weight_keys = [key for key in decoder.state_dict() if "pooling" in key and key.endswith("weight")]
    assert pool_weight_keys == ["node_updater.pooling_mlp.weight"]
    latent = torch.tensor([0.4, 0.6, 0.8])
    diamond = _cover_target(4, [(0, 1), (0, 2), (1, 3), (2, 3)])
    decoder.score(latent, diamond).log_prob.backward()

    for parameter in (
        decoder.decoder_init.weight,
        pool.weight,
        updater.gru.weight_ih,
        updater.gru.bias_ih,
        updater.gru.bias_hh,
        decoder.parent_logit_mlp.weight,
        decoder.parent_logit_mlp.bias,
    ):
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0

@pytest.mark.parametrize("precision", ["float32", "float64", "bfloat16_autocast"])
def test_vectorized_cover_scores_and_gradients_match_sequential_reference(precision):
    from copy import deepcopy
    from contextlib import nullcontext

    dtype = torch.float64 if precision == "float64" else torch.float32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(791)
        decoder = QG.models.AutoregressiveDecoder(
            gru_args=[4, 4],
            parent_logit_mlp_type=torch.nn.Sequential(
                torch.nn.Linear(8, 8), torch.nn.SiLU(), torch.nn.Linear(8, 1)
            ),
            node_feature_decoder_type=torch.nn.Linear(4, 3),
        ).to(dtype)
        reference = deepcopy(decoder)
        z = torch.randn(3, 4, dtype=dtype, requires_grad=True)
    reference_z = z.detach().clone().requires_grad_()
    targets = [
        _cover_target(7, [(i, i + 1) for i in range(6)]),
        _cover_target(9, [(parent, child) for layer in (0, 3)
                          for parent in range(layer, layer + 3)
                          for child in range(layer + 3, layer + 6)]),
        _cover_target(1, []),
    ]
    context = (
        torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        if precision == "bfloat16_autocast" else nullcontext()
    )
    with context:
        actual = decoder.score(z, targets)
        expected = [_sequential_cover_score(reference, latent, target)
                    for latent, target in zip(reference_z, targets)]
        for result, target, (count, score, features) in zip(actual, targets, expected):
            assert result.decision_count == count
            assert torch.equal(result.links.to_dense().bool(), target)
            torch.testing.assert_close(result.log_prob, score, rtol=0, atol=0)
            torch.testing.assert_close(result.node_features, features, rtol=0, atol=0)
        actual_loss = sum(result.log_prob + result.node_features.to(dtype).square().sum()
                          for result in actual)
        expected_loss = sum(score + features.to(dtype).square().sum()
                            for _, score, features in expected)
    actual_loss.backward()
    expected_loss.backward()
    torch.testing.assert_close(z.grad, reference_z.grad, rtol=0, atol=0)
    for (name, param), (reference_name, reference_param) in zip(
        decoder.named_parameters(), reference.named_parameters()
    ):
        assert name == reference_name
        assert param.grad is not None
        torch.testing.assert_close(param.grad, reference_param.grad, rtol=0, atol=0)


def _sequential_cover_score(decoder, z, target):
    states = [decoder.init_state(z)]
    reach = [set()]
    logprobs = []
    count = 0
    for child in range(1, len(target)):
        previous = torch.stack(states)
        logits = decoder.parent_logit_mlp(
            torch.cat((previous, z.expand(child, -1)), dim=1)
        )[:, 0]
        if logits.dtype == torch.bfloat16:
            logits = logits.float()
        blocked = set()
        accepted = []
        eligible = []
        for candidate in reversed(range(child)):
            if candidate in blocked:
                assert not target[candidate, child]
                continue
            eligible.append(candidate)
            if target[candidate, child]:
                accepted.append(candidate)
                blocked.update(reach[candidate])
        eligible.reverse()
        accepted.reverse()
        signs = target[eligible, child]
        selected = logits[eligible]
        logprobs.append(torch.nn.functional.logsigmoid(
            torch.where(signs, selected, -selected)
        ).sum())
        count += len(eligible)
        reach.append(blocked | set(accepted))
        states.append(decoder.node_updater(previous[accepted]) if accepted else states[0])
    score = torch.stack(logprobs).sum() if logprobs else z.new_zeros(())
    return count, score, decoder.node_feature_decoder(torch.stack(states))


def test_cover_score_reports_first_redundant_parent_in_descending_order():
    decoder = _cover_decoder()
    target = _cover_target(5, [(0, 1), (1, 2), (2, 3), (0, 4), (1, 4), (3, 4)])
    with pytest.raises(ValueError, match=r"graph 0, column 4: redundant parent 1"):
        decoder.score(torch.zeros(4, dtype=torch.float64), target)


def test_same_seed_replays_cover_samples_with_matching_scores():
    decoder = _cover_decoder()
    z = torch.zeros(4, dtype=torch.float64)
    first, second = (torch.Generator().manual_seed(791) for _ in range(2))
    with torch.no_grad():
        for size in (1, 4, 9, 17):
            sampled, _, _ = decoder(z, atom_count=size, generator=first)
            replay, _, _ = decoder(z, atom_count=size, generator=second)
            torch.testing.assert_close(sampled, replay)
            target = sampled.to_dense().bool()
            assert torch.equal(target, _reduce_closure(target))
            assert torch.isfinite(decoder.score(z, target).log_prob)


def test_parent_step_context_changes_root_logit_without_looking_at_targets():
    decoder = QG.models.AutoregressiveDecoder.from_config({
        "gru_args": [2, 2],
        "parent_logit_mlp_type": torch.nn.Linear,
        "parent_logit_mlp_args": [5, 1],
        "parent_step_context": True,
    })
    head = decoder.parent_logit_mlp
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.5, 0.5, 0.5, 0.5, 2.0]]))
        head.bias.zero_()

    def trace(target):
        steps = []
        with torch.no_grad(), head.register_forward_hook(
            lambda _module, args, output: steps.append((args[0], output))
        ):
            decoder.score(torch.zeros(2), target)
        return steps

    empty = torch.zeros((4, 4), dtype=torch.bool)
    chain_suffix = empty.clone()
    chain_suffix[0, 2] = chain_suffix[2, 3] = True
    first, second = trace(empty), trace(chain_suffix)
    inputs, logits = zip(*first)
    torch.testing.assert_close(inputs[0][0, :-1], inputs[1][0, :-1])
    torch.testing.assert_close(
        torch.stack([logit[0, 0] for logit in logits]), torch.tensor([2 / 3, 4 / 3, 2.0]),
    )
    for (first_input, first_logits), (second_input, second_logits) in zip(first[:2], second[:2]):
        torch.testing.assert_close(first_input, second_input)
        torch.testing.assert_close(first_logits, second_logits)


def test_parent_prefix_context_changes_after_the_first_accepted_link():
    decoder = QG.models.AutoregressiveDecoder.from_config({
        "gru_args": [2, 2],
        "parent_logit_mlp_type": torch.nn.Linear,
        "parent_logit_mlp_args": [6, 1],
        "parent_step_context": True,
        "parent_prefix_context": True,
    })
    head = decoder.parent_logit_mlp
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, -1] = 1.0
        head.bias.zero_()
        decoder.prefix_projection.weight.fill_(1)
        gru = decoder.node_updater.gru
        for parameter in gru.parameters():
            parameter.zero_()
        gru.bias_ih[-2:].fill_(1)

    def trace(target):
        steps = []
        with torch.no_grad(), head.register_forward_hook(
            lambda _module, _args, output: steps.append(output)
        ):
            decoder.score(torch.zeros(2), target)
        return steps

    empty = _cover_target(4, [])
    suffix = _cover_target(4, [(0, 2), (2, 3)])
    empty_logits, suffix_logits = trace(empty), trace(suffix)
    for lhs, rhs in zip(empty_logits[:2], suffix_logits[:2]):
        torch.testing.assert_close(lhs, rhs)
    assert empty_logits[2][0, 0] == 0
    assert suffix_logits[2][0, 0] > 0


def test_parent_birth_position_distinguishes_roots_in_scoring_and_sampling():
    config = {
        "gru_args": [2, 2],
        "parent_logit_mlp_type": torch.nn.Linear,
        "parent_logit_mlp_args": [5, 1],
        "parent_step_context": True,
    }
    legacy = QG.models.AutoregressiveDecoder.from_config(config).eval()
    assert legacy.parent_birth_position is False
    decoder = QG.models.AutoregressiveDecoder.from_config(
        dict(config, parent_birth_position=True, parent_logit_mlp_args=[6, 1])
    ).eval()
    head = decoder.parent_logit_mlp
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0, 3.0]]))
        head.bias.fill_(-100)

    z = torch.zeros(2)
    empty = torch.zeros((4, 4), dtype=torch.bool)
    legacy.score(z, empty)
    traces = []

    def record(_module, inputs, output):
        traces.append((inputs[0].clone(), output.clone()))

    with torch.no_grad(), head.register_forward_hook(record):
        score = decoder.score(z, empty)
        scored = traces.copy()
        traces.clear()
        links, _, _ = decoder(z, atom_count=4, generator=torch.Generator().manual_seed(7))

    assert links._nnz() == 0
    assert score.decision_count == 6
    inputs, logits = scored[1]
    torch.testing.assert_close(inputs[0, :-1], inputs[1, :-1])
    torch.testing.assert_close(inputs[:, -2], torch.full((2,), 2 / 3))
    torch.testing.assert_close(inputs[:, -1], torch.tensor([0.0, 1 / 3]))
    torch.testing.assert_close(logits[1] - logits[0], torch.ones(1))
    for (score_inputs, score_logits), (sample_inputs, sample_logits) in zip(scored, traces, strict=True):
        torch.testing.assert_close(score_inputs, sample_inputs)
        torch.testing.assert_close(score_logits, sample_logits)
