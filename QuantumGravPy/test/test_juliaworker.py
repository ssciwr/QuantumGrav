import builtins
from unittest.mock import MagicMock

import QuantumGrav as QG
import pytest


@pytest.mark.julia_integration
def test_juliaworker_works(jlcall_args, jl_vars):
    jlworker = QG.JuliaWorker(
        jl_kwargs=jlcall_args,
        **jl_vars,
    )
    assert jlworker.jl_constructor_name == "Generator"
    assert jlworker.jl_generator is not None


def test_juliaworker_no_funcname(jlcall_args, jl_vars):
    with pytest.raises(ValueError, match="Julia function name must be provided."):
        QG.JuliaWorker(
            jl_kwargs=jlcall_args,
            jl_code_path=jl_vars["jl_code_path"],
            jl_constructor_name=None,
            jl_base_module_path=jl_vars["jl_base_module_path"],
            jl_dependencies=jl_vars["jl_dependencies"],
        )


def test_juliaworker_no_codepath(jlcall_args):
    with pytest.raises(ValueError, match="Julia code path must be provided."):
        QG.JuliaWorker(
            jl_kwargs=jlcall_args,
            jl_code_path=None,
            jl_constructor_name="Generator",
            jl_base_module_path="./QuantumGrav.jl",
            jl_dependencies=[
                "Distributions",
                "Random",
            ],
        )


@pytest.mark.parametrize(
    "failure",
    [
        ModuleNotFoundError("JuliaCall is unavailable", name="juliacall"),
        ModuleNotFoundError("JuliaCall dependency is unavailable", name="juliapkg"),
        RuntimeError("Julia failed to start"),
    ],
    ids=["bridge-missing", "dependency-missing", "runtime-failure"],
)
def test_juliaworker_import_failure(jl_vars, monkeypatch, failure):
    original_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name == "juliacall":
            raise failure
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    if getattr(failure, "name", None) == "juliacall":
        with pytest.raises(ImportError, match=r'pip install -e "\.\[julia\]"') as caught:
            QG.JuliaWorker(**jl_vars)
        assert caught.value.__cause__ is failure
    else:
        with pytest.raises(type(failure)) as caught:
            QG.JuliaWorker(**jl_vars)
        assert caught.value is failure


@pytest.mark.julia_integration
def test_juliaworker_jl_failure(jlcall_args, jl_vars, monkeypatch):
    import juliacall

    mock_module = MagicMock()
    mock_module.seval.side_effect = RuntimeError("Julia call failed.")

    monkeypatch.setattr(juliacall, "newmodule", lambda name: mock_module)

    with pytest.raises(RuntimeError, match="Julia call failed."):
        QG.JuliaWorker(
            jl_kwargs=jlcall_args,
            jl_code_path=jl_vars["jl_code_path"],
            jl_constructor_name=jl_vars["jl_constructor_name"],
            jl_base_module_path=jl_vars["jl_base_module_path"],
            jl_dependencies=jl_vars["jl_dependencies"],
        )


@pytest.mark.julia_integration
def test_juliaworker_jl_call(jlcall_args, jl_vars):
    jlworker = QG.JuliaWorker(
        jl_kwargs=jlcall_args,
        jl_code_path=jl_vars["jl_code_path"],
        jl_constructor_name=jl_vars["jl_constructor_name"],
        jl_base_module_path=jl_vars["jl_base_module_path"],
        jl_dependencies=jl_vars["jl_dependencies"],
    )

    batch = jlworker(5)
    assert len(batch) == 5
    assert all(
        key in batch[0]
        for key in [
            "dimension",
            "atomcount",
            "adjacency_matrix",
            "link_matrix",
            "max_pathlen_future",
            "max_pathlen_past",
        ]
    )


@pytest.mark.julia_integration
def test_julia_fixture_generator_continues_stream(create_data, julia_generator_constructor):
    _, generator = create_data

    def fingerprint(batch):
        return [
            (int(sample["atomcount"]), sample["adjacency_matrix"].to_numpy().tobytes())
            for sample in batch
        ]

    first, second = fingerprint(generator(5)), fingerprint(generator(5))
    assert first != second
    restarted = julia_generator_constructor({"seed": 42})
    assert first + second == fingerprint(restarted(10))
