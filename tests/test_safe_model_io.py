from __future__ import annotations

import importlib
import os

import pytest

os.environ.setdefault("TRADING_MODE", "paper")

from app.utils.safe_model_io import SecurityError, load_model, save_model


class TestSafeModelIO:
    def test_save_and_load_roundtrip(self, tmp_path):
        data = {"weights": [1.0, 2.0, 3.0], "name": "test"}
        path = tmp_path / "model.joblib"
        save_model(data, path)
        loaded = load_model(path)
        assert loaded == data

    def test_integrity_hash_created(self, tmp_path):
        path = tmp_path / "model.joblib"
        save_model({"a": 1}, path)
        hash_path = path.with_suffix(".joblib.sha256")
        assert hash_path.exists()
        assert len(hash_path.read_text().strip()) == 64  # SHA-256 hex

    def test_tampered_file_raises_error(self, tmp_path):
        path = tmp_path / "model.joblib"
        save_model({"a": 1}, path)
        original = path.read_bytes()
        path.write_bytes(original + b"tampered")
        with pytest.raises(SecurityError, match="tampered"):
            load_model(path)

    def test_missing_hash_warns_but_loads(self, tmp_path):
        path = tmp_path / "model.joblib"
        save_model({"a": 1}, path)
        path.with_suffix(".joblib.sha256").unlink()
        loaded = load_model(path)
        assert loaded == {"a": 1}

    def test_complex_objects(self, tmp_path):
        import numpy as np
        data = {"array": np.array([1, 2, 3]), "nested": {"key": "value"}}
        path = tmp_path / "complex.joblib"
        save_model(data, path)
        loaded = load_model(path)
        assert (loaded["array"] == data["array"]).all()
        assert loaded["nested"] == data["nested"]

    def test_non_dev_requires_explicit_model_hmac_secret(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "prod")
        monkeypatch.delenv("MODEL_HMAC_SECRET", raising=False)

        import app.utils.safe_model_io as safe_model_io_module

        with pytest.raises(RuntimeError, match="MODEL_HMAC_SECRET must be set outside dev"):
            importlib.reload(safe_model_io_module)

        monkeypatch.setenv("ENVIRONMENT", "dev")
        monkeypatch.delenv("MODEL_HMAC_SECRET", raising=False)
        importlib.reload(safe_model_io_module)

    def test_non_dev_refuses_model_without_hash(self, monkeypatch, tmp_path):
        import app.utils.safe_model_io as safe_model_io_module

        monkeypatch.setenv("ENVIRONMENT", "prod")
        monkeypatch.setenv("MODEL_HMAC_SECRET", "unit-test-secret")
        importlib.reload(safe_model_io_module)
        try:
            path = tmp_path / "model.joblib"
            safe_model_io_module.save_model({"a": 1}, path)
            assert safe_model_io_module.load_model(path) == {"a": 1}

            path.with_suffix(".joblib.sha256").unlink()
            with pytest.raises(safe_model_io_module.SecurityError, match="Refusing to load"):
                safe_model_io_module.load_model(path)
        finally:
            monkeypatch.setenv("ENVIRONMENT", "dev")
            monkeypatch.delenv("MODEL_HMAC_SECRET", raising=False)
            importlib.reload(safe_model_io_module)

    def test_secret_set_only_in_settings_is_used(self, monkeypatch):
        """A secret that lives in .env reaches Settings but not os.environ."""
        import app.utils.safe_model_io as safe_model_io_module
        from app.config import get_settings

        monkeypatch.delenv("ENVIRONMENT", raising=False)
        monkeypatch.delenv("MODEL_HMAC_SECRET", raising=False)
        monkeypatch.setattr(get_settings(), "environment", "prod")
        monkeypatch.setattr(get_settings(), "model_hmac_secret", "from-dotenv")
        try:
            importlib.reload(safe_model_io_module)  # must not raise
            assert safe_model_io_module._SECRET == b"from-dotenv"
        finally:
            monkeypatch.undo()
            importlib.reload(safe_model_io_module)
