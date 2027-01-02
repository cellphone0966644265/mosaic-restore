"""Model, loss, checkpoint and training/resume tests."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from core.env import is_oom
from core.losses import TotalLoss
from core.metrics import evaluate_restoration, edge_sharpness, mask_f1, psnr, ssim
from core.model import ModelConfig, TemporalGateMix, UnifiedChunkModel
from core.pipeline import load_checkpoint_model
from core.trainer import (
    Trainer,
    _generator_from_cfg,
    _prepare_log_file,
    load_checkpoint,
    load_train_config,
    resolve_steps_per_epoch,
    save_checkpoint,
    synthesize_chunk_batch,
)
from core.synthetic import GeneratorConfig, SphericalSyntheticMosaicGenerator
from conftest import tiny_train_config, write_tiny_dataset


def test_train_config_wires_dense_region_bounds(adapter):
    cfg = load_train_config(
        None,
        {
            "generator.min_regions": 10,
            "generator.max_regions": 20,
            "generator.zero_prob": 0.0,
        },
    )
    gen = _generator_from_cfg(cfg, adapter, seed=11)
    counts = [len(gen.sample_tracks(3)) for _ in range(12)]
    assert all(10 <= n <= 20 for n in counts)


def test_default_train_config_steps_all_by_default():
    cfg = load_train_config(None)
    assert cfg["train"]["steps_per_epoch"] == 0


def test_resolve_steps_per_epoch():
    assert resolve_steps_per_epoch(None, 5) == 5
    assert resolve_steps_per_epoch(0, 5) == 5
    assert resolve_steps_per_epoch("all", 5) == 5
    assert resolve_steps_per_epoch("0", 5) == 5
    assert resolve_steps_per_epoch(2, 5) == 2
    assert resolve_steps_per_epoch("3", 5) == 3


def test_train_config_steps_all_resolves_to_all_train_chunks(adapter, tmp_path):
    ds = __import__("conftest").write_tiny_dataset(tmp_path / "ds", adapter, height=64, frames=8, samples=1)
    cfg = tiny_train_config(
        tmp_path, ds, tmp_path / "ckpt", epochs=1, steps_per_epoch="all"
    )
    trainer = Trainer(cfg)
    assert len(trainer.train_indices) >= 2
    assert resolve_steps_per_epoch(cfg["train"]["steps_per_epoch"], len(trainer.train_indices)) == len(trainer.train_indices)


def test_model_forward_and_backward(device):
    torch.manual_seed(0)
    cfg = ModelConfig(mode="fast_restorer", base_channels=8, patch_channels=8, max_freq=16)
    model = UnifiedChunkModel(cfg).to(device)
    x = torch.rand(1, 3, 3, 32, 48, device=device)
    target = torch.rand(1, 3, 3, 32, 48, device=device)
    mask = (torch.rand(1, 3, 1, 32, 48, device=device) > 0.7).float()
    out = model(x, return_aux=True)
    assert out["restored"].shape == x.shape
    assert out["mask_logits"].shape == (1, 3, 2, 32, 48)
    assert out["masks"].shape == (1, 3, 2, 32, 48)
    assert float(torch.sigmoid(out["mask_logits"]).min()) >= 0.0
    assert torch.isfinite(out["restored"]).all()
    loss_fn = TotalLoss()
    losses = loss_fn(out["restored"], target, out["mask_logits"], mask)
    for k, v in losses.items():
        assert torch.isfinite(v), k
    losses["total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # hq mode & non-multiple-of-4 sizes
    hq = UnifiedChunkModel(ModelConfig(mode="hq_inpaint", base_channels=8, patch_channels=8, max_freq=16)).to(device)
    out2 = hq(torch.rand(1, 2, 3, 30, 42, device=device))
    assert out2["restored"].shape == (1, 2, 3, 30, 42)
    # temporal disabled works
    nt = UnifiedChunkModel(ModelConfig(mode="fast_restorer", base_channels=8, temporal=False, patch_channels=8)).to(device)
    assert nt(torch.rand(1, 2, 3, 16, 16, device=device))["restored"].shape == (1, 2, 3, 16, 16)


def test_temporal_gate_mix_taps_and_legacy_state_dict():
    torch.manual_seed(4)
    mix = TemporalGateMix(8)
    # Existing checkpoints must still load strictly (same parameter names/shapes).
    assert set(mix.state_dict()) == {"temporal_w", "gate.weight", "gate.bias"}
    x = torch.randn(2, 4, 8, 6, 10, requires_grad=True)
    y = mix(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    # T=1 is an identity pass-through.
    x1 = torch.randn(2, 1, 8, 6, 10)
    assert torch.equal(mix(x1), x1)
    # Explicit previous/current/next taps with replicate edges.
    with torch.no_grad():
        tw = torch.softmax(mix.temporal_w, dim=-1)
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        nxt = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
        mixed = (
            prev * tw[:, 0].view(1, 1, 8, 1, 1)
            + x * tw[:, 1].view(1, 1, 8, 1, 1)
            + nxt * tw[:, 2].view(1, 1, 8, 1, 1)
        )
        gate = torch.sigmoid(mix.gate(mixed.reshape(8, 8, 6, 10))).view(2, 4, 8, 6, 10)
        ref = x + mixed * gate
    assert torch.allclose(y, ref, atol=1e-6)
    y.square().mean().backward()
    assert x.grad is not None and mix.temporal_w.grad is not None and mix.gate.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU for Conv3d gfx1103/CUDA check")
@pytest.mark.parametrize("use_amp", [False, True])
def test_depthwise_temporal_conv3d_supported_on_gpu(use_amp):
    """Documented gfx1103 finding: depthwise 3x1x1 Conv3d forward/backward works
    in fp32 and bf16 autocast (no missing grouped-conv kernel workaround needed)."""
    torch.manual_seed(0)
    c, t, h, w = 8, 4, 8, 12
    x = torch.randn(1, c, t, h, w, device="cuda", requires_grad=True)
    weight = torch.randn(c, 1, 3, 1, 1, device="cuda", requires_grad=True)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.autocast("cuda", enabled=False)
    with ctx:
        y = torch.nn.functional.conv3d(x, weight, bias=None, groups=c, padding=(1, 0, 0))
    loss = y.float().square().mean()
    loss.backward()
    assert y.shape == x.shape and torch.isfinite(y.float()).all()
    assert x.grad is not None and weight.grad is not None
    assert torch.isfinite(x.grad).all() and torch.isfinite(weight.grad).all()
    assert float(x.grad.abs().sum()) > 0 and float(weight.grad.abs().sum()) > 0


def test_patch_restorer_shapes(device):
    torch.manual_seed(1)
    model = UnifiedChunkModel(ModelConfig(mode="fast_restorer", base_channels=8, patch_channels=8, max_freq=16)).to(device)
    patch = torch.rand(3, 3, 27, 31, device=device)
    mask = torch.zeros(3, 1, 27, 31, device=device)
    mask[:, :, 8:20, 9:22] = 1
    valid = torch.ones(3, 1, 27, 31, device=device)
    out = model.restore_patch(patch, mask, valid)
    assert out.shape == patch.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    out2 = model.restore_patch(patch[0], mask[0, 0], None)
    assert out2.shape == patch[0].shape


def test_metrics_and_loss_weighting(device):
    torch.manual_seed(2)
    a = torch.rand(1, 2, 3, 32, 32, device=device)
    b = torch.rand(1, 2, 3, 32, 32, device=device)
    assert 0.0 <= ssim(a, b) <= 1.0
    assert math.isfinite(psnr(a, b))
    assert edge_sharpness(a) > 0
    logits = torch.zeros(1, 2, 2, 32, 32, device=device)
    mask = torch.zeros(1, 2, 1, 32, 32, device=device)
    mask[..., 8:24, 8:24] = 1.0
    assert mask_f1(torch.sigmoid(logits), mask) == pytest.approx(0.4, rel=1e-3)
    sw = torch.ones(1, 1, 1, 32, 32, device=device)
    m = evaluate_restoration(a, b, torch.rand(1, 2, 1, 32, 32, device=device), mask, sw)
    expected = {
        "psnr", "psnr_area", "ssim", "ssim_area", "edge_sharpness",
        "mask_f1", "mask_boundary_f1", "regions_target", "regions_pred",
        "region_count_err", "seam_error", "mask_boundary_error", "temporal_flicker",
    }
    assert set(m) == expected
    assert all(math.isfinite(v) for v in m.values())
    # Seam-weighted loss reacts to weights
    loss_fn = TotalLoss()
    w = torch.ones(1, 2, 1, 32, 32, device=device)
    w[..., :8, :] = 3.0
    l1 = loss_fn(a, b, logits, mask, weight=sw)
    l2 = loss_fn(a, b, logits, mask, weight=w)
    assert torch.isfinite(l2["total"])
    assert not torch.allclose(l1["charbonnier"], l2["charbonnier"])
    assert is_oom(RuntimeError("HIP out of memory")) and is_oom(RuntimeError("CUDA out of memory"))
    assert not is_oom(RuntimeError("some other failure"))


def test_synthetic_batch_sbs(adapter):
    frames = np.random.default_rng(5).random((2, 4, 32, 64, 3)).astype(np.float32)
    gen = SphericalSyntheticMosaicGenerator(adapter, GeneratorConfig(zero_prob=0.0, max_regions=2), seed=9)
    synth = synthesize_chunk_batch(frames, adapter, gen)
    assert synth["corrupted"].shape == frames.shape
    assert synth["mask"].shape == (2, 4, 32, 64)
    assert np.allclose(synth["target"], frames)
    assert synth["mask"].sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm GPU for speed; logic covered on CPU model tests")
def test_train_checkpoint_resume_and_validation(tmp_path):
    adapter = __import__("adapters").default_adapter()
    ds = write_tiny_dataset(tmp_path / "ds", adapter, height=64, frames=4, samples=2)
    ckpt_dir = tmp_path / "ckpt"
    cfg = tiny_train_config(tmp_path, ds, ckpt_dir, epochs=1, steps_per_epoch=1)
    trainer = Trainer(cfg)
    assert trainer.device == "cuda"
    res1 = trainer.fit()
    assert res1.global_step == 1
    assert (ckpt_dir / "last.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()
    assert (ckpt_dir / "history.json").is_file()
    assert res1.history and "val" in res1.history[-1]
    for k in ("psnr", "ssim", "edge_sharpness", "mask_f1", "seam_error"):
        assert k in res1.history[-1]["val"] and math.isfinite(res1.history[-1]["val"][k])
    ckpt = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "epoch", "step", "config", "metrics", "history", "model_config", "scaler"):
        assert key in ckpt
    assert ckpt["epoch"] == 0 and ckpt["step"] == 1

    # Load checkpoint via inference loader
    model, meta = load_checkpoint_model(ckpt_dir / "last.pt", "cpu")
    assert model.config.base_channels == 8 and meta["step"] == 1

    # Resume and run a second epoch
    cfg2 = load_train_config(
        None,
        {
            "adapter": "180-sbs-eqr", "seed": 123,
            "data.root": str(ds), "data.chunk_size": 4, "data.val_chunks": 1,
            "model.mode": "fast_restorer", "model.base_channels": 8, "model.patch_channels": 8, "model.max_freq": 16,
            "generator.zero_prob": 0.0, "generator.max_regions": 2,
            "train.epochs": 2, "train.steps_per_epoch": 1, "train.precision": "fp32",
            "train.checkpoint_dir": str(ckpt_dir), "train.resume": str(ckpt_dir / "last.pt"),
            "train.log_file": str(tmp_path / "train2.log"),
        },
    )
    trainer2 = Trainer(cfg2)
    assert trainer2.start_epoch == 1 and trainer2.global_step == 1
    res2 = trainer2.fit()
    assert res2.global_step == 2
    assert res2.epochs == 1
    assert len(res2.history) == 2
    ckpt2 = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt2["epoch"] == 1 and ckpt2["step"] == 2
    log_text = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert "start training" in log_text and "val" in log_text


def test_trainer_log_file_falls_back_when_config_dir_unwritable(tmp_path, monkeypatch):
    # Simulate an installed read-only app dir / blocked relative log path:
    # training must still run by falling back to ~/MosaicRestore/logs/train.log.
    blocker = tmp_path / "readonly"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    resolved = _prepare_log_file(str(blocker / "artifacts" / "logs" / "train.log"))
    expected = tmp_path / "home" / "MosaicRestore" / "logs" / "train.log"
    assert resolved == str(expected)
    assert expected.is_file()

    adapter = __import__("adapters").default_adapter()
    ds = write_tiny_dataset(tmp_path / "ds_log", adapter, height=64, frames=4, samples=2)
    cfg = tiny_train_config(tmp_path, ds, tmp_path / "ckpt_log", epochs=1, steps_per_epoch=1)
    cfg["train"]["log_file"] = str(blocker / "artifacts" / "logs" / "train.log")
    res = Trainer(cfg).fit()
    assert res.global_step == 1
    assert "start training" in expected.read_text(encoding="utf-8")


def test_trainer_rejects_wrong_dataset_format(tmp_path):
    adapter = __import__("adapters").default_adapter()
    ds = write_tiny_dataset(tmp_path / "ds_bad", adapter, fmt="360-mono-eqr")
    cfg = tiny_train_config(tmp_path, ds, tmp_path / "ckpt")
    with pytest.raises(Exception, match="format mismatch"):
        Trainer(cfg)


def test_checkpoint_architecture_mismatch_is_clean_and_non_mutating(tmp_path):
    fast = UnifiedChunkModel(ModelConfig(mode="fast_restorer", base_channels=8, patch_channels=8, max_freq=16))
    opt = torch.optim.AdamW(fast.parameters(), lr=1e-4)
    path = tmp_path / "fast.pt"
    save_checkpoint(
        path, model=fast, optimizer=opt, scaler=None, epoch=0, step=1,
        metrics={}, config={}, history=[], adapter_name="180-sbs-eqr",
    )
    hq = UnifiedChunkModel(ModelConfig(mode="hq_inpaint", base_channels=8, patch_channels=8, max_freq=16))
    before = {k: v.detach().clone() for k, v in hq.state_dict().items()}
    with pytest.raises(ValueError, match="architecture mismatch") as exc:
        load_checkpoint(path, hq)
    msg = str(exc.value)
    assert "fast_restorer" in msg and "hq_inpaint" in msg and "selected model" in msg
    assert "Error(s) in loading state_dict" not in msg
    assert "Missing key(s) in state_dict" not in msg
    # Preflight must fail before changing any weights.
    for key, tensor in hq.state_dict().items():
        assert torch.equal(tensor, before[key]), key


def test_trainer_auto_resume_skips_incompatible_mode_and_backs_up(tmp_path):
    adapter = __import__("adapters").default_adapter()
    ds = write_tiny_dataset(tmp_path / "ds_mode", adapter, height=64, frames=4, samples=2)
    ckpt_dir = tmp_path / "ckpt_mode"
    fast_cfg = tiny_train_config(tmp_path, ds, ckpt_dir, epochs=1, steps_per_epoch=1)
    Trainer(fast_cfg).fit()
    assert torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)["model_config"]["mode"] == "fast_restorer"

    # Explicit resume with a mismatched model mode remains a clear error.
    hq_explicit = tiny_train_config(tmp_path, ds, ckpt_dir, epochs=1, steps_per_epoch=1)
    hq_explicit["model"]["mode"] = "hq_inpaint"
    hq_explicit["train"]["resume"] = str(ckpt_dir / "last.pt")
    with pytest.raises(ValueError, match="architecture mismatch"):
        Trainer(hq_explicit)
    assert (ckpt_dir / "last.pt").is_file() and (ckpt_dir / "best.pt").is_file()

    # Auto resume (the GUI default) must not crash when switching fast -> hq:
    # archive the old architecture checkpoints, then train fresh.
    hq_auto = tiny_train_config(tmp_path, ds, ckpt_dir, epochs=1, steps_per_epoch=1)
    hq_auto["model"]["mode"] = "hq_inpaint"
    hq_auto["train"]["resume"] = "auto"
    trainer = Trainer(hq_auto)
    assert trainer.global_step == 0 and trainer.start_epoch == 0
    backups = sorted(p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("backup_"))
    assert len(backups) == 1
    assert all((backups[0] / name).is_file() for name in ("last.pt", "best.pt", "history.json"))
    assert not (ckpt_dir / "last.pt").exists()
    res = trainer.fit()
    assert res.global_step == 1
    ckpt = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt["model_config"]["mode"] == "hq_inpaint"
    log_text = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert "resume skipped (auto)" in log_text and "architecture mismatch" in log_text
    assert "moved old checkpoints to" in log_text
