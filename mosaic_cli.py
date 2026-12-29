#!/opt/ai/venv/bin/python
"""Mosaic Restore CLI — spherical-first train & infer for VR180/360 EQR video.

Examples:
  /opt/ai/venv/bin/python mosaic_cli.py verify-env
  /opt/ai/venv/bin/python mosaic_cli.py probe input.mp4 --format 180-sbs-eqr
  /opt/ai/venv/bin/python mosaic_cli.py bench --width 512 --height 256 --chunk-size 4
  /opt/ai/venv/bin/python mosaic_cli.py prepare-dataset input.mp4 --output dataset/
  /opt/ai/venv/bin/python mosaic_cli.py train --video input.mp4 --config configs/train.yaml
  /opt/ai/venv/bin/python mosaic_cli.py train --config configs/train.yaml
  /opt/ai/venv/bin/python mosaic_cli.py infer input.mp4 output.mp4 --checkpoint ckpt.pt
  /opt/ai/venv/bin/python mosaic_cli.py infer input.mp4 --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env import configure_rocm_env  # noqa: E402

configure_rocm_env()


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_verify_env(args: argparse.Namespace) -> int:
    from core.env import verify_environment

    report = verify_environment()
    if args.json:
        _print_json(report.to_dict())
    else:
        v = report.versions
        print("== Mosaic Restore environment ==")
        print(f"python      : {v.get('python')} ({v.get('executable')})")
        print(f"torch       : {v.get('torch')}")
        print(f"hip         : {v.get('hip')}")
        print(f"cuda avail  : {v.get('cuda_available')}")
        if v.get("cuda_available"):
            print(f"device      : {v.get('device_name')} [{v.get('device_arch')}]")
            print(f"vram total  : {v.get('vram_total_bytes', 0) / 1e9:.2f} GB")
        t = report.tooling
        print(f"ffmpeg      : {t.get('ffmpeg')}")
        print(f"rocminfo    : {t.get('rocminfo')} gfx={t.get('rocminfo_gfx')}")
        print(f"amd-smi     : {t.get('amd_smi')} {t.get('amd_smi_version', '')}")
        print(f"adapters    : {', '.join(report.adapters)}")
        print(f"rocm env    : {report.rocm_env}")
        print("modules     : " + ", ".join(f"{k}={v}" for k, v in report.modules.items()))
        for w in report.warnings:
            print(f"WARNING: {w}")
        for issue in report.issues:
            print(f"ERROR: {issue}")
        print("RESULT:", "OK" if report.ok else "FAILED")
    return 0 if report.ok else 2


def cmd_probe(args: argparse.Namespace) -> int:
    from adapters import get_adapter
    from core.pipeline import probe_video

    adapter = get_adapter(args.format)
    info = probe_video(args.input, adapter, strict_format=args.strict_format)
    info["adapter"] = adapter.to_public_dict()
    if args.json:
        _print_json(info)
    else:
        print(f"file        : {info['path']}")
        print(f"resolution  : {info['width']}x{info['height']} @ {info['fps']:.3f} fps")
        print(f"duration    : {info['duration']:.2f}s frames={info['total_frames']}")
        print(f"video codec : {info['video_codec']} pix_fmt={info['pix_fmt']}")
        print(f"color       : space={info['color_space']} primaries={info['color_primaries']} transfer={info['color_transfer']} range={info['color_range']}")
        print(f"audio       : {info['audio']}")
        print(f"tags        : {info['tags']}")
        print(f"adapter     : {adapter.name} ({adapter.to_public_dict()})")
        print(f"format OK   : {info.get('declared_format_matches')}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from core.env import configure_rocm_env
    from core.pipeline import bench_model

    configure_rocm_env()
    precision = args.precision
    chunk = int(args.chunk_size)
    attempts: list[dict[str, Any]] = []
    last_err: Exception | None = None
    model_dict = {}
    if args.mode:
        model_dict["mode"] = args.mode
    if args.base_channels:
        model_dict["base_channels"] = args.base_channels
    while chunk >= 1:
        try:
            res = bench_model(
                width=int(args.width),
                height=int(args.height),
                chunk_size=chunk,
                precision=precision,
                checkpoint=args.checkpoint,
                model_dict=model_dict or None,
                warmup=int(args.warmup),
                iters=int(args.iterations),
            )
            attempts.append(res)
            if res.get("oom"):
                chunk //= 2
                if chunk < 1:
                    break
                continue
            break
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            # safe fallback: bf16/fp16 unsupported -> fp32; OOM or runtime -> halve chunk
            if precision != "fp32":
                precision = "fp32"
                attempts.append({"fallback": "precision->fp32", "error": str(exc)[:200]})
                continue
            if "out of memory" in msg or "memory" in msg:
                chunk //= 2
                attempts.append({"fallback": f"chunk->{chunk}", "error": str(exc)[:200]})
                if chunk < 1:
                    break
                continue
            raise
    report = {"attempts": attempts, "final": attempts[-1] if attempts else None}
    if last_err and not any("step_ms" in a for a in attempts):
        report["error"] = str(last_err)
    _print_json(report)
    return 0 if any("step_ms" in a and a.get("step_ms") is not None for a in attempts) else 2


def _extract_progress_printer():
    state = {"last_pct": -1}

    def cb(p: dict[str, Any]) -> None:
        if p.get("reused"):
            print(f"    {p.get('line')}", file=sys.stderr, flush=True)
            return
        pct = int(p.get("pct") or 0)
        if p.get("done_extract") or pct >= state["last_pct"] + 10 or state["last_pct"] < 0:
            state["last_pct"] = pct
            print(f"    {p.get('line')}", file=sys.stderr, flush=True)

    return cb


def _train_progress_printer():
    last_len = [0]
    def cb(ev: dict[str, Any]) -> None:
        stage = ev.get("stage")
        if stage == "log":
            msg = str(ev.get("line") or ev.get("message") or "")
            if not msg:
                return
            # update one line in place for step/epoch progress
            low = msg.lower()
            is_progress = ("step" in low and ("loss" in low or "lr" in low or "eta" in low)) or low.startswith("epoch ")
            if is_progress:
                pad = max(0, last_len[0] - len(msg))
                print("\r" + msg + (" " * pad), end="", file=sys.stderr, flush=True)
                last_len[0] = len(msg)
            else:
                if last_len[0]:
                    print(file=sys.stderr)
                    last_len[0] = 0
                print(msg, file=sys.stderr, flush=True)
            return
        # structured progress events
        parts = []
        if ev.get("epoch") is not None: parts.append(f"epoch {ev.get('epoch')}/{ev.get('epochs','?')}")
        if ev.get("step") is not None: parts.append(f"step {ev.get('step')}")
        if ev.get("global_step") is not None: parts.append(f"global_step={ev.get('global_step')}")
        if ev.get("loss") is not None: parts.append(f"loss={float(ev.get('loss')):.4f}")
        if ev.get("lr") is not None: parts.append(f"lr={float(ev.get('lr')):.2e}")
        if parts:
            msg = " | ".join(parts)
            pad = max(0, last_len[0] - len(msg))
            print("\r" + msg + (" " * pad), end="", file=sys.stderr, flush=True)
            last_len[0] = len(msg)
    return cb


def _infer_progress_printer():
    last_len = [0]
    def cb(ev: dict[str, Any]) -> None:
        stage = ev.get("stage")
        if stage == "log":
            msg = str(ev.get("line") or ev.get("message") or "")
            if msg:
                if last_len[0]:
                    print(file=sys.stderr)
                    last_len[0] = 0
                print(msg, file=sys.stderr, flush=True)
            return
        done = ev.get("done") or ev.get("frame") or ev.get("frames_done")
        total = ev.get("total") or ev.get("total_frames")
        pct = ev.get("pct")
        if pct is None and done is not None and total:
            try: pct = 100.0 * float(done) / float(total)
            except Exception: pct = None
        parts = []
        if pct is not None: parts.append(f"[{float(pct):5.1f}%]")
        if done is not None and total: parts.append(f"{done}/{total} frames")
        elif done is not None: parts.append(f"frame {done}")
        if ev.get("fps") is not None: parts.append(f"{float(ev.get('fps')):.2f} fps")
        if ev.get("eta") is not None: parts.append(f"ETA {float(ev.get('eta')):.1f}s")
        if ev.get("message"): parts.append(str(ev.get("message")))
        if parts:
            msg = " ".join(parts)
            pad = max(0, last_len[0] - len(msg))
            print("\r" + msg + (" " * pad), end="", file=sys.stderr, flush=True)
            last_len[0] = len(msg)
            if pct is not None and float(pct) >= 100.0:
                print(file=sys.stderr)
                last_len[0] = 0
    return cb


def cmd_prepare_dataset(args: argparse.Namespace) -> int:
    from adapters import get_adapter
    from core.video_dataset import extract_video_to_dataset

    video = Path(args.video)
    out = Path(args.output) if args.output else Path("artifacts") / "datasets" / video.stem
    adapter = get_adapter(args.format)
    res = extract_video_to_dataset(
        video,
        out,
        adapter,
        extract_fps=args.fps,
        max_frames=args.max_frames,
        reuse=not args.no_reuse,
        progress_cb=_extract_progress_printer(),
        chunk_size=args.chunk_size,
    )
    if args.json:
        _print_json(res)
    else:
        verb = "Reused" if res.get("reused") else "Extracted"
        print(f"{verb} dataset: {res['output']}")
        print(f"  frames   : {res['frames']} PNG ({res['width']}x{res['height']} @ {res['fps']:g} fps)")
        print(f"  format   : {res['format']}")
        print(f"  metadata : {res['dataset_json']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from adapters import get_adapter
    from core.env import configure_rocm_env
    from core.trainer import load_train_config, train_from_config
    from core.video_dataset import extract_video_to_dataset

    configure_rocm_env()
    overrides: dict[str, Any] = {}
    mapping = {
        "data_root": "data.root",
        "chunk_size": "data.chunk_size",
        "batch_size": "data.batch_size",
        "epochs": "train.epochs",
        "steps_per_epoch": "train.steps_per_epoch",
        "checkpoint_dir": "train.checkpoint_dir",
        "resume": "train.resume",
        "max_steps": "train.max_steps",
        "device": "train.device",
        "precision": "train.precision",
        "log_file": "train.log_file",
        "lr": "train.lr",
        "train_max_width": "data.max_width",
        "lookahead": "data.lookahead_chunks",
        "min_regions": "generator.min_regions",
        "max_regions": "generator.max_regions",
    }
    for arg_name, dotted in mapping.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            if arg_name == "steps_per_epoch":
                v = str(val).strip().lower()
                if v in ("", "all", "none"):
                    val = 0
                else:
                    val = int(float(v))
            overrides[dotted] = val
    if args.mode:
        overrides["model.mode"] = args.mode
    if args.base_channels:
        overrides["model.base_channels"] = args.base_channels
    if args.seed is not None:
        overrides["seed"] = args.seed
    if getattr(args, "format", None):
        overrides["adapter"] = args.format
    if getattr(args, "mask_only", False):
        overrides["train.mask_only"] = True
    if getattr(args, "source_type", None):
        overrides["data.source_type"] = args.source_type
    # Convenience: --clean-video / --censored-video
    if not getattr(args, "video", None):
        if getattr(args, "clean_video", None):
            args.video = args.clean_video
            overrides.setdefault("data.source_type", "clean")
        elif getattr(args, "censored_video", None):
            args.video = args.censored_video
            overrides.setdefault("data.source_type", "censored")
            overrides.setdefault("train.mask_only", True)

    extraction: dict[str, Any] | None = None
    if getattr(args, "video", None):
        cfg_peek = load_train_config(args.config, overrides)
        adapter = get_adapter(str(cfg_peek.get("adapter", "180-sbs-eqr")))
        dest = args.dataset_dir or args.data_root
        if not dest:
            dest = str(Path("artifacts") / "datasets" / Path(args.video).stem)
        chunk_size = int(args.chunk_size) if args.chunk_size is not None else 4
        extraction = extract_video_to_dataset(
            args.video,
            dest,
            adapter,
            extract_fps=args.extract_fps,
            max_frames=args.max_frames,
            reuse=not args.reextract,
            progress_cb=_extract_progress_printer(),
            chunk_size=chunk_size,
            write_frames=False,
        )
        overrides["data.root"] = str(dest)
    elif getattr(args, "dataset_dir", None):
        raise ValueError("--dataset-dir requires --video")

    result = train_from_config(args.config, overrides, max_steps=args.max_steps, progress_cb=_train_progress_printer())
    print(file=sys.stderr)
    if extraction is not None:
        result["video_extraction"] = extraction
        result["dataset_root"] = extraction["output"]
    _print_json(result)
    return 0


def _load_infer_section(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    import yaml

    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if "infer" in raw and isinstance(raw["infer"], dict):
        return dict(raw["infer"])
    # allow a flat infer-style config too
    known = {
        "format", "chunk_size", "tile_size", "mask_threshold", "margin_deg", "feather_deg",
        "color_match", "seam_keep", "precision", "device", "checkpoint", "codec", "preset",
        "crf", "width", "height", "fps", "min_region_pixels", "max_regions", "save_preview",
    }
    return {k: v for k, v in raw.items() if k in known}


def cmd_infer(args: argparse.Namespace) -> int:
    from core.env import configure_rocm_env
    from core.pipeline import run_inference

    configure_rocm_env()
    cfg = _load_infer_section(args.config)
    cli_map = {
        "format": args.format,
        "chunk_size": args.chunk_size,
        "tile_size": args.tile_size,
        "mask_threshold": args.mask_threshold,
        "precision": args.precision,
        "device": args.device,
        "checkpoint": args.checkpoint,
        "codec": args.codec,
        "crf": args.crf,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "save_preview": args.save_preview,
        "margin_deg": args.margin_deg,
        "feather_deg": args.feather_deg,
        "max_regions": args.max_regions,
    }
    for k, v in cli_map.items():
        if v is not None:
            cfg[k] = v
    if args.no_color_match:
        cfg["color_match"] = False
    cfg.setdefault("format", "180-sbs-eqr")
    output = args.output
    if output is None and not args.dry_run:
        print("ERROR: output video path is required (or use --dry-run)", file=sys.stderr)
        return 2
    try:
        result = run_inference(
            args.input,
            output,
            cfg,
            dry_run=args.dry_run,
            strict_format=args.strict_format,
            progress_cb=_infer_progress_printer(),
        )
    except Exception as exc:
        msg = str(exc).lower()
        if (cfg.get("device") != "cpu") and ("no kernel image" in msg or "hiperrornobinaryforgpu" in msg or "no binary for gpu" in msg):
            print("WARN: CUDA/HIP kernel không tương thích GPU này, fallback sang CPU (chậm hơn nhưng cùng chất lượng)...", file=sys.stderr, flush=True)
            cfg2 = dict(cfg)
            cfg2["device"] = "cpu"
            result = run_inference(
                args.input,
                output,
                cfg2,
                dry_run=args.dry_run,
                strict_format=args.strict_format,
                progress_cb=_infer_progress_printer(),
            )
        else:
            raise
    print(file=sys.stderr)
    _print_json(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mosaic_cli.py",
        description="Mosaic Restore — spherical-first mosaic detection/restoration (train + infer).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("verify-env", help="verify ROCm/gfx1103/PyTorch/ffmpeg environment")
    pe.add_argument("--json", action="store_true")
    pe.set_defaults(func=cmd_verify_env)

    pp = sub.add_parser("probe", help="probe video metadata and validate format against adapter")
    pp.add_argument("input")
    pp.add_argument("--format", default="180-sbs-eqr")
    pp.add_argument("--strict-format", action="store_true")
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(func=cmd_probe)

    pb = sub.add_parser("bench", help="benchmark a training step on gfx1103 with safe fallbacks")
    pb.add_argument("--width", type=int, default=512)
    pb.add_argument("--height", type=int, default=256)
    pb.add_argument("--chunk-size", type=int, default=4)
    pb.add_argument("--precision", default="fp32")
    pb.add_argument("--checkpoint", default=None)
    pb.add_argument("--mode", default=None, choices=["fast_restorer", "hq_inpaint"])
    pb.add_argument("--base-channels", type=int, default=None)
    pb.add_argument("--warmup", type=int, default=2)
    pb.add_argument("--iterations", type=int, default=5)
    pb.set_defaults(func=cmd_bench)

    ppd = sub.add_parser("prepare-dataset", help="extract PNG frames + dataset.json from a video for training")
    ppd.add_argument("video")
    ppd.add_argument("-o", "--output", default=None)
    ppd.add_argument("--format", default="180-sbs-eqr")
    ppd.add_argument("--fps", type=float, default=None,
                     help="sampling rate for extracted frames (omit = source video FPS, all frames)")
    ppd.add_argument("--max-frames", type=int, default=None)
    ppd.add_argument("--chunk-size", type=int, default=4,
                     help="chunk size for lazy on-demand extraction (default: 4)")
    ppd.add_argument("--no-reuse", action="store_true")
    ppd.add_argument("--json", action="store_true")
    ppd.set_defaults(func=cmd_prepare_dataset)

    pt = sub.add_parser("train", help="train the unified spherical chunk model (video or dataset input)")
    pt.add_argument("--config", default=None)
    pt.add_argument("--video", default=None, help="input video; frames are auto-extracted for training")
    pt.add_argument("--dataset-dir", default=None, help="frame cache/output dir for --video")
    pt.add_argument("--extract-fps", type=float, default=None,
                    help="frame sampling rate for --video (omit = source FPS, all frames)")
    pt.add_argument("--max-frames", type=int, default=None, help="optional frame cap for --video extraction")
    pt.add_argument("--reextract", action="store_true", help="always re-extract frames from --video")
    pt.add_argument("--format", default=None, help="override adapter format for --video")
    pt.add_argument("--train-max-width", type=int, default=None,
                    help="cap training frame width (downscale 4K/8K frames; 0 = full res)")
    pt.add_argument("--lookahead", type=int, default=None,
                    help="RAM lookahead chunks (default: 2; gfx1103 safe: 1-2)")
    pt.add_argument("--data-root", default=None)
    pt.add_argument("--chunk-size", type=int, default=None)
    pt.add_argument("--batch-size", type=int, default=None)
    pt.add_argument("--epochs", type=int, default=None)
    pt.add_argument("--steps-per-epoch", type=str, default=None,
                    help="training steps per epoch ('all' or 0 = all training chunks)")
    pt.add_argument("--checkpoint-dir", default=None)
    pt.add_argument("--resume", nargs="?", const="auto", default=None)
    pt.add_argument("--max-steps", type=int, default=None)
    pt.add_argument("--device", default=None)
    pt.add_argument("--precision", default=None)
    pt.add_argument("--log-file", default=None)
    pt.add_argument("--lr", type=float, default=None)
    pt.add_argument("--mode", default=None, choices=["fast_restorer", "hq_inpaint"])
    pt.add_argument("--base-channels", type=int, default=None)
    pt.add_argument("--min-regions", type=int, default=None,
                    help="minimum synthetic mosaic regions per chunk/eye")
    pt.add_argument("--max-regions", type=int, default=None,
                    help="maximum synthetic mosaic regions per chunk/eye (e.g. 20)")
    pt.add_argument("--mask-only", action="store_true", help="train mask detector only (disable restore losses)")
    pt.add_argument("--source-type", choices=["clean", "censored"], default=None,
                    help="clean=synthetic mosaic training; censored=mask-only pseudo-label training")
    pt.add_argument("--censored-video", default=None, help="censored video for mask-only training")
    pt.add_argument("--clean-video", default=None, help="clean video alias for --video")
    pt.add_argument("--seed", type=int, default=None)
    pt.set_defaults(func=cmd_train)

    pi = sub.add_parser("infer", help="streaming spherical restoration inference")
    pi.add_argument("input")
    pi.add_argument("output", nargs="?", default=None)
    pi.add_argument("-o", "--output", dest="output_opt", default=None, help=argparse.SUPPRESS)
    pi.add_argument("--config", default=None)
    pi.add_argument("--format", default=None)
    pi.add_argument("--chunk-size", type=int, default=None)
    pi.add_argument("--lookahead", type=int, default=None, help="lookahead chunks (reserved, for parity)")
    pi.add_argument("--tile-size", type=int, default=None)
    pi.add_argument("--precision", default=None)
    pi.add_argument("--checkpoint", default=None)
    pi.add_argument("--mask-threshold", type=float, default=None)
    pi.add_argument("--margin-deg", type=float, default=None)
    pi.add_argument("--feather-deg", type=float, default=None)
    pi.add_argument("--no-color-match", action="store_true")
    pi.add_argument("--width", type=int, default=None)
    pi.add_argument("--height", type=int, default=None)
    pi.add_argument("--fps", type=float, default=None)
    pi.add_argument("--codec", default=None)
    pi.add_argument("--crf", type=int, default=None)
    pi.add_argument("--device", default=None)
    pi.add_argument("--save-preview", default=None)
    pi.add_argument("--max-regions", type=int, default=None,
                    help="max spherical ROI patch regions refined per frame")
    pi.add_argument("--strict-format", action="store_true")
    pi.add_argument("--dry-run", action="store_true")
    pi.set_defaults(func=cmd_infer)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "infer" and getattr(args, "output_opt", None):
        args.output = args.output_opt
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if getattr(args, "json", False):
            _print_json({"error": f"{type(exc).__name__}: {exc}"})
        else:
            print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
