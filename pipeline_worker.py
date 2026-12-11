"""Background worker process for heavy AI/CV pipeline steps (Preprocess -> Sketch -> Vectorize -> G-Code).

Running these imports and inference steps in a separate OS process keeps the Tkinter GUI
completely free of Python GIL and import-lock stalls.
"""

from __future__ import annotations

import os
from pathlib import Path
import time


def _configure_worker_threads():
    half_cores = str(max(1, (os.cpu_count() or 4) // 2))
    os.environ.setdefault("OMP_NUM_THREADS", half_cores)
    os.environ.setdefault("MKL_NUM_THREADS", half_cores)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", half_cores)


def _load_modules(evt_queue, preload_weights: bool, cmd_queue=None):
    import PreProcessing
    if preload_weights and cmd_queue is not None and not cmd_queue.empty():
        return None
    import Sketch
    if preload_weights and cmd_queue is not None and not cmd_queue.empty():
        return None
    import Vectorize
    import GCode

    try:
        import torch
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    except Exception:
        pass

    if preload_weights:
        try:
            if cmd_queue is not None and not cmd_queue.empty():
                return None
            PreProcessing.get_rembg_session()
            if cmd_queue is not None and not cmd_queue.empty():
                return None
            Sketch.get_u2net_model()
            evt_queue.put(("preload_ready",))
            evt_queue.put(("global_log", "Background preload complete: rembg & U-2-Net portrait models ready."))
        except Exception as exc:
            evt_queue.put(("preload_warning", str(exc)))
            evt_queue.put(("global_log", f"Warning during model preload: {exc}"))

    return PreProcessing, Sketch, Vectorize, GCode


def worker_main(cmd_queue, evt_queue, preload: bool = True):
    """Process loop handling pipeline runs off the GUI process."""
    _configure_worker_threads()
    mods = None
    if preload:
        try:
            mods = _load_modules(evt_queue, preload_weights=True, cmd_queue=cmd_queue)
        except Exception as exc:
            evt_queue.put(("preload_warning", str(exc)))
            evt_queue.put(("global_log", f"Warning during model preload: {exc}"))

    while True:
        cmd = cmd_queue.get()
        if cmd is None or cmd[0] == "quit":
            break
        if cmd[0] != "run":
            continue

        params = cmd[1]
        run_id = params["run_id"]
        img_path = Path(params["img_path"])
        dataset_dir = Path(params["dataset_dir"])
        draw_size = float(params["draw_size"])
        z_down = float(params["z_down"])
        z_up = float(params["z_up"])
        cx = float(params["cx"])
        cy = float(params["cy"])
        dry_run = bool(params["dry_run"])
        send_to_arm = bool(params["send_to_arm"])
        person_name = (params.get("person_name") or "").strip()

        current_step = "preprocess"
        try:
            evt_queue.put(("step_state", run_id, "preprocess", "Loading..." if mods is None else "Running..."))
            if mods is None:
                evt_queue.put(("log", run_id, "Loading AI models..."))
                mods = _load_modules(evt_queue, preload_weights=False)

            pre_mod, sk_mod, vec_mod, gc_mod = mods

            # Step 1: Preprocessing
            current_step = "preprocess"
            evt_queue.put(("step_state", run_id, "preprocess", "Running..."))
            t0 = time.perf_counter()
            pre_res = pre_mod.run_preprocessing(
                img_path,
                output_dir=dataset_dir,
                log_cb=lambda m: evt_queue.put(("log", run_id, f"[Preprocess] {m}")),
            )
            dt = time.perf_counter() - t0
            evt_queue.put(("step_done", run_id, "preprocess", dt))
            evt_queue.put(("image", run_id, "aligned", str(pre_res["aligned_path"]), False))
            evt_queue.put(("image", run_id, "nobg", str(pre_res["nobg_path"]), False))
            evt_queue.put(("image", run_id, "mask", str(pre_res["mask_path"]), True))
            evt_queue.put(("progress", run_id, 20))

            # Step 2: Portrait Sketch
            current_step = "sketch"
            evt_queue.put(("step_state", run_id, "sketch", "Running..."))
            t0 = time.perf_counter()
            sk_res = sk_mod.run_sketch(
                input_file=pre_res["nobg_path"],
                output_file=dataset_dir / "face_sketch.png",
                person_name=person_name,
                log_cb=lambda m: evt_queue.put(("log", run_id, f"[Sketch] {m}")),
            )
            dt = time.perf_counter() - t0
            evt_queue.put(("step_done", run_id, "sketch", dt))
            evt_queue.put(("image", run_id, "sketch", str(sk_res["sketch_path"]), True))
            evt_queue.put(("progress", run_id, 45))

            # Step 3: Vectorize
            current_step = "vectorize"
            evt_queue.put(("step_state", run_id, "vectorize", "Running..."))
            t0 = time.perf_counter()
            vec_res = vec_mod.run_vectorize(
                input_file=sk_res["sketch_path"],
                mask_file=pre_res["mask_path"],
                output_json=dataset_dir / "strokes.json",
                preview_file=dataset_dir / "strokes_preview.png",
                debug_dir=dataset_dir,
                draw_size_mm=draw_size,
                person_name=person_name,
                log_cb=lambda m: evt_queue.put(("log", run_id, f"[Vectorize] {m}")),
            )
            dt = time.perf_counter() - t0
            evt_queue.put(("step_done", run_id, "vectorize", dt))
            evt_queue.put(("image", run_id, "binary", str(vec_res["binary_path"]), False))
            evt_queue.put(("image", run_id, "skeleton", str(vec_res["skeleton_path"]), False))
            evt_queue.put(("image", run_id, "strokes", str(vec_res["preview_path"]), True))
            evt_queue.put(("progress", run_id, 70))

            # Step 4: G-Code Generation
            current_step = "gcode"
            evt_queue.put(("step_state", run_id, "gcode", "Running..."))
            t0 = time.perf_counter()
            gc_res = gc_mod.run_gcode(
                input_json=vec_res["strokes_json"],
                output_gcode=dataset_dir / "sketch.gcode",
                boundary_gcode=dataset_dir / "boundary_test.gcode",
                preview_file=dataset_dir / "gcode_preview.png",
                center_x=cx,
                center_y=cy,
                z_down=z_down,
                z_up=z_up,
                dry_run=dry_run,
                log_cb=lambda m: evt_queue.put(("log", run_id, f"[GCode] {m}")),
            )
            dt = time.perf_counter() - t0
            evt_queue.put(("step_done", run_id, "gcode", dt))
            evt_queue.put(("image", run_id, "gcode", str(gc_res["preview_path"]), True))
            evt_queue.put(("progress", run_id, 85 if send_to_arm else 100))
            evt_queue.put(("pipeline_1_4_done", run_id, str(gc_res["gcode_path"])))
        except Exception as exc:
            evt_queue.put(("pipeline_error", run_id, current_step, str(exc)))
