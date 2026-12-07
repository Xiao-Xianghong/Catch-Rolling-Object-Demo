"""Grounding DINO and streaming SAM 2 inference in the perception environment."""

import os
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
import time


PROMPTS = {"apple": "apple", "cup": "cup", "egg": "egg", "pill_bottle": "pill bottle"}


def serve():
    response = sys.stdout.buffer
    sys.stdout = sys.stderr

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    workspace = Path(os.environ["ROLLING_PERCEPTION_ROOT"])
    sys.path.insert(0, str(workspace / "third_party/sam2"))
    from sam2.build_sam import build_sam2_video_predictor
    from sam2.utils.transforms import SAM2Transforms
    from sam2 import sam2_video_predictor

    sam2_video_predictor.tqdm = lambda iterable, **_: iterable
    torch.set_num_threads(2)
    checkpoint = workspace / "models/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(checkpoint), local_files_only=True).to("cuda").eval()
    sam = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(workspace / "models/sam2.1_hiera_tiny.pt"),
        device="cuda", apply_postprocessing=False, hydra_overrides_extra=[
            "++model.image_size=512",
            "++model.memory_attention.layer.self_attention.feat_sizes=[32,32]",
            "++model.memory_attention.layer.cross_attention.feat_sizes=[32,32]",
        ])
    transform = SAM2Transforms(sam.image_size, mask_threshold=0.0)
    print("ROLLING_MODELS_READY Grounding DINO Tiny + SAM 2.1 Hiera Tiny", flush=True)

    @torch.inference_mode()
    def detect(image, names):
        prompt = ". ".join(PROMPTS[name] for name in names) + "."
        inputs = processor(images=image, text=prompt, return_tensors="pt").to("cuda")
        result = processor.post_process_grounded_object_detection(
            detector(**inputs), inputs.input_ids, box_threshold=.22,
            text_threshold=.19, target_sizes=[(image.height, image.width)])[0]
        best = {}
        for label, box, score in zip(result["labels"], result["boxes"].cpu(), result["scores"].cpu()):
            for name in names:
                if PROMPTS[name] in label.lower() and (name not in best or float(score) > best[name][0]):
                    best[name] = float(score), box.numpy()
        return {name: box for name, (_, box) in best.items()}

    state = None
    frame = -1
    uninitialized = set(PROMPTS)
    while True:
        try:
            shape, pixels = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        image = Image.fromarray(np.frombuffer(pixels, dtype=np.uint8).reshape(shape))
        frame += 1
        start = time.monotonic()
        boxes = detect(image, [name for name in PROMPTS if name in uninitialized]) if (
            uninitialized and frame % 10 == 0) else {}
        masks = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if state is None:
                # The stock predictor initializes the session from a one-frame
                # JPEG directory. Subsequent frames arrive directly from RGB.
                with TemporaryDirectory(prefix="rolling-sam2-") as folder:
                    image.save(Path(folder) / "0.jpg", quality=100, subsampling=0)
                    state = sam.init_state(folder)
                state["images"] = {}
                state["cached_features"].clear()
            state["images"][frame] = transform(image)
            state["num_frames"] = frame + 1
            for name, box in boxes.items():
                sam.add_new_points_or_box(state, frame, name, box=box)
                uninitialized.discard(name)
            if state["obj_ids"]:
                _, ids, scores = next(sam.propagate_in_video(state, frame, max_frame_num_to_track=0))
                masks = {name: np.packbits(mask).tobytes()
                         for name, mask in zip(ids, (scores[:, 0] > 0).cpu().numpy())
                         if mask.sum() >= 20}
            state["images"].pop(frame)
            for output in state["output_dict_per_obj"].values():
                output["non_cond_frame_outputs"].pop(frame - 24, None)
            for frames in state["frames_tracked_per_obj"].values():
                frames.pop(frame - 24, None)
        if boxes or frame % 90 == 0:
            print(f"ROLLING_MODELS_FRAME frame={frame} masks={list(masks)} "
                  f"model_ms={(time.monotonic() - start) * 1000:.0f}", flush=True)
        pickle.dump(masks, response, protocol=5)
        response.flush()


if __name__ == "__main__":
    serve()
