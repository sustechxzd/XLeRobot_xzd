"""One fresh head RGB image per invocation. No images leave the machine."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SCORE = 0.50
PROMPTS = ("bunch of grapes", "grapes", "cluster of grapes", "a bunch of dark purple grapes")


class GrapeVision:
    def __init__(self):
        # Use the existing offline install without changing the teleoperation environment.
        sys.path[:0] = [str(ROOT / "outputs/sam3_grapes_ef_0im50/deps"), str(ROOT.parent / "sam3")]
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if not torch.cuda.is_available():
            raise RuntimeError("SAM 3 未检测到 CUDA 设备")
        model = build_sam3_image_model(checkpoint_path=str(ROOT / "sam3/checkpoints/sam3.pt"),
                                       load_from_HF=False)
        self.processor = Sam3Processor(model, confidence_threshold=SCORE)

    @staticmethod
    def capture(path):
        import cv2
        from PIL import Image
        from robots.xlerobot_2wheels.config_xlerobot_2wheels import HEAD_CAMERA_PATH

        camera = cv2.VideoCapture(str(HEAD_CAMERA_PATH), cv2.CAP_V4L2)
        try:
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(20):
                ok, bgr = camera.read()
                if not ok or bgr is None:
                    raise RuntimeError("头部相机读取失败，请检查 USB 连接及占用")
            if bgr.std() < 2:
                raise RuntimeError("头部画面异常，不能据此判断目标缺失")
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image.save(path, quality=94)
            return image
        finally:
            camera.release()

    def segment(self, image, path):
        import numpy as np
        import torch
        from PIL import Image
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            # Reuse the image embedding and keep the mask from the best wording.
            best = None
            for prompt in PROMPTS:
                self.processor.reset_all_prompts(state)
                output = self.processor.set_text_prompt(state=state, prompt=prompt)
                scores = output["scores"].flatten().float()
                masks = output["masks"].reshape(len(scores), image.height, image.width)
                valid = (scores >= SCORE) & (masks.sum(dim=(1, 2)) > 0)
                if not valid.any():
                    continue
                score = float(scores[valid].max())
                if best is None or score > best[0]:
                    best = (score, prompt, masks[valid].any(0))
            if best is None:
                return dict(found=False, score=None, box=None, pixels=0)
            score, prompt, mask = best
            mask = mask.cpu().numpy()
            y, x = np.nonzero(mask)
            Image.fromarray(mask.astype("uint8") * 255).save(path)
            return dict(found=True, score=round(score, 4), prompt=prompt,
                        box=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
                        pixels=int(mask.sum()))
