"""Camera-only process. Never connect to the robot or send motor commands."""
from pathlib import Path
from contextlib import contextmanager
import threading
import sys
import time


def preview(folder, stop=None, on_frame=None):
    import cv2

    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from robots.xlerobot_2wheels.config_xlerobot_2wheels import HEAD_CAMERA_PATH

    camera = cv2.VideoCapture(str(HEAD_CAMERA_PATH), cv2.CAP_V4L2)
    try:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        next_frame = time.monotonic() + .3
        while stop is None or not stop.is_set():
            ok, image = camera.read()
            if not ok:
                raise RuntimeError("头部相机读取失败")
            now = time.monotonic()
            if now < next_frame:
                continue
            next_frame = now + .08
            temp = folder / "writing.jpg"
            if not cv2.imwrite(str(temp), image, [cv2.IMWRITE_JPEG_QUALITY, 82]):
                raise RuntimeError("预览编码失败")
            temp.replace(folder / "head.jpg")
            if on_frame:
                on_frame(now)
    finally:
        camera.release()


@contextmanager
def moving_preview(folder, link):
    """Publish atomic snapshots for /camera/head without blocking the wheel loop."""
    stop = threading.Event()
    ready = threading.Event()
    latest = None
    failure = None

    def published(stamp):
        nonlocal latest
        latest = stamp
        ready.set()

    def capture():
        nonlocal failure
        try:
            preview(folder, stop, published)
        except Exception as exc:
            failure = exc
        finally:
            ready.set()

    def check():
        if failure:
            raise RuntimeError("移动预览失败，请检查头部相机连接") from failure
        if latest is None or time.monotonic() - latest > 1:
            raise RuntimeError("头部画面未更新，已中止底盘任务")

    reader = threading.Thread(target=capture, daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 5
        while not ready.wait(.05):
            link.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("等待头部相机超时")
        check()
        yield check
    finally:
        stop.set()
        reader.join(timeout=1)
    if reader.is_alive():
        raise RuntimeError("头部相机尚未释放，无法再次检测")


if __name__ == "__main__":
    preview(Path(sys.argv[1]))
