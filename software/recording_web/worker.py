"""Bridge between the local dashboard and the existing mobile recorder."""
import argparse
import importlib.util
import json
from pathlib import Path
import select
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software/src"))


class Panel:
    def __init__(self, folder):
        self.folder = folder
        self.phase = None
        self.revision = 0
        self.last = 0
        self.done = threading.Event()
        self.thread = None

    def update(self, phase, *, force=False, **data):
        now = time.monotonic()
        if phase != self.phase:
            self.revision += 1
            self.phase = phase
        elif not force and "error" not in data and now - self.last < 0.2:
            return
        self.last = now
        event = dict(phase=phase, revision=self.revision, pending=False, **data)
        print("\n@studio " + json.dumps(event), flush=True)

    def command(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                raise KeyboardInterrupt
            revision, action = line.split()
            if int(revision) == self.revision:
                return action

    def preview(self, cameras):
        # Only peek at the RGB buffer. Never consume the recording thread's new-frame event.
        import cv2

        def encode():
            while not self.done.is_set():
                for name, camera in cameras.items():
                    try:
                        rgb = camera.read_latest(max_age_ms=600)
                        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                                [cv2.IMWRITE_JPEG_QUALITY, 78])
                        if ok:
                            temp = self.folder / (name + ".tmp")
                            temp.write_bytes(data.tobytes())
                            temp.replace(self.folder / (name + ".jpg"))
                    except (RuntimeError, TimeoutError, cv2.error):
                        continue
                self.done.wait(0.12)

        self.thread = threading.Thread(target=encode, daemon=True)
        self.thread.start()

    def close(self):
        self.done.set()
        if self.thread:
            self.thread.join(timeout=2)


def preview_only(panel):
    from lerobot.cameras.utils import make_cameras_from_configs
    from robots.xlerobot_2wheels.config_xlerobot_2wheels import xlerobot_2wheels_cameras_config

    cameras = make_cameras_from_configs(xlerobot_2wheels_cameras_config("rgb"))
    available = {}
    try:
        for name, camera in cameras.items():
            try:
                camera.connect()
                available[name] = camera
            except Exception as exc:
                print(f"{name}: {exc}")
        if not available:
            raise RuntimeError("未能打开任何相机，请检查连接和占用情况")
        panel.preview(available)
        panel.update("preview")
        while True:
            panel.command()
            time.sleep(0.15)
    finally:
        panel.close()
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preview", "start", "motion", "agent", "manual"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--dataset")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--task")
    parser.add_argument("--initial-state")
    args = parser.parse_args()
    panel = Panel(args.folder)
    try:
        if args.mode == "preview":
            return preview_only(panel)
        if args.mode == "agent":
            import grape_agent
            import base_motion
            from robots import xlerobot_2wheels
            return grape_agent.run(xlerobot_2wheels, base_motion, panel, args.automatic)
        path = ROOT / "software/examples/8_vr_teleop_with_dataset_recording_mobile.py"
        spec = importlib.util.spec_from_file_location("mobile", path)
        mobile = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mobile)
        if args.mode == "manual":
            return mobile.main([], panel=panel, manual=True)
        if args.mode == "motion":
            import motion
            return motion.run(mobile, args, panel, ROOT)
        mobile.EPISODE_LEN = mobile.BASE.EPISODE_LEN = args.seconds * mobile.FPS
        mobile.NR_OF_EPISODES = mobile.BASE.NR_OF_EPISODES = args.episodes
        if args.task:
            mobile.TASK = args.task
        argv = ["--initial-state", args.initial_state] if args.initial_state else []
        mobile.main(argv, panel=panel)
    except InterruptedError as exc:
        panel.update("stopping", interrupted=str(exc))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        panel.update("stopping", error=str(exc))
        raise
    finally:
        panel.close()


if __name__ == "__main__":
    main()
