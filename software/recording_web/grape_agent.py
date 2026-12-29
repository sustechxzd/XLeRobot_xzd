"""System 2 chooses one local System 0 skill per turn. The graph is enforced locally."""
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MODEL = "deepseek-v4.1-flash-1017"
ENDPOINT = "https://api.gptsapi.net/v1/chat/completions"
DATASET = "my_dataset_mobile_1798545905.9126866"
EPISODE = 0
SKILLS = {
    "detect_grapes": "技能2：从当前头部相机取新图，用本地 SAM 3 判断有无葡萄。",
    "move_viewpoint": "技能1：只回放固定轨迹的底盘速度，不控制机械臂，只允许一次。",
    "request_human": "技能3：提出人类接管请求并停止自主操作。",
    "finish": "已检测到葡萄，结束任务，不再执行动作。",
}
SYSTEM = """你是 XLeRobot 的 System 2 调度器。只能通过调用一个无参数工具决定下一步。
严格按照执行记录：第一步 detect_grapes。最后一次检测 found 为 true 就 finish。
第一次未检测到葡萄则 move_viewpoint，移动成功后必须再 detect_grapes。
第二次仍未检测到才 request_human。禁止重复移动、推测检测结果或自行生成动作。
只输出一次工具调用，不要解释。"""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def deepseek(history):
    try:
        key = (ROOT / "gptsapi_apikey.txt").read_text(encoding="utf-8-sig").strip()
    except OSError:
        raise RuntimeError("无法读取本地 GPTsAPI 密钥文件") from None
    key = re.sub(r"^(?:export\s+)?[\w]*KEY\s*[:=]\s*", "", key, flags=re.I).strip("\"'").removeprefix("Bearer ").strip()
    if not key or any(c.isspace() for c in key) or not key.isascii():
        raise RuntimeError("GPTsAPI 密钥格式无效")
    tools = [{"type": "function", "function": {"name": name, "description": desc,
              "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
             for name, desc in SKILLS.items()]
    payload = {"model": MODEL, "max_tokens": 512, "temperature": 0,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": "寻找葡萄。执行记录：" + json.dumps(history)}],
               "tools": tools, "tool_choice": "auto"}
    request = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        timeout = 6 if history and history[-1].get("found") else 25
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            message = json.load(response)["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if len(calls) == 1:
            function = calls[0]["function"]
            if json.loads(function.get("arguments") or "{}") == {} and function["name"] in SKILLS:
                return function["name"]
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"DeepSeek 接口返回 HTTP {exc.code}") from None
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError):
        raise RuntimeError("DeepSeek 请求失败或返回格式异常") from None
    raise RuntimeError("DeepSeek 未返回唯一、有效的技能调用")


def next_allowed(history):
    if not history or history[-1]["skill"] == "move_viewpoint":
        return "detect_grapes"
    if history[-1]["found"]:
        return "finish"
    return "request_human" if len(history) == 3 else "move_viewpoint"


def run_graph(skills, decide=deepseek):
    history = []
    for _ in range(4):
        skills.event("thinking", "DeepSeek 正在选择下一步")
        try:
            choice = decide(history)
        except RuntimeError as exc:
            skills.check()
            if next_allowed(history) != "finish":
                raise
            skills.event("warning", f"{exc}，SAM 3 已确认葡萄，按本地规则结束")
            return skills.event("success", "已发现葡萄，任务完成")
        skills.check()
        if choice != next_allowed(history):
            raise RuntimeError("模型请求不符合任务顺序，已阻止执行")
        skills.event(choice, "DeepSeek → " + choice)
        if choice == "detect_grapes":
            result = skills.detect()
            history.append({"skill": choice, "found": result["found"], "score": result["score"]})
        elif choice == "move_viewpoint":
            skills.move()
            history.append({"skill": choice, "completed": True})
        elif choice == "finish":
            return skills.event("success", "已发现葡萄，任务完成")
        else:
            return skills.handover("两次均未检测到葡萄，请人工接管")
    raise RuntimeError("任务步数异常")


class System0:
    def __init__(self, panel, mobile, motion, link, automatic):
        self.panel = panel
        self.mobile = mobile
        self.motion = motion
        self.link = link
        self.automatic = automatic
        self.vision = None
        self.state = dict(stage="starting", events=[], views=[], moved=False, frames=0)

    def check(self):
        self.link.check()

    def event(self, stage, text):
        self.state.update(stage=stage, message=text)
        self.state["events"].append({"time": time.strftime("%H:%M:%S"), "stage": stage, "text": text})
        self.panel.update("agent", force=True, agent=self.state)

    def detect(self):
        from grape_vision import GrapeVision

        if self.vision is None:
            self.event("loading", "正在加载本地 SAM 3 权重")
            self.vision = GrapeVision()
        self.check()
        index = len(self.state["views"])
        self.event("capturing", f"正在采集第 {index+1} 个视角")
        image = self.vision.capture(self.panel.folder / f"view{index}.jpg")
        self.check()
        self.state["views"].append({"captured": time.strftime("%H:%M:%S")})
        self.event("segmenting", "头部图像已更新，正在分割葡萄")
        result = self.vision.segment(image, self.panel.folder / f"mask{index}.png")
        self.check()
        self.state["views"][index].update(result)
        text = f"发现葡萄，分数 {result['score']:.1%}" if result["found"] else "当前视角未检测到葡萄"
        self.event("detected", text)
        return result

    def update(self, phase, **data):
        # Adapter for motion.run. Keep the existing motor watchdog and cleanup.
        if data.get("error"):
            self.state["motion_error"] = data["error"]
            return
        if phase == "stopping" and data.get("finished"):
            self.state.update(frames=data["frames"])
        if phase == "countdown":
            self.state["total"] = data["limit"]
            self.event("countdown", f"准备实机回放，倒计时 {data['seconds']} 秒")
        elif phase == "moving":
            self.state["frames"] = data["frames"]
            if self.state["stage"] != "moving":
                self.event("moving", "底盘移动中")

    def move(self):
        from types import SimpleNamespace
        if self.state["moved"] or len(self.state["views"]) != 1 or self.state["views"][0].get("found") is not False:
            raise RuntimeError("不满足换视角条件")
        if not self.automatic:
            self.event("approval", "未发现葡萄，等待确认本次实机移动")
            deadline = time.monotonic() + 120
            while not (self.panel.folder / "approved").exists():
                if time.monotonic() > deadline:
                    raise RuntimeError("移动确认超时，请重新检查场景")
                self.link.wait(time.monotonic() + 0.08)
        self.check()
        self.event("preflight", "检查头部相机连接和底盘轮电机 ID 9、10")
        args = SimpleNamespace(dataset=DATASET, episode=EPISODE, speed=1.0, preview_folder=self.panel.folder)
        self.motion.run(self.mobile, args, self, ROOT, link=self.link)
        if self.state.get("motion_error"):
            raise RuntimeError(self.state["motion_error"])
        self.check()
        self.state.update(moved=True)
        self.event("moved", "底盘回放完成，两轮已停止并解除使能")

    def handover(self, reason):
        self.event("handover", reason)


def run(mobile, motion, panel, automatic):
    import sys
    skills = System0(panel, mobile, motion, motion.Link(sys.stdin.fileno()), automatic)
    try:
        skills.check()
        run_graph(skills)
    except InterruptedError:
        skills.event("cancelled", "任务已取消，或控制页面已断开")
    except Exception as exc:
        # Device, network and inference failures are never negative detections.
        skills.state["fault"] = True
        skills.handover(f"任务异常，请人工检查：{str(exc)[:300]}")
