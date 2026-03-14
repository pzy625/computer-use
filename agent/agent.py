import os
import json
import redis
import datetime
import time

try:
    from computer_use_demo.loop import sampling_loop
    from computer_use_demo.tools import ComputerTool
except ImportError:
    print("Warning: computer-use-demo modules not found. Using dummy actions.")
    sampling_loop = None

SESSION_ID = os.getenv("SESSION_ID")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
r = redis.from_url(REDIS_URL, decode_responses=True)


class ComputerAgent:
    def __init__(self, session_id):
        self.session_id = session_id
        self.task_queue = f"tasks:{session_id}"
        self.progress_channel = f"progress:{session_id}"

    def publish_status(self, content, msg_type="text"):
        payload = {
            "session_id": self.session_id,
            "type": msg_type,
            "content": content,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }
        r.publish(self.progress_channel, json.dumps(payload))

    def run_computer_use_loop(self, instruction):
        """
        调用导入的 computer-use-demo 功能执行任务
        """
        self.publish_status(f"🚀 开始执行 Computer Use 任务: {instruction}")

        if sampling_loop:
            pass
        else:
            time.sleep(2)
            self.publish_status(f"模拟操作：点击了屏幕中心以响应 '{instruction}'")

    def start(self):
        self.publish_status("🤖 Agent 已在虚拟机内部启动", "system")
        while True:
            task_data = r.brpop(self.task_queue, timeout=0)
            if task_data:
                instruction = task_data[1]
                try:
                    self.run_computer_use_loop(instruction)
                    self.publish_status(f"✅ 任务完成: {instruction}")
                except Exception as e:
                    self.publish_status(f"❌ 执行失败: {str(e)}", "error")

    def finish_task(self, final_result):
        payload = {
            "type": "complete",
            "content": final_result
        }
        r.publish(self.progress_channel, json.dumps(payload))

if __name__ == "__main__":
    agent = ComputerAgent(SESSION_ID)
    agent.start()