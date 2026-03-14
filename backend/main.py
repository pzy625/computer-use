import asyncio
import datetime
import json
import os
import socket
import uuid
import docker
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from redis.asyncio import Redis
from bson import ObjectId

app = FastAPI(title="Computer Use Agent Orchestrator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

mongo_client = AsyncIOMotorClient(MONGO_URL)
db = mongo_client.computer_use_db
redis_client = Redis.from_url(REDIS_URL, decode_responses=True)

try:
    docker_client = docker.from_env()
except Exception as e:
    print(f"Docker 核心未就绪: {e}")
    docker_client = None

from anthropic import Anthropic

client = Anthropic(api_key="YOUR_API_KEY")

COMPUTER_TOOL = {
    "type": "computer_20241022",
    "name": "computer",
    "display_width_px": 1024,
    "display_height_px": 768,
    "display_number": 1,
}


@app.websocket("/ws/{session_id}")
async def chat_handler(websocket: WebSocket, session_id: str):
    await websocket.accept()
    # 存储当前会话的历史记录，Claude 需要上下文来连续操作
    history = []

    while True:
        data = await websocket.receive_json()
        user_msg = data.get("content")
        history.append({"role": "user", "content": user_msg})

        response = client.beta.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            tools=[COMPUTER_TOOL],
            messages=history,
            betas=["computer-use-2024-10-22"]
        )

        for block in response.content:
            if block.type == "text":
                await websocket.send_json({"type": "ai", "content": block.text})

            elif block.type == "tool_use":
                task_payload = {
                    "action": block.name,
                    "input": block.input,
                    "tool_use_id": block.id
                }
                await redis.publish(f"agent_tasks_{session_id}", json.dumps(task_payload))

                await websocket.send_json(
                    {"type": "system", "content": f"AI 正在使用工具: {block.input.get('action')}"})

def get_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def wait_for_port(port, host='localhost', timeout=15.0):
    start_time = time.time()
    while True:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.5)
            if time.time() - start_time > timeout:
                return False


@app.post("/sessions")
async def create_session():
    s_id = str(uuid.uuid4())
    port = get_free_port()

    try:
        await db.sessions.insert_one({
            "session_uuid": s_id,
            "vnc_port": port,
            "status": "running"
        })

        container = docker_client.containers.run(
            image="computer-use-agent:latest",
            detach=True,
            network="computer_use_net",
            environment={"SESSION_ID": s_id, "REDIS_URL": "redis://redis:6379/0"},
            ports={'6080/tcp': port},
            name=f"agent-{s_id[:8]}"
        )

        if wait_for_port(port):
            return {"session_id": s_id, "vnc_port": port}
        else:
            raise HTTPException(status_code=500, detail="虚拟机启动超时")


    except Exception as e:
        print(f"Docker Run Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions")
async def list_sessions():
    cursor = db.sessions.find().sort("created_at", -1)
    sessions = await cursor.to_list(length=20)
    return [
        {
            "session_id": s["session_uuid"],
            "vnc_port": s["vnc_port"],
            "status": s.get("status", "running")
        } for s in sessions
    ]


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()

    while True:
        data = await websocket.receive_json()
        user_text = data.get("content")

        while True:
            response = await anthropic_client.beta.messages.create(
                model="claude-3-5-sonnet-20241022",
                tools=[COMPUTER_TOOL],
                messages=history + [{"role": "user", "content": user_text}],
                betas=["computer-use-2024-10-22"]
            )

            if response.stop_reason == "end_turn":
                ai_text = response.content[0].text
                await websocket.send_json({"type": "ai", "content": ai_text})
                break

            elif response.stop_reason == "tool_use":
                tool_call = response.content[-1]

                await redis.publish(f"agent_tasks_{session_id}", json.dumps(tool_call))

                result_data = await wait_for_agent_result(session_id)

                history.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": tool_call.id, "content": result_data['screenshot']}]
                })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)