
import os, json, random
from typing import List, Dict, Any
from pydantic import BaseModel
from openai import OpenAI
import gradio as gr

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

class Observation(BaseModel):
    text: str
    context: Dict[str, Any] = {}

class Action(BaseModel):
    command: str

class Reward(BaseModel):
    value: float

EMAILS = [
    {"id": 1, "text": "Server is down, urgent fix needed", "label": "urgent", "priority": "high"},
    {"id": 2, "text": "Weekly newsletter", "label": "spam", "priority": "low"},
    {"id": 3, "text": "Schedule meeting tomorrow", "label": "meeting", "priority": "medium"},
]

CSV_DATA = [
    {"name": "A", "age": "", "salary": "1000"},
    {"name": "A", "age": "", "salary": "1000"},
    {"name": "B", "age": "25", "salary": ""},
]

BUGGY_CODE = "def add(a,b): return a-b"
TEST_CASES = [((2,3),5), ((5,5),10)]

class WorkEnv:
    def __init__(self):
        self.tasks = ["email", "data", "code"]
        self.current_task = None
        self.step_count = 0
        self.done = False
        self.memory = []
        self.max_steps = 5

    def reset(self):
        self.current_task = random.choice(self.tasks)
        self.step_count = 0
        self.done = False
        self.memory = []

        if self.current_task == "email":
            return Observation(text="Classify emails", context={"emails": EMAILS})
        if self.current_task == "data":
            return Observation(text="Clean dataset", context={"rows": CSV_DATA})
        return Observation(text="Fix code", context={"code": BUGGY_CODE})

    def step(self, action: Action):
        self.step_count += 1
        reward = 0.0
        error = None

        try:
            cmd = action.command
            self.memory.append(cmd)

            if self.current_task == "email":
                if "classify" in cmd:
                    reward += 0.5
                else:
                    reward -= 0.3
            elif self.current_task == "data":
                if "clean" in cmd or "remove_duplicates" in cmd:
                    reward += 0.5
                else:
                    reward -= 0.3
            else:
                if "fix" in cmd:
                    reward += 0.6
                else:
                    reward -= 0.3

            if self.step_count >= self.max_steps:
                self.done = True

        except Exception as e:
            error = str(e)
            reward -= 0.5

        return Observation(text="Continue", context={}), Reward(value=reward), self.done, {"error": error}

def run():
    env = WorkEnv()
    obs = env.reset()
    rewards = []
    step = 0

    print(f"[START] task={env.current_task} env=work-sim model={MODEL_NAME}")

    while True:
        step += 1

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": obs.text}]
        )

        action = response.choices[0].message.content.strip().replace("\n"," ")
        obs, reward, done, info = env.step(Action(command=action))
        rewards.append(f"{reward.value:.2f}")

        err = info.get("error") if info.get("error") else "null"
        print(f"[STEP] step={step} action={action} reward={reward.value:.2f} done={str(done).lower()} error={err}")

        if done:
            break

    success = "true" if rewards and float(rewards[-1]) > 0 else "false"
    print(f"[END] success={success} steps={step} rewards={','.join(rewards)}")

def ui_run():
    return "Simulation Ready"

ui = gr.Interface(fn=ui_run, inputs=[], outputs="text", title="AI Work Simulator")

if __name__ == "__main__":
    run()
    ui.launch(server_name="0.0.0.0", server_port=7860)
