import json, os
from dotenv import load_dotenv
from pipeline.trainer import Trainer

if __name__ == "__main__":
    load_dotenv()  # load .env if present (optional)
    with open("config.json","r") as f:
        cfg = json.load(f)
    Trainer(cfg).run()
