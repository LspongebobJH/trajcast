"""Tiny GPU probe used to smoke-test the remote queue workers."""

import argparse
import json
import os
import socket
import time

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    info = {
        "tag": args.tag,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": socket.gethostname(),
        "machine_env": os.environ.get("EXP1_MACHINE"),
        "gpu_env": os.environ.get("EXP1_GPU"),
        "worker_id_env": os.environ.get("EXP1_WORKER_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        x = torch.ones(1024, device="cuda")
        info["cuda_sum"] = float((x * 2).sum().item())
        info["device_name"] = torch.cuda.get_device_name(0)
    with open(args.out, "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
