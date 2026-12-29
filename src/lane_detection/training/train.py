"""Train LaneNet on synthetic renderings. Usage: train.py <minutes> [--resume]"""

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import net
import synth

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"  # not versioned
OUT = WEIGHTS / "lanenet"
POOL = 4000  # renders kept by each worker
BATCH = 8


def augment(image, corners):
    """Random homography, mirror and photometric changes; corners are in label pixels."""
    w, h = net.W, net.H
    base = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    scale = np.random.uniform(0.85, 1.2)
    shift = np.random.uniform(-0.07, 0.07, 2) * (w, h)
    moved = (base - (w / 2, h / 2)) * scale + (w / 2, h / 2) + shift + np.random.uniform(-0.025, 0.025, (4, 2)) * (w, h)
    M = cv2.getPerspectiveTransform(base, np.float32(moved))
    image = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    corners = cv2.perspectiveTransform((corners * 2)[None].astype(np.float32), M)[0] / 2
    if np.random.rand() < 0.5:
        image = image[:, ::-1]
        corners = corners[[1, 0, 3, 2]] * (-1, 1) + (synth.OW, 0)
    if np.random.rand() < 0.15:
        image = image[..., np.random.permutation(3)]
    return synth.photometric(np.ascontiguousarray(image)), corners


def label_maps(corners):
    bl, br, tr, tl = corners
    mask = np.zeros((synth.OH, synth.OW), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(corners * 16)), 255, cv2.LINE_AA, 4)
    lines = [synth.line_heat(a, b) for a, b in ((bl, tl), (br, tr), (bl, br), (tl, tr))]
    return np.stack([mask.astype(np.float32) / 255] + lines).astype(np.float32)


class Lanes(torch.utils.data.IterableDataset):
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        np.random.seed((os.getpid() * 7919 + int(time.time()) + info.id) % 2**31)
        cv2.setNumThreads(1)
        pool, next_slot = [], 0
        while True:
            # one new render for every few samples drawn from the pool
            if len(pool) < 16 or np.random.rand() < 0.2:
                image, camera = synth.render()
                image = cv2.resize(image, (net.W, net.H), interpolation=cv2.INTER_AREA)
                corners = synth.labels(camera)[1]
                item = (cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])[1], corners)
                if len(pool) < POOL:
                    pool.append(item)
                else:
                    pool[next_slot % POOL] = item
                    next_slot += 1
                chosen = item
            else:
                chosen = pool[np.random.randint(len(pool))]
            image, corners = augment(cv2.imdecode(chosen[0], cv2.IMREAD_COLOR), chosen[1])
            yield image, label_maps(corners)


def loss_function(logits, target):
    # lines are thin: weigh their pixels up
    weight = 1 + 12 * target
    weight[:, 0] = 1
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).mean((0, 2, 3))
    prob = torch.sigmoid(logits)
    dice = 1 - (2 * (prob * target).sum((2, 3)) + 1) / ((prob**2 + target**2).sum((2, 3)) + 1)
    return bce.sum() + 0.5 * dice.mean(0).sum(), bce.detach()


def main():
    minutes = float(sys.argv[1])
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    model = net.LaneNet()
    state = load_file(str(WEIGHTS / "mobilenetv3_small_100" / "model.safetensors"))
    missing = model.encoder.load_state_dict(state, strict=False).missing_keys
    print("missing encoder keys:", len(missing), missing[:3], flush=True)
    model = model.to(memory_format=torch.channels_last).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)
    done_minutes, step = 0.0, 0
    if "--resume" in sys.argv:
        saved = torch.load(OUT / "checkpoint.pt", weights_only=True)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        done_minutes, step = saved["minutes"], saved["step"]
    total = float(os.environ.get("TOTAL_MINUTES", minutes))

    loader = torch.utils.data.DataLoader(Lanes(), batch_size=BATCH, num_workers=2, prefetch_factor=4)
    start, last_save, running = time.time(), time.time(), []
    for images, targets in loader:
        elapsed = done_minutes + (time.time() - start) / 60
        progress = min(elapsed / total, 1)
        lr = float(1.5e-3 * min((step + 1) / 200, 1) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * progress))))
        for group in optimiser.param_groups:
            group["lr"] = lr
        x = net.to_input(images.numpy()).contiguous(memory_format=torch.channels_last)
        loss, parts = loss_function(model(x), targets)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimiser.step()
        step += 1
        running.append([loss.item()] + parts.tolist())
        if step % 25 == 0:
            mean = np.mean(running, 0)
            running = []
            print(f"step {step} min {elapsed:.1f} lr {lr:.2e} loss {mean[0]:.3f} bce " +
                  " ".join(f"{v:.4f}" for v in mean[1:]), flush=True)
        stop = (time.time() - start) / 60 >= minutes
        if time.time() - last_save > 240 or stop:
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "minutes": float(elapsed),
                        "step": step}, OUT / "checkpoint.tmp")
            os.replace(OUT / "checkpoint.tmp", OUT / "checkpoint.pt")
            last_save = time.time()
        if stop:
            break


if __name__ == "__main__":
    main()
