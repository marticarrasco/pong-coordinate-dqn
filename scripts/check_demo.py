"""Exercise both Tk windows and keyboard handlers without requiring human input."""
from pathlib import Path
import tkinter as tk
from types import SimpleNamespace

import torch

from pong_rl.demo import Match, Window
from pong_rl.dqn import greedy, load_policy

torch.set_num_threads(1)
path = Path("results/runs/main-vanilla-101/policy.npz")
policy = greedy(load_policy(path))
for mode in ("play", "watch"):
    root = tk.Tk()
    root.withdraw()
    match = Match(policy, mode, 70000)
    window = Window(root, match, path.parent.name)
    before = match.obs.copy()
    window.press(SimpleNamespace(keysym="Up"))
    window.refresh()
    window.release(SimpleNamespace(keysym="Up"))
    if mode == "play" and match.obs[5] >= before[5]:
        raise RuntimeError("right paddle did not respond")
    window.press(SimpleNamespace(keysym="space"))
    window.release(SimpleNamespace(keysym="space"))
    previous = match.env.steps
    root.after(100, root.quit)
    root.mainloop()
    if not match.paused or match.env.steps != previous:
        raise RuntimeError("pause did not freeze the point")
    if window.photo.width() != 760 or not root.bind("<KeyPress>"):
        raise RuntimeError("display or binding missing")
    # Cancel remaining frame callbacks before constructing another Tcl interpreter.
    for timer in root.tk.call("after", "info"):
        root.after_cancel(timer)
    window.press(SimpleNamespace(keysym="Escape"))
    print(mode, "Tk image, action handler, pause, close verified")
