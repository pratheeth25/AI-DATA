from config import SMALL, LARGE
from gateway.learning import base, probability


def models(names):
    def first(options):
        return next((m for m in options if m in names), None)
    return (first([SMALL,"qwen2.5:0.5b","hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest"]),
            first([LARGE,"llama3.2:3b"]))


def route(prompt, names, choice="Auto", planning=False, router=None):
    small, large = models(names)
    if choice != "Auto":
        return (small if choice=="Small Model" else large), "Manual selection"
    score = probability(router if router is not None else base(),prompt)
    preferred = large if score >= .5 else small
    reason = f"Learned routing · large tier score {score:.1%}"
    if planning and large and .25 <= score < .5:
        preferred = large
        reason += " · structured repair safeguard"
    return preferred or small or large, reason if preferred else reason+" · available substitute"

