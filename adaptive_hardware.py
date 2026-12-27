"""adaptive_hardware.py - Hardware-Adaptive Model & Layer Scaling for Needle and Local LLMs.

Automatically detects CPU cores, RAM, and GPU capability:
- GPU available / High CPU: Full GPU layers offload (-ngl 99), Needle 3 laddered layers.
- Standard / Low-Resource CPU: Needle 2 (12ms sub-second routing) + dedicated zero-tool Needle 3 embedder (3072-dim embeddings).
"""

import os
import warnings
import logging
from pathlib import Path
from typing import Callable, Optional, Tuple
import psutil

# Silence HuggingFace and Tokenizer warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", message=".*symlink.*")
warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

ROOT_DIR = Path(__file__).parent.resolve()

try:
    import needle
except ImportError:
    needle = None


def detect_hardware_tier() -> dict:
    """Evaluate system hardware specs and return optimal execution tier."""
    cpu_cores = os.cpu_count() or 2
    vm = psutil.virtual_memory()
    available_gb = vm.available / (1024**3)

    # Check GPU availability
    has_gpu = False
    gpu_name = "None"
    try:
        from voice_output import HardwareProfileDetector
        profile = HardwareProfileDetector.get_profile()
        gpus = profile.get("gpus", [])
        if gpus:
            has_gpu = True
            gpu_name = gpus[0].get("name", "GPU")
    except Exception:
        pass

    # Forced override via environment variable if requested
    forced_gen = os.environ.get("NEEDLE_GENERATION")
    if forced_gen in ("2", "3"):
        target_gen = int(forced_gen)
    else:
        # If GPU present and high memory or high core count -> Needle 3 full 20 layers
        if has_gpu and cpu_cores >= 8 and available_gb >= 8.0:
            target_gen = 3
        else:
            # Optimal edge mode: Needle 2 for 12ms sub-second voice tool routing
            target_gen = 2

    return {
        "cpu_cores": cpu_cores,
        "available_ram_gb": round(available_gb, 2),
        "has_gpu": has_gpu,
        "gpu_name": gpu_name,
        "target_generation": target_gen,
        "gpu_layers": 99 if has_gpu else 0,
    }


def init_adaptive_needle(tools: list) -> Tuple[object, Callable]:
    """Initialize Needle router and embedding function adapted to system CPU and GPU."""
    if needle is None:
        raise RuntimeError("needle library is not installed.")

    hw = detect_hardware_tier()
    target_gen = hw["target_generation"]
    print(
        f"  -> [Adaptive Hardware] CPU: {hw['cpu_cores']} cores | RAM: {hw['available_ram_gb']}GB | "
        f"GPU: {hw['gpu_name']} | Target Needle Gen: {target_gen} (GPU Layers: {hw['gpu_layers']})"
    )

    agent = None
    tool_idx_path = ROOT_DIR / "model" / "tools.idx"
    tool_idx_arg = str(tool_idx_path) if tool_idx_path.exists() else None

    # 1. Initialize tool router
    if target_gen == 3:
        try:
            agent = needle.Needle(tools=tools, generation=3)
        except Exception:
            agent = None

    if agent is None:
        try:
            if tool_idx_arg:
                agent = needle.Needle(tools=tools, generation=2, tool_index_path=tool_idx_arg)
            else:
                agent = needle.Needle(tools=tools, generation=2)
        except Exception:
            agent = needle.Needle(tools=tools)

    # 2. Initialize embedding function:
    # Phase 12: Frozen INT8 ONNX all-MiniLM-L6-v2 (384-dim, <= 23MB RAM) is the primary embed_fn
    # shared across MemoryManager, LearnedPatternStore, and SemanticToolRouter.
    embed_fn = None
    try:
        from minilm_embedder import get_minilm_embedder
        minilm = get_minilm_embedder()
        if minilm.is_ready:
            embed_fn = minilm.embed
            print("  -> [Adaptive Hardware] Primary embed_fn: Frozen INT8 all-MiniLM-L6-v2 (384-dim).")
    except Exception as e:
        print(f"  -> [Adaptive Hardware] MiniLM embedder unavailable ({e}). Falling back...")

    if embed_fn is None:
        if getattr(agent, "_generation", 0) >= 3 and hasattr(agent, "embed") and callable(agent.embed):
            embed_fn = agent.embed
        elif hw["available_ram_gb"] >= 2.5:
            try:
                # Standalone zero-tool Needle 3 instance dedicated for embeddings (bypasses tool grammar compilation)
                embedder = needle.Needle(tools=[], generation=3)
                if hasattr(embedder, "embed") and callable(embedder.embed):
                    embed_fn = embedder.embed
            except Exception:
                pass
        else:
            print(f"  -> [Adaptive Hardware] Low RAM ({hw['available_ram_gb']}GB < 2.5GB). Using lightweight 128-dim hash embedder.")

    if embed_fn is None:
        from minilm_embedder import fallback_128_hash_embed

        embed_fn = fallback_128_hash_embed

    agent.embed = embed_fn
    return agent, embed_fn
