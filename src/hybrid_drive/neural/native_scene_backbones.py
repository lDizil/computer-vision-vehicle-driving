"""Explicit offline loader profiles for the frozen MV scene-bridge backbones."""
from importlib.metadata import version
import platform

from hybrid_drive.assets.alignment_models import verify_alignment_models
from hybrid_drive.neural import pretrained_alignment as legacy


_NATIVE_PACKAGES = {
    "torch": "2.8.0",
    "transformers": "4.57.3",
    "tokenizers": "0.22.2",
    "huggingface-hub": "0.36.2",
    "safetensors": "0.6.2",
    "regex": "2026.11.25",
}
_SCENE_PROMPT_IDS = (688, 253, 16589, 6200, 13, 310, 253, 4236, 7431, 13230, 32, 35378)


def load_native_scene_bridge(asset_root, *, linux_candidate=False, linux_cuda_dino=False):
    """Load locally verified scene-bridge assets on CPU; never use a downloader."""
    runtime = _native_runtime(linux_candidate=linux_candidate, linux_cuda_dino=linux_cuda_dino)
    vision_path, language_path, provenance = verify_alignment_models(asset_root)

    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, GPTNeoXTokenizerFast

    tokenizer = GPTNeoXTokenizerFast.from_pretrained(language_path, local_files_only=True)
    legacy._validate_token_aliases(tokenizer)
    prompt = legacy._SCENE_BRIDGE_PROMPT
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if tuple(ids) != _SCENE_PROMPT_IDS:
        raise ValueError("Scene bridge Pythia prompt token sequence differs")

    config = legacy._checked_config(
        GPTNeoXConfig, language_path, model_type="gpt_neox", hidden_size=legacy._LLM_DIM,
        vocab_size=legacy._VOCAB_SIZE, max_position_embeddings=legacy._CONTEXT_SIZE,
        num_hidden_layers=6, num_attention_heads=8,
    )
    vision = legacy._load_vision(vision_path)
    language = legacy._PythiaPrefix(
        legacy._load_model(GPTNeoXForCausalLM, language_path, config, ignored=legacy._PYTHIA_LEGACY_BUFFERS),
        ids,
    )
    provenance.update(
        runtime=runtime,
        preprocessing=legacy._vision_preprocessing(),
        tokenization={"aliases": dict(legacy._TOKEN_ALIASES), "prompt": prompt, "prompt_ids": ids},
    )
    return vision, language, provenance


def _native_runtime(*, linux_candidate=False, linux_cuda_dino=False):
    host = platform.system(), platform.machine()
    linux = host[0] == 'Linux' and host[1] in ('x86_64','amd64')
    if (type(linux_candidate) is not bool or type(linux_cuda_dino) is not bool
            or linux_cuda_dino and not linux_candidate
            or not (linux if linux_candidate else host==('Darwin','arm64'))):
        raise RuntimeError('The selected offline backbone profile does not match the host')
    packages = {}
    for package, expected in _NATIVE_PACKAGES.items():
        if linux and package == 'torch':
            expected += '+cu126' if linux_cuda_dino else '+cpu'
        actual = version(package)
        if actual != expected:
            raise RuntimeError(f"Native scene bridge requires {package}=={expected}, found {actual}")
        packages[package] = actual
    if linux_cuda_dino:
        profile = "scene-bridge-linux-amd64-cu126-dino-diagnostic-v1"
    else:
        profile = "scene-bridge-linux-amd64-cpu-candidate-v1" if linux else "scene-bridge-native-macos-arm64-v1"
    return {
        **packages,
        "profile": profile,
        "device": "cpu", "dtype": "float32", "attention": "eager",
        "python": platform.python_version(), "os_release": platform.release() if linux else platform.mac_ver()[0],
        "legacy_linux_bit_parity": False,
    }
