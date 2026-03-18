import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


DEFAULT_TARGET_SAMPLE_RATE = 16000
DEFAULT_GENERATION_MAX_LENGTH = 448


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-file Audio2Tab inference and export GP5 output.")
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Checkpoint or model directory produced by training.",
    )
    checkpoint_group.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="Model directory to load for inference.",
    )
    parser.add_argument("--audio_path", type=str, required=True, help="Audio file to transcribe.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write inference artifacts.")
    parser.add_argument(
        "--tokenizer_dir",
        type=str,
        default=None,
        help="Optional tokenizer override. Defaults to <checkpoint>/tokenizer.",
    )
    parser.add_argument(
        "--feature_extractor_dir",
        type=str,
        default=None,
        help="Optional feature extractor override. Defaults to <checkpoint>/feature_extractor.",
    )
    parser.add_argument(
        "--target_sample_rate",
        type=int,
        default=DEFAULT_TARGET_SAMPLE_RATE,
        help="Target sample rate for inference audio.",
    )
    parser.add_argument(
        "--generation_max_length",
        type=int,
        default=DEFAULT_GENERATION_MAX_LENGTH,
        help="Maximum generated sequence length.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for inference: auto, cpu, cuda, cuda:0, etc.",
    )
    return parser.parse_args()


def lazy_import_inference_modules() -> Dict[str, Any]:
    try:
        import torch
        from transformers import PreTrainedTokenizerFast, WhisperFeatureExtractor, WhisperForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Inference dependencies are missing. Install torch and transformers in the runtime session."
        ) from exc

    return {
        "torch": torch,
        "PreTrainedTokenizerFast": PreTrainedTokenizerFast,
        "WhisperFeatureExtractor": WhisperFeatureExtractor,
        "WhisperForConditionalGeneration": WhisperForConditionalGeneration,
    }


def sanitize_filename_component(value: str, max_length: int = 120) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not sanitized:
        sanitized = "sample"
    return sanitized[:max_length]


def resolve_device(device_arg: str, torch_module: Any) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def load_audio_full(audio_path: Path, target_sample_rate: int) -> List[float]:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio path does not exist: '{audio_path}'")

    try:
        import torchaudio

        waveform, sample_rate = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)
        if sample_rate != target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
        return waveform.numpy().astype("float32").tolist()
    except Exception:
        pass

    try:
        import librosa

        audio, _ = librosa.load(str(audio_path), sr=target_sample_rate, mono=True)
        return audio.astype("float32").tolist()
    except Exception as exc:
        raise RuntimeError(
            "Audio loading failed. Install torchaudio or librosa in the target runtime session, or edit infer.py "
            "for your environment."
        ) from exc


def remove_config_attribute(config: Any, name: str) -> None:
    if config is None:
        return
    try:
        if hasattr(config, name):
            delattr(config, name)
    except Exception:
        pass
    config_dict = getattr(config, "__dict__", None)
    if isinstance(config_dict, dict):
        config_dict.pop(name, None)


def configure_custom_tokenizer_generation(model: Any, tokenizer: Any, generation_max_length: int) -> None:
    config = getattr(model, "config", None)
    if config is not None:
        config.pad_token_id = tokenizer.pad_token_id
        config.bos_token_id = tokenizer.bos_token_id
        config.eos_token_id = tokenizer.eos_token_id
        config.decoder_start_token_id = tokenizer.bos_token_id

    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        if config is None:
            return
        generation_config = config
    else:
        if hasattr(config, "max_length"):
            config.max_length = None
        if hasattr(config, "forced_decoder_ids"):
            config.forced_decoder_ids = None
        if hasattr(config, "suppress_tokens"):
            config.suppress_tokens = None
        if hasattr(config, "begin_suppress_tokens"):
            config.begin_suppress_tokens = None
        for attribute_name in (
            "language",
            "task",
            "return_timestamps",
            "no_timestamps_token_id",
            "no_speech_threshold",
            "lang_to_id",
            "task_to_id",
        ):
            remove_config_attribute(config, attribute_name)

    generation_config.pad_token_id = tokenizer.pad_token_id
    generation_config.bos_token_id = tokenizer.bos_token_id
    generation_config.eos_token_id = tokenizer.eos_token_id
    generation_config.decoder_start_token_id = tokenizer.bos_token_id
    generation_config.max_length = generation_max_length
    generation_config.forced_decoder_ids = None
    generation_config.suppress_tokens = []
    if hasattr(generation_config, "begin_suppress_tokens"):
        generation_config.begin_suppress_tokens = []
    for attribute_name in (
        "language",
        "task",
        "return_timestamps",
        "no_timestamps_token_id",
        "no_speech_threshold",
        "lang_to_id",
        "task_to_id",
    ):
        remove_config_attribute(generation_config, attribute_name)


def restore_decode_token(token: str) -> str:
    if token.startswith("note:"):
        return f"clean0:{token}"
    if token == "rest":
        return "clean0:rest"
    return token


def build_decode_ready_chunk_text(tokens: Sequence[str]) -> str:
    header_tokens = [token for token in tokens if token.startswith("tempo:")]
    body_tokens = [token for token in tokens if not token.startswith("tempo:") and token != "start"]
    if not header_tokens:
        raise ValueError("Generated token sequence is missing an initial tempo token required for GP5 decode.")

    decode_body_tokens = [restore_decode_token(token) for token in body_tokens]
    wrapped_tokens = ["unknown", "downtune:0", header_tokens[0], "start", "new_measure"] + decode_body_tokens + ["end"]
    return "\n".join(wrapped_tokens) + "\n"


def try_decode_chunk_to_gp5(decode_text: str, gp5_output_path: Path) -> Optional[str]:
    try:
        from dadaGP import DadaGP

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=True, encoding="utf-8") as handle:
            handle.write(decode_text)
            handle.flush()
            DadaGP.decode(handle.name, str(gp5_output_path))
        return None
    except Exception as exc:
        return str(exc)


def main() -> None:
    print('Getting args')
    args = parse_args()
    imports = lazy_import_inference_modules()

    print('Getting paths')
    checkpoint_root = Path(args.checkpoint_path or args.model_name_or_path).expanduser().resolve()
    audio_path = Path(args.audio_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print('Getting tokenizer and feature extractor paths')
    tokenizer_dir = (
        Path(args.tokenizer_dir).expanduser().resolve() if args.tokenizer_dir else checkpoint_root / "tokenizer"
    )
    feature_extractor_dir = (
        Path(args.feature_extractor_dir).expanduser().resolve()
        if args.feature_extractor_dir
        else checkpoint_root / "feature_extractor"
    )

    print('Loading tokenizer)')
    tokenizer = imports["PreTrainedTokenizerFast"].from_pretrained(str(tokenizer_dir))
    
    print('Loading feature extractor')
    feature_extractor = imports["WhisperFeatureExtractor"].from_pretrained(str(feature_extractor_dir))
    
    print('Loading model')
    model = imports["WhisperForConditionalGeneration"].from_pretrained(str(checkpoint_root))
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    configure_custom_tokenizer_generation(model, tokenizer, args.generation_max_length)

    print('Resolving device and moving model')
    device = resolve_device(args.device, imports["torch"])
    model = model.to(device)
    model.eval()

    print('Loading and processing audio')
    audio_array = load_audio_full(audio_path, args.target_sample_rate)
    features = feature_extractor(
        audio_array,
        sampling_rate=args.target_sample_rate,
        return_attention_mask=False,
        return_tensors="pt",
    )
    input_features = features["input_features"].to(device)

    print('Generating text')
    with imports["torch"].no_grad():
        generated_ids = model.generate(input_features=input_features, max_length=args.generation_max_length)

    print('Processing generated text')
    generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    tokens = [token for token in generated_text.split() if token]

    print('Exporting results')
    safe_stem = sanitize_filename_component(audio_path.stem)
    text_path = output_dir / f"{safe_stem}.txt"
    meta_path = output_dir / f"{safe_stem}.json"
    gp5_path = output_dir / f"{safe_stem}.gp5"

    text_path.write_text(generated_text + ("\n" if generated_text else ""), encoding="utf-8")

    decode_error = None
    gp5_file = None
    try:
        decode_text = build_decode_ready_chunk_text(tokens)
        decode_error = try_decode_chunk_to_gp5(decode_text, gp5_path)
        if decode_error is None:
            gp5_file = str(gp5_path)
    except Exception as exc:
        decode_error = str(exc)

    metadata = {
        "audio_path": str(audio_path),
        "checkpoint_path": str(checkpoint_root),
        "tokenizer_dir": str(tokenizer_dir),
        "feature_extractor_dir": str(feature_extractor_dir),
        "device": device,
        "target_sample_rate": args.target_sample_rate,
        "generation_max_length": args.generation_max_length,
        "generated_text": generated_text,
        "tokens": tokens,
        "text_file": str(text_path),
        "gp5_file": gp5_file,
        "gp5_decode_error": decode_error,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
