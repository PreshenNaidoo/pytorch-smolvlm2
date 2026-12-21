import json

import argparse
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer
from torchvision.transforms.v2 import functional as tvF

from configuration import SmolVLMConfig
from image_processing import SmolVLM2ImageProcessor
from modelling_smolvlm2 import SmolVLM2ForConditionalGeneration
from processing_smolvlm2 import SmolVLM2Processor
from video_processing import SmolVLM2VideoProcessor


def load_weights(model: torch.nn.Module, weights_dir: str) -> None:
    # Read the selected directory's model.safetensors file, or its index and
    # shards if the checkpoint has more than one file. Load with strict=True.
    weights_path = Path(weights_dir)
    index_path = weights_path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        state_dict = {}
        for shard_name in dict.fromkeys(weight_map.values()):
            state_dict.update(load_file(weights_path / shard_name))
    else:
        state_dict = load_file(weights_path / "model.safetensors")

    if getattr(getattr(model, "config", None), "tie_word_embeddings", False):
        embedding_key = "model.text_model.embed_tokens.weight"
        head_key = "lm_head.weight"
        if head_key not in state_dict and embedding_key in state_dict:
            state_dict[head_key] = state_dict[embedding_key]

    model.load_state_dict(state_dict, strict=True)


@torch.inference_mode()
def run_inference(
    weights_dir: str,
    media_path: str,
    media_type: Literal["image", "video"] = "image",
    prompt: str = "Describe this.",
    max_new_tokens: int = 50,
) -> str:
    # Read config.json and processor_config.json from weights_dir so model
    # dimensions and image_seq_len match the selected 256M, 500M, or 2.2B checkpoint.
    # Load the tokenizer, local processor, model, and weights from that directory.
    if media_type not in ("image", "video"):
        raise ValueError("media_type must be 'image' or 'video'.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative.")
    if max_new_tokens == 0:
        return ""

    weights_path = Path(weights_dir)
    config_data = json.loads((weights_path / "config.json").read_text(encoding="utf-8"))
    config = SmolVLMConfig(config_data)
    processor_config = json.loads((weights_path / "processor_config.json").read_text(encoding="utf-8"))
    preprocessor_config = json.loads((weights_path / "preprocessor_config.json").read_text(encoding="utf-8"))
    video_config = preprocessor_config["video_sampling"]

    tokenizer = AutoTokenizer.from_pretrained(weights_dir, local_files_only=True)

    processor = SmolVLM2Processor(
        image_processor=SmolVLM2ImageProcessor(
            target_longest_edge=preprocessor_config["size"]["longest_edge"],
            max_image_size=preprocessor_config["max_image_size"]["longest_edge"],
            resample=preprocessor_config["resample"],
        ),
        tokenizer=tokenizer,
        video_processor=SmolVLM2VideoProcessor(
            fps=video_config["fps"],
            max_frames=video_config["max_frames"],
            frame_size=video_config["video_size"]["longest_edge"],
        ),
        image_seq_len=processor_config["image_seq_len"],
    )
    
    conversation = [{
        "role": "user",
        "content": [{"type": media_type}, {"type": "text", "text": prompt}],
    }]
    formatted_prompt = processor.apply_chat_template(conversation)

    if media_type == "image":
        with Image.open(media_path) as image:
            pixels = tvF.pil_to_tensor(image.convert("RGB"))
        inputs = processor([formatted_prompt], images=[[pixels]])
    else:
        import av

        with av.open(media_path) as container:
            if not container.streams.video:
                raise ValueError("The media file has no video stream.")
            stream = container.streams.video[0]
            if not stream.average_rate:
                raise ValueError("Could not determine the video frame rate.")
            source_fps = float(stream.average_rate)
            frames = [
                torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
                for frame in container.decode(stream)
            ]
        if not frames:
            raise ValueError("The video stream has no decoded frames.")
        inputs = processor([formatted_prompt], videos=[torch.stack(frames)], source_fps=[source_fps])

    model = SmolVLM2ForConditionalGeneration(config)
    load_weights(model, weights_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    inputs = {name: value.to(device) for name, value in inputs.items()}

    generation_path = weights_path / "generation_config.json"
    generation_config = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else {}
    eos = generation_config.get("eos_token_id")
    if eos is None:
        eos = config_data.get("eos_token_id", tokenizer.eos_token_id)
    eos_ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])

    # Send the media during prefill. Cached calls only need the next token
    # and a mask that covers the prompt and all tokens generated so far.
    logits, kv_cache = model(**inputs)
    attention_mask = inputs["attention_mask"]
    generated_ids = []
    for step in range(max_new_tokens):
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        token_id = next_token.item()
        if token_id in eos_ids:
            break
        generated_ids.append(token_id)
        if step + 1 == max_new_tokens:
            break
        attention_mask = torch.cat((attention_mask, attention_mask.new_ones((1, 1))), dim=1)
        logits, kv_cache = model(input_ids=next_token, attention_mask=attention_mask, kv_cache=kv_cache)

    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    project_dir = Path(__file__).resolve().parent
    parser.add_argument("--weights-dir", default=str(project_dir / "smolvlm2-500M-weights"))
    parser.add_argument("--media-path", default=str(project_dir / "test_image.jpg"))
    parser.add_argument("--media-type", choices=("image", "video"), default="image")
    #parser.add_argument("--media-path", default=str(project_dir / "test_video.mp4"))
    #parser.add_argument("--media-type", choices=("image", "video"), default="video")
    parser.add_argument("--prompt", default="Describe this.")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    args = parser.parse_args()

    print(run_inference(
        weights_dir=args.weights_dir,
        media_path=args.media_path,
        media_type=args.media_type,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
    ))


if __name__ == "__main__":
    main()
