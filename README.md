# SmolVLM2 from scratch

A readable PyTorch implementation of SmolVLM2 for the 256M, 500M, and 2.2B instruct checkpoints. The focus is on architectural clarity and straightforward inference for images, multiple images, and video.

This makes it easy to step through the code in a debugger and follow tensors from input to output. You can see how code follows image pixels or video frames through the vision encoder, into the language model, and out as generated text.

The implementation follows the methods in the SmolVLM2 paper and loads the official Hugging Face weights, making it easier to understand the model's inner workings by studying the code alongside the model it reproduces.

## Architecture

![SmolVLM2 architecture](smolvlm2_architecture.png)

The main pieces are:

- **Vision encoder** — turns image tiles or video frames into visual features.
- **Connector** — compresses and projects those features into the language model's hidden size.
- **Language model** — reads the visual and text embeddings together and generates the answer one token at a time.

Video frames go through the same visual path as images. The processor handles frame selection, timestamps, image tiling, and the chat template which is used to build the input into the actual model.

### Image processing example

The diagram below follows one 700 × 400 image through the 500M checkpoint's default processor. Its 12 image tiles and one whole-image view become 13 visual inputs, which the vision encoder and connector turn into 832 visual token embeddings.

![SmolVLM2 image processing pipeline for a 700 by 400 image, showing resize, 12 tiles plus one whole-image view, vision encoding, token compression, and decoder input](smolvlm2_image_processing_pipeline.png)

## Setup

Python 3.12+ and [uv](https://docs.astral.sh/uv/) are required for the setup below.

```bash
uv sync
```

The project is configured to use PyTorch with CUDA 12.6. Adjust the PyTorch index in `pyproject.toml` if you are using a different CUDA version or running on CPU.

### Model weights

Download whichever checkpoints you want to use into separate directories at the repository root:

```bash
hf download HuggingFaceTB/SmolVLM2-256M-Video-Instruct --local-dir smolvlm2-256M-weights
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --local-dir smolvlm2-500M-weights
hf download HuggingFaceTB/SmolVLM2-2.2B-Instruct --local-dir smolvlm2-2.2B-weights
```

The 500M checkpoint has one `model.safetensors` file and no index. The loader also handles indexed checkpoints with multiple shards.

### Inference

Use `--weights-dir` to select the model size and `--media-type` to select an image or video:

```bash
uv run python inference.py --weights-dir smolvlm2-256M-weights --media-path photo.jpg --media-type image
uv run python inference.py --weights-dir smolvlm2-500M-weights --media-path photo.jpg --media-type image
uv run python inference.py --weights-dir smolvlm2-2.2B-weights --media-path clip.mp4 --media-type video
```

You can use `--media-type video` with any of the three sizes.

## Project layout

The project separates the SigLIP vision encoder, Llama language model, multimodal connector, image and video processing, and inference code. The 500M checkpoint is the reference for the shape examples in the code; the configuration reads model dimensions from the selected checkpoint.

## References

- [SmolVLM2 model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
- [SmolVLM2 paper](https://arxiv.org/abs/2504.05299)
- [Idefics3 documentation](https://huggingface.co/docs/transformers/model_doc/idefics3)

## Licence

The code is released under the [MIT licence](LICENSE). The pretrained weights are released under [Apache 2.0](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct).
