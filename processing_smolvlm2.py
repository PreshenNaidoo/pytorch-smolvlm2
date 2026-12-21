from datetime import timedelta
import re

import torch
from num2words import num2words

from image_processing import SmolVLM2ImageProcessor
from video_processing import SmolVLM2VideoProcessor


class SmolVLM2Processor:
    """Prepare text, images, and video frames for SmolVLM2."""

    def __init__(
        self,
        image_processor: SmolVLM2ImageProcessor,
        tokenizer,
        video_processor: SmolVLM2VideoProcessor,
        image_seq_len: int = 64,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.video_processor = video_processor
        self.image_seq_len = image_seq_len

        self.image_token = "<image>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.fake_image_token = "<fake_token_around_image>"
        self.global_image_token = "<global-img>"
        self.video_token = "<video>"

    def build_image_prompt(self, rows: int, cols: int) -> str:
        # Build the text that replaces one <image> marker. Each crop and the
        # whole-image view needs self.image_seq_len consecutive <image> tokens.
        # For an image with no splitting, include only the whole-image group.
        # For a 2 x 3 split, include six crop groups and one global-image group.
        image_tokens = self.image_token * self.image_seq_len
        whole_image = (
            self.fake_image_token + self.global_image_token
            + image_tokens + self.fake_image_token
        )
        if rows == 0 and cols == 0:
            return whole_image

        crop_rows = []
        for row in range(1, rows + 1):
            crops = []
            for col in range(1, cols + 1):
                crops.append(f"{self.fake_image_token}<row_{row}_col_{col}>{image_tokens}")
            crop_rows.append("".join(crops))

        return "\n".join(crop_rows) + "\n\n" + whole_image

    def build_video_prompt(self, timestamps: list[float], duration: float) -> str:
        # Build the text that replaces one <video> marker. Include a timestamp
        # and one unsplit image-token group for every sampled video frame.

        # if timestamps = [0.0, 1.2, 2.4], then len(timestamps) is 3 and 
        # frame_count is "three". The video prompt uses it in the 
        # phrase “the following series of three frames.”
        frame_count = num2words(len(timestamps))
        video_duration = timedelta(seconds=int(duration))
        prompt = (
            f"You are provided the following series of {frame_count} frames "
            f"from a {video_duration} [H:MM:SS] video.\n"
        )

        frame_prompt = self.build_image_prompt(0, 0)
        for seconds in timestamps:
            minutes, seconds = divmod(int(seconds), 60)
            prompt += f"\nFrame from {minutes:02d}:{seconds:02d}:" + frame_prompt

        return prompt + "\n\n"

    def validate_inputs(
        self,
        prompts_list: list[str],
        images: list[list[torch.Tensor]] | None = None,
        videos: list[torch.Tensor] | None = None,
    ) -> None:
        # prompts_list: One prompt string per sample. Use <image> and <video> where
        # the corresponding media should appear.
        # images: One list per prompt, with one RGB tensor [3, height, width]
        # for each <image> marker in that prompt, in order. Use [] for a
        # prompt without images, or None if the entire batch has no images.
        # videos: A flat list of decoded RGB tensors [frames, 3, height, width].
        # Read prompts in batch order and each prompt left to right. Each
        # <video> marker takes the next tensor. Use None when there are no videos.
        if not prompts_list:
            raise ValueError("Provide at least one text prompt.")
        if images is not None and len(images) != len(prompts_list):
            raise ValueError("Provide one image list per prompt. Use an empty list for a prompt without images.")

        video_markers = 0
        for sample_idx, prompt in enumerate(prompts_list):
            image_markers = prompt.count(self.image_token)
            image_count = len(images[sample_idx]) if images is not None else 0
            if image_markers != image_count:
                raise ValueError(
                    f"Prompt at index {sample_idx} contains {image_markers} <image> markers "
                    f"but received {image_count} images."
                )
            video_markers += prompt.count(self.video_token)

        video_count = len(videos) if videos is not None else 0
        if video_markers != video_count:
            raise ValueError(
                f"The prompts contain {video_markers} <video> markers "
                f"but received {video_count} videos."
            )

    def get_num_multimodal_tokens(
        self,
        image_sizes: list[tuple[int, int]] | None = None,
        video_frame_counts: list[int] | None = None,
    ) -> dict[str, list[int]]:
        # image_sizes: One (height, width) pair per original image, in pixels
        # before resizing or splitting. For example, [(400, 700), (600, 800)]
        # describes two images. Use None to omit image counts from the result.
        # video_frame_counts: One count per video after frame sampling and
        # before batch padding. For example, [10, 64] means the first video
        # kept 10 frames and the second kept 64. Use None to omit video counts.
        #
        # The image count uses the dimensions after both resize steps: first
        # set the longest side to target_longest_edge (subject to the size cap),
        # then make both sides multiples of max_image_size. These dimensions
        # determine the crop rows and columns.
        # One image contributes
        # (rows * cols + 1) * image_seq_len tokens; an unsplit image contributes
        # image_seq_len. Each video frame contributes image_seq_len tokens.
        counts = {}
        if image_sizes is not None:
            num_image_tokens = []
            num_image_patches = []
            for height, width in image_sizes:
                num_views, _, _ = self.image_processor.get_number_of_image_patches(height, width)
                # The image processor returns zero for an unsplit image,
                # which still contributes one group of image tokens.
                num_views = max(1, num_views)
                num_image_tokens.append(num_views * self.image_seq_len)
                num_image_patches.append(num_views)
            counts["num_image_tokens"] = num_image_tokens
            counts["num_image_patches"] = num_image_patches

        if video_frame_counts is not None:
            # These are frame counts after sampling, before adding padding.
            counts["num_video_tokens"] = [
                num_frames * self.image_seq_len for num_frames in video_frame_counts
            ]

        return counts
    

    def apply_chat_template(self, conversation: list[dict], add_generation_prompt: bool = True) -> str:
        # Format system, user, and assistant messages using the checkpoint's
        # chat template. Preserve <image> and <video> markers for __call__.
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                # The 500M checkpoint template renders text and image blocks.
                # Pass video markers as text so that template renders them too.
                content = [
                    {"type": "text", "text": self.video_token}
                    if block["type"] == "video" else block
                    for block in content
                ]
            messages.append({**message, "content": content})

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    def __call__(
        self,
        prompts_list: list[str],
        images: list[list[torch.Tensor]] | None = None,
        videos: list[torch.Tensor] | None = None,
        source_fps: list[float] | None = None,
    ) -> dict[str, torch.Tensor]:
        # prompts_list: One formatted prompt string per sample, with <image>
        # and <video> markers where the corresponding media should appear.
        # images: One list per prompt, containing original RGB tensors
        # [3, height, width] in that prompt's <image> order. Use [] for a
        # prompt without images, or None if the batch has no images.
        # videos: A flat list of decoded RGB tensors [frames, 3, height, width]
        # before sampling. Supply one per <video> marker, reading each prompt
        # left to right in batch order. Use None if the batch has no videos.
        # source_fps: One original frame rate per video, in the same order as
        # videos. For a video decoded at 30 frames per second, pass 30.0.
        # Use None if there are no videos.
        #
        # Validate inputs; process images and videos; replace each marker with
        # the matching image or frame prompt; then tokenize and pad the text.
        # Return input_ids, attention_mask, pixel_values, and pixel_attention_mask
        # for SmolVLM2ForConditionalGeneration.forward.
        self.validate_inputs(prompts_list, images, videos)
        if len(source_fps or []) != len(videos or []):
            raise ValueError("Provide one source FPS per video.")

        image_data = self.image_processor.preprocess(images) if images and any(images) else None
        video_data = self.video_processor.preprocess(videos, source_fps) if videos else None

        # Split on the original markers once so the expanded <image> tokens
        # stay in the prompt and are never treated as new markers.
        media_pattern = f"({re.escape(self.image_token)}|{re.escape(self.video_token)})"
        expanded_prompts = []
        batch_views = []
        video_idx = 0
        for sample_idx, prompt in enumerate(prompts_list):
            parts = re.split(media_pattern, prompt)
            sample_views = []
            image_idx = 0
            view_offset = 0
            for part_idx in range(1, len(parts), 2):
                if parts[part_idx] == self.image_token:
                    rows = image_data["rows"][sample_idx][image_idx]
                    cols = image_data["cols"][sample_idx][image_idx]
                    parts[part_idx] = self.build_image_prompt(rows, cols)
                    view_end = view_offset + rows * cols + 1
                    sample_views.extend(image_data["pixel_values"][sample_idx, view_offset:view_end])
                    view_offset = view_end
                    image_idx += 1
                else:
                    timestamps = video_data["timestamps"][video_idx]
                    duration = video_data["durations"][video_idx]
                    parts[part_idx] = self.build_video_prompt(timestamps, duration)
                    sample_views.extend(video_data["pixel_values"][video_idx, :len(timestamps)])
                    video_idx += 1
            expanded_prompts.append("".join(parts))
            batch_views.append(sample_views)

        # The checkpoint's chat template already inserts its special tokens.
        encoded = self.tokenizer(
            expanded_prompts, padding=True, return_tensors="pt", add_special_tokens=False
        )
        output = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}

        if any(batch_views):
            first_view = next(views[0] for views in batch_views if views)
            channels, height, width = first_view.shape
            batch_size = len(batch_views)
            max_num_views = max(len(views) for views in batch_views)
            pixel_values = first_view.new_zeros((batch_size, max_num_views, channels, height, width))
            pixel_attention_mask = torch.zeros(
                (batch_size, max_num_views, height, width),
                dtype=torch.bool,
                device=first_view.device,
            )
            for sample_idx, views in enumerate(batch_views):
                if views:
                    pixel_values[sample_idx, :len(views)] = torch.stack(views)
                    pixel_attention_mask[sample_idx, :len(views)] = True
            output["pixel_values"] = pixel_values
            output["pixel_attention_mask"] = pixel_attention_mask

        return output
