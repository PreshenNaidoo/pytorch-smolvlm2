import torch
from torchvision.transforms.v2 import functional as tvF

from image_processing import (
    MAX_IMAGE_SIZE,
    _get_output_size_rescale_to_max_len,
    _get_output_size_scale_below_upper_bound,
)


class SmolVLM2VideoProcessor:
    """Video processing for the 500M checkpoint. Videos are [frames, channels, height, width] tensors."""

    def __init__(self, fps: float = 1.0, max_frames: int = 64, frame_size: int = 512) -> None:
        # 500M preprocessor_config.json, under "video_sampling".
        # FPS means frames per second. self.fps is how many frames we aim to
        # keep per second of video. The checkpoint sets it to 1.
        # frame_size is video_size.longest_edge.
        self.fps = fps
        self.max_frames = max_frames
        self.frame_size = frame_size
        # Use bicubic for tensor resize on torchvision 0.26, which lacks Lanczos.
        self.interpolation = tvF.InterpolationMode.BICUBIC
        self.image_mean = torch.tensor((0.5, 0.5, 0.5), dtype=torch.float)
        self.image_std = torch.tensor((0.5, 0.5, 0.5), dtype=torch.float)
        self.rescale_factor = 1 / 255

    def sample_frames(self, total_frames: int, source_fps: float) -> torch.Tensor:
        # source_fps is the input video's frame rate. For example, a video
        # with 300 frames at 30 FPS lasts 10 seconds. With self.fps = 1,
        # keep 10 frames spread across that video.
        # Estimate duration in seconds as total_frames / source_fps.
        # Round duration * self.fps and clamp the sample count to 1..self.max_frames.
        # Sample evenly across frame indices 0 through total_frames - 1.
        # To match the reference, trim one second from each end when
        # duration - 2 > self.max_frames * self.fps. Clamp the bounds to the
        # video and use the full range if the trimmed bounds collapse.
        # Convert the evenly spaced positions to integer indices and remove
        # duplicates. Return a 1D LongTensor for indexing the input video.

        if total_frames < 1 or source_fps <= 0:
            raise ValueError("The video must have at least one frame and a positive source FPS.")

        duration = total_frames / source_fps
        sample_count = min(self.max_frames, max(1, round(duration * self.fps)))

        start_idx = 0
        end_idx = total_frames - 1
        if duration - 2 > self.max_frames * self.fps:
            trimmed_start = int(source_fps)
            trimmed_end = min(end_idx, int(total_frames - source_fps))
            if trimmed_start < trimmed_end:
                start_idx = trimmed_start
                end_idx = trimmed_end

        frame_indices = torch.linspace(start_idx, end_idx, steps=sample_count, dtype=torch.float64)
        return frame_indices.long().unique()
    

    def resize(self, video: torch.Tensor) -> torch.Tensor:
        # Input: [num_frames, 3, height, width]. Resize the whole frame tensor
        # so the longest side is self.frame_size, preserving the aspect ratio.
        # Then resize to [num_frames, 3, frame_size, frame_size].
        # Each sampled frame contributes one square image to the model.
        height, width = video.shape[-2:]
        height, width = _get_output_size_rescale_to_max_len(height, width, max_len=self.frame_size)
        height, width = _get_output_size_scale_below_upper_bound(height, width, max_len=MAX_IMAGE_SIZE)
        video = tvF.resize(video, (height, width), interpolation=self.interpolation)
        square_size = (self.frame_size, self.frame_size)
        return tvF.resize(video, square_size, interpolation=self.interpolation)
        

    def rescale_and_normalize(self, video: torch.Tensor) -> torch.Tensor:
        # Input: [num_frames, 3, height, width]
        # Convert pixel values from 0..255 to 0..1, then apply (value - mean) / std.
        video = video.float() * self.rescale_factor
        mean = self.image_mean[None, :, None, None].to(video)
        std = self.image_std[None, :, None, None].to(video)
        return (video - mean) / std

    def pad(
        self, video: torch.Tensor, max_num_frames: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The input frames are already frame_size x frame_size. Add zero frames
        # at the end until the video has max_num_frames frames.
        # Return the padded video and a Boolean [max_num_frames, frame_size,
        # frame_size] mask. Set every pixel in each real frame to True.
        # Leave the mask for each added frame entirely False.
        num_frames, channels, height, width = video.shape
        if max_num_frames < num_frames:
            raise ValueError("max_num_frames must be at least the number of input frames.")

        padded_video = torch.zeros(
            (max_num_frames, channels, height, width),
            dtype=video.dtype,
            device=video.device,
        )
        padded_video[:num_frames] = video

        mask = torch.zeros(
            (max_num_frames, height, width), dtype=torch.bool, device=video.device
        )
        mask[:num_frames] = True
        return padded_video, mask

    def preprocess(
        self, videos: list[torch.Tensor], source_fps: list[float]
    ) -> dict[str, torch.Tensor | list[list[float]] | list[float]]:
        # Each input video is [total_frames, 3, height, width] and has one
        # matching source_fps value. Select frames, resize, then normalize.
        # Find the largest sampled frame count in the batch. Pad along the
        # frame axis to that count, then stack the videos and masks.
        # pixel_values: [batch_size, max_num_frames, 3, frame_size, frame_size]
        # pixel_attention_mask: [batch_size, max_num_frames, frame_size, frame_size]
        # timestamps: one list per video, with index / source_fps for each
        # sampled frame in order.
        # durations: one value per input video, total_frames / source_fps.
        # The text processor uses timestamps and duration to build the prompt.
        if not videos or len(videos) != len(source_fps):
            raise ValueError("Provide at least one video and one source FPS per video.")

        processed_videos = []
        timestamps = []
        durations = []
        for video, fps in zip(videos, source_fps):
            total_frames = video.shape[0]
            frame_indices = self.sample_frames(total_frames, fps)
            sampled_video = video[frame_indices.to(video.device)]
            processed_videos.append(self.rescale_and_normalize(self.resize(sampled_video)))
            timestamps.append([index / fps for index in frame_indices.tolist()])
            durations.append(total_frames / fps)

        max_num_frames = max(video.shape[0] for video in processed_videos)
        padded_videos = []
        masks = []
        for video in processed_videos:
            padded_video, mask = self.pad(video, max_num_frames)
            padded_videos.append(padded_video)
            masks.append(mask)

        return {
            "pixel_values": torch.stack(padded_videos),
            "pixel_attention_mask": torch.stack(masks),
            "timestamps": timestamps,
            "durations": durations,
        }
