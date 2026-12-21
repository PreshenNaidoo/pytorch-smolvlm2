import torch
import torch.nn.functional as F
import torchvision

from torchvision.transforms.v2 import functional as tvF
from PIL import Image
import math


MAX_IMAGE_SIZE = 4096

def _get_output_size_rescale_to_max_len(
    height: int, width: int, min_len: int | None = 1, max_len: int | None = None
) -> tuple[int, int]:
    """Return (height, width) for the first resize of the whole image.

    With no target, use the input's longest side. Clamp both output
    dimensions to min_len after rounding.
    """
    # Set the longer side to the target and use the original aspect ratio
    # to calculate the shorter side. Round the shorter side up if it is odd.
    max_len = max(height, width) if max_len is None else max_len
    aspect_ratio = width / height

    if width >= height:
        width = max_len
        height = int(width / aspect_ratio)
        if height % 2 != 0:
            height += 1
    elif height > width:
        height = max_len
        width = int(height * aspect_ratio)
        if width % 2 != 0:
            width += 1

    # Keep either side from falling below min_len after rounding.
    height = max(height, min_len)
    width = max(width, min_len)
    return height, width

def _get_output_size_scale_below_upper_bound(
    height: int, width: int, max_len: int | None = None
) -> tuple[int, int]:
    """Return (height, width) after capping the longest side at max_len.

    With no cap, keep the input dimensions.
    """
    # Shrink the image only if the longer side exceeds the cap. Scale the
    # shorter side by the same ratio to keep the image's proportions.
    max_len = max(height, width) if max_len is None else max_len

    aspect_ratio = width / height
    if width >= height and width > max_len:
        width = max_len
        height = int(width / aspect_ratio)
    elif height > width and height > max_len:
        height = max_len
        width = int(height * aspect_ratio)

    # A very narrow image can round down to zero pixels on its short side.
    height = max(height, 1)
    width = max(width, 1)
    return height, width

def _get_crop_aligned_size(
    height: int, width: int, max_image_size: int
) -> tuple[int, int]:
    # Round the longer side up to a multiple of max_image_size. Recalculate
    # the shorter side using the original aspect ratio, then round it up to
    # a multiple of max_image_size too. This lets square crops cover the image.
    aspect_ratio = width / height
    if width >= height:
        width = math.ceil(width / max_image_size) * max_image_size
        height = max(1, int(width / aspect_ratio))
        height = math.ceil(height / max_image_size) * max_image_size
    else:
        height = math.ceil(height / max_image_size) * max_image_size
        width = max(1, int(height * aspect_ratio))
        width = math.ceil(width / max_image_size) * max_image_size
    return height, width


class SmolVLM2ImageProcessor:
    """Image processing for the 500M checkpoint. Images are [channels, height, width] tensors."""

    def __init__(
        self, target_longest_edge: int = 2048, max_image_size: int = 512,
        resample: int = Image.Resampling.LANCZOS,
    ) -> None:
        # preprocessor_config.json: "size": {"longest_edge": 2048}.
        # First resize the whole image so its longest side is 2048 pixels.
        # For example, [3, 400, 700] becomes [3, 1170, 2048].
        self.target_longest_edge = target_longest_edge
        # preprocessor_config.json: "max_image_size": {"longest_edge": 512}.
        # Next, round both image dimensions to multiples of 512 and split the
        # result into 512 x 512 images for the vision encoder. Also resize the
        # whole image to 512 x 512 to give the encoder an overview.
        self.max_image_size = max_image_size
        # preprocessor_config.json stores Pillow's Lanczos filter as "resample": 1.
        resample = Image.Resampling(resample)
        self.interpolation = tvF.InterpolationMode[resample.name]
        # torchvision 0.26 uses bicubic as the hf Transformers fallback for Lanczos on tensors.
        if self.interpolation == tvF.InterpolationMode.LANCZOS:
            self.interpolation = tvF.InterpolationMode.BICUBIC
        # The checkpoint's image_mean and image_std apply to each RGB channel
        # after rescale_factor converts 0..255 pixel values to 0..1.
        self.image_mean = torch.tensor((0.5, 0.5, 0.5), dtype=torch.float)
        self.image_std = torch.tensor((0.5, 0.5, 0.5), dtype=torch.float)
        self.rescale_factor = 1 / 255

    def resize(self, image: torch.Tensor, target_size: int | tuple[int, int]) -> torch.Tensor:
        # Input and output are [channels, height, width].
        # An integer sets the target for the longest side. Compute the other
        # side from the aspect ratio, then apply the 4096 pixel cap.
        # A (height, width) tuple gives the exact output dimensions.
        if isinstance(target_size, int):
            height, width = image.shape[-2:]
            height, width = _get_output_size_rescale_to_max_len(height, width, max_len=target_size)
            height, width = _get_output_size_scale_below_upper_bound(height, width, max_len=MAX_IMAGE_SIZE)
            target_size = (height, width)
        
        return tvF.resize(image, target_size, interpolation=self.interpolation)
               

    def resize_for_vision_encoder(self, image: torch.Tensor) -> torch.Tensor:
        # Input:  [3, height, width], for example [3, 1170, 2048].
        # Output: [3, new_height, new_width], with both sides divisible by 512;
        # for this example, [3, 1536, 2048].
        # Resize both sides to multiples of max_image_size while keeping the aspect ratio
        # as close as possible. A large image can then be split into square crops.

        height, width = image.shape[-2:]
        new_size = _get_crop_aligned_size(height, width, self.max_image_size)
        return self.resize(image, new_size)

    def split_images(self, image: torch.Tensor) -> tuple[list[torch.Tensor], int, int]:
        # Split the resized image into nonoverlapping square crops of
        # side self.max_image_size. Return them left to right, top to bottom,
        # followed by a square view of the whole image for context.
        # The crops preserve local detail and let the vision encoder process
        # more of the image using the same input size for each crop.
        # For [3, 1536, 2048], return (images, 3, 4). The 3 is the number
        # of crop rows (1536 // 512), and the 4 is the number of crop
        # columns (2048 // 512). The list contains 12 crops and one
        # whole-image view, each shaped [3, 512, 512].
        # If the image already fits in one crop, return ([image], 0, 0).

        channels, height, width = image.shape
        if height <= self.max_image_size and width <= self.max_image_size:
            return [image], 0, 0

        num_patch_rows = height // self.max_image_size
        num_patch_cols = width // self.max_image_size
        patches = F.unfold(
            image.float().unsqueeze(0), 
            kernel_size=self.max_image_size, 
            stride=self.max_image_size
            ) # output is [1, 3 * 512 * 512, num_patches]
        patches = patches.squeeze(0).transpose(0,1).reshape(-1, channels, self.max_image_size, self.max_image_size)

        whole_image = self.resize(image, (self.max_image_size, self.max_image_size))

        images = list(patches.unbind(dim=0))
        images.append(whole_image)
        return images, num_patch_rows, num_patch_cols

    def rescale_and_normalize(self, image: torch.Tensor) -> torch.Tensor:
        # Convert [3, height, width] pixel values from 0..255 to floats.
        # Output: [3, height, width], with normalized floating-point values.
        # Convert pixel values from 0..255 to 0..1, then apply (value - mean) / std.
        # This puts the pixels on the scale expected by the vision encoder.
        # With mean and std both 0.5, black maps to -1 and white maps to 1.
        image = image.float() * self.rescale_factor
        mean = self.image_mean[:, None, None].to(image)
        std = self.image_std[:, None, None].to(image)
        return (image - mean) / std

    def pad(
        self, image: torch.Tensor, padded_size: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Pad [3, height, width] on the bottom and right to obtain
        # [3, padded_height, padded_width]. Return a Boolean mask of shape
        # [padded_height, padded_width] with True for original pixels.
        # The model uses this mask to skip patches that contain only padding.
        channels, height, width = image.shape
        full = torch.full(size=(channels, *padded_size), fill_value=0, device=image.device, dtype=image.dtype)
        full[:, :height, :width] = image

        mask = torch.zeros(padded_size, dtype=torch.bool, device=image.device)
        mask[:height, :width] = True
        return full, mask

    def preprocess(
        self, images: list[list[torch.Tensor]]
    ) -> dict[str, torch.Tensor | list[list[int]]]:
        # images: list[list[torch.Tensor]] means a list of samples, with a list
        # of images for each sample. A sample is one prompt and the images that
        # go with it.
        # A single prompt can refer to several separate images. For example,
        # you can provide two photos and ask, “What changed between these photos?”
        # For that one prompt, the image processor receives [[image_a, image_b]].
        # The outer list contains one sample, and the inner list contains its two
        # images in the order they appear in the prompt.
        #
        # For each original [3, height, width] image:
        # 1. Resize its longest side to self.target_longest_edge.
        # 2. Resize both sides to multiples of self.max_image_size.
        # 3. Split into square crops and append the resized whole-image view.
        #    If the image fits in one square, keep it as a single image.
        # 4. Normalize each returned image after rescaling its pixels to 0..1.
        #    Add those images to the sample's list. Save one row count and one
        #    column count per original image for the text processor.
        #
        # Once all samples are processed, max_num_images is the length of the
        # longest processed image list. Each processed image is already
        # image_size x image_size. Add empty slots to shorter lists when
        # building the batch tensors.
        # pixel_values: [batch_size, max_num_images, 3, image_size, image_size]
        # pixel_attention_mask: [batch_size, max_num_images, image_size, image_size]
        # The mask is True for every pixel in a real image and False in empty slots.

        processed_samples=[]
        rows = []
        cols = []

        for sample_images in images:            
            processed_images=[]
            sample_rows = []
            sample_cols = []
            for image in sample_images:
                resized_image = self.resize(image, target_size=self.target_longest_edge)
                resized_image = self.resize_for_vision_encoder(resized_image)
                crops, num_patch_rows, num_patch_cols = self.split_images(resized_image)
                for patch in crops:
                    scaled_patch = self.rescale_and_normalize(patch)
                    processed_images.append(scaled_patch)  

                # Save one pair of counts per original image for the text processor.
                sample_rows.append(num_patch_rows)
                sample_cols.append(num_patch_cols)
                
            processed_samples.append(processed_images)
            rows.append(sample_rows)
            cols.append(sample_cols)

        batch_size = len(processed_samples)
        max_num_images = max((len(sample) for sample in processed_samples), default=0)
        image_size = self.max_image_size
        device = next((sample[0].device for sample in processed_samples if sample), None)

        pixel_values = torch.zeros(
            (batch_size, max_num_images, 3, image_size, image_size),
            dtype=torch.float32,
            device=device,
        )
        pixel_attention_mask = torch.zeros(
            (batch_size, max_num_images, image_size, image_size),
            dtype=torch.bool,
            device=device,
        )

        for sample_idx, sample in enumerate(processed_samples):
            for image_idx, image in enumerate(sample):
                pixel_values[sample_idx, image_idx] = image
                pixel_attention_mask[sample_idx, image_idx, :, :] = True

        return {
            "pixel_values": pixel_values,
            "pixel_attention_mask": pixel_attention_mask,
            "rows": rows,
            "cols": cols,
        }
        

    def get_number_of_image_patches(self, height: int, width: int) -> tuple[int, int, int]:
        # Use the original image dimensions, for example (400, 700).
        # Calculate the crop layout from the dimensions alone so the text
        # processor can prepare image placeholders without resizing pixels.
        # Return (0, 0, 0) if no splitting is needed. Otherwise return
        # (rows * cols + 1, rows, cols). The extra entry is the whole-image view.
        height, width = _get_output_size_rescale_to_max_len(
            height, width, max_len=self.target_longest_edge
        )
        height, width = _get_output_size_scale_below_upper_bound(
            height, width, max_len=MAX_IMAGE_SIZE
        )
        new_height, new_width = _get_crop_aligned_size(height, width, self.max_image_size)
        if new_height <= self.max_image_size and new_width <= self.max_image_size:
            return 0, 0, 0

        num_patch_rows = new_height // self.max_image_size
        num_patch_cols = new_width // self.max_image_size
        return num_patch_rows * num_patch_cols + 1, num_patch_rows, num_patch_cols
        
