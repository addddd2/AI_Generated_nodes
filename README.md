# AI_Generated_nodes

- A collection of custom nodes for ComfyUI designed for advanced image processing and AI generation workflows.

## Available Nodes
- **ImageScaleToTotalPixelsRound64**: Upscales an image to a target total number of megapixels, rounding dimensions to the nearest multiple of 64.
- **ImageScaleTotalMegapixelsCropRound**: Upscales an image to a target number of megapixels, crops the image to match the target aspect ratio, and rounds to a specific multiplier (e.g., 32).
- **ImageBlendLighter**: Blends two images together using a blend factor.
- **ImageOffset**: Applies an offset to the image pixels.
- **RGBtoRYGCBM**: Converts an image from RGB color space to RYGCBM.
- **RYGCBMtoRGB**: Converts an image from RYGCBM color space back to RGB.
- **ExtractImageChannel**: Extracts a specific channel from an image.
- **MatchRYGCBMColors**: Matches colors between images in RYGCBM space.
- **TextCommaToWeighted**: Converts a comma-separated string of weights into a weighted list.
- **TextCommaToRandomWeighted**: Converts a comma-separated string of weights into a randomly weighted list.
- **RGBtoLAB**: Converts an image from RGB color space to LAB color space.
- **LABtoRGB**: Converts an image from LAB color space back to RGB.
- **ImageStitcher**: Stitches multiple images together.
- **ImageMirrorPad**: Adds a mirror-padded border to an image.
- **ImageCropBorders**: Crops the borders of an image.
- **ImageScaleToQwen**: Scales an image specifically for compatibility with the Qwen model.
- **RandomDecreasing01Sequence**: Generates a sequence of numbers starting from a value and decreasing towards 0.
- **LTXVLatentTrim**: Trims latents for LTXV models.
- **LTXVLatentConcat**: Concatenates latents for LTXV models.
- **PiDLatentTileSplit**: Splits latents into tiles for PiD (Parallel Image Diffusion) processing, calculating necessary overlaps.
- **PiDImagesTileMerge**: Merges tiled images back together using offset data from PiDLatentTileSplit.
- **LatentBatchToLatentList**: Converts a batch of latents into a list of latents.
- **LatentListToLatentBatch**: Converts a list of latents into a batch of latents.

## Features
- **Image Scaling & Cropping**: Nodes for precise scaling to specific megapixels with rounding and cropping.
- **Blending**: Specialized blending modes for image composition.
- **Tiled Processing (PiD)**: Advanced tiling and merging logic for handling high-resolution images and latents, including overlap calculation and JSON-based offset management.
- **VAE Handling**: Support for various VAE types including Qwen.

## Installation
Clone this repository and place it in your `custom_nodes` folder.

## Usage
Example workflows can be found in the `example_workflow` directory.

## Features
- **Image Scaling & Cropping**: Nodes for precise scaling to specific megapixels with rounding and cropping.
- **Blending**: Specialized blending modes for image composition.
- **Tiled Processing (PiD)**: Advanced tiling and merging logic for handling high-resolution images and latents, including overlap calculation and JSON-based offset management.
- **VAE Handling**: Support for various VAE types including Qwen.

## Installation
Clone this repository and place it in your `custom_nodes` folder.

## Usage
Example workflows can be found in the `example_workflow` directory.