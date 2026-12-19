# CNN Model Architecture

## Overview
The project uses a custom Convolutional Neural Network (CNN) called FaceEncoder to learn facial representations.

## Input
- Image size: 40 x 40 pixels
- Channels: 3 (RGB)
- Output embedding size: 128

## Convolutional Layers
The network starts with convolutional layers that extract basic facial features. These layers progressively learn more detailed patterns from the input images.

The architecture includes:
- Initial convolutional feature extraction.
- Max pooling to reduce spatial dimensions.
- Additional convolutional layers to learn deeper features.
- A MixedBlock with three parallel feature-processing branches.
- A final convolutional layer to combine the extracted features.

## MixedBlock
The MixedBlock contains three branches:

1. Local branch: uses a 1 x 1 convolution.
2. Context branch: uses 1 x 1 and 3 x 3 convolutions.
3. Smooth branch: applies average pooling followed by a 1 x 1 convolution.

The outputs of these branches are combined using concatenation.

## Embedding Layer
After feature extraction:
- The feature maps are flattened.
- Dropout is applied with a rate of 0.1.
- A linear layer produces a 128-dimensional representation.
- Batch normalization is applied.
- L2 normalization produces the final embedding.

## Image Preprocessing
The pixels function:
- Converts images into floating-point values.
- Changes the image layout from channels-last to channels-first.
- Scales pixel values.
- Standardizes each image independently.
- Uses a minimum standard deviation of 0.1 to avoid division by very small values.

## Purpose
The network converts each facial image into a normalized 128-dimensional embedding. These embeddings can be compared to measure facial similarity.

## Implementation
The original implementation is available in:

src/models/network.py

The model architecture and preprocessing code are preserved from the main project.
