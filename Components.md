# The model

At the core of the toolkit lies a deep neural net. It consists of encoder and decoder networks with hybrid attention.
Encoder consists of convolutional feature extractor with VGG-19-BN architecture. It is followed by 2 bi-directional Gated Recurrent Unit (GRU) layers for sequence modeling.

Feature extractor takes an input image and produces a number of feature maps. Column-wise concatenation turns those feature maps into a sequence of feature vectors, one per column. Finally, GRU layers encode those vectors to produce embeddings consumable by decoder network.

Attention network implements a local attention with attention smoothing and is used to compute a mask. The mask is used to compute a context vector as weighted sum over sequence of embeddings.

Decoder consists of a single one-directional GRU layer and linear layer. On each step, decoder computes a mask and context vector from embeddings, processes the context vector with another GRU layer. Finally, the output goes to the linear layer to compute unnormalised probabilities over a set of characters. Decoder stops after a fixed number of stops or as soon as a special "end-of-sequence" token is encountered.

Here are the default parameters of encoder:
```
hidden_size: 128 # number of units in both GRU layers
```

And here are the default parameters of decoder:
```
decoder_params:
  decoder_hidden_size: 128 # number of units in GRU layer
  filters: 10              # number of 1-d convolutional filters in the attention network
  kernel_size: 5           # kernel size of 1-d convolutional filters
```

Input size of the first encoder GRU layer is determined from height of images. The output size of decoder linear layer is determined from the size of character set (that is # of unique characters recognizable by the model).


# Synthetic Image Generator

It is an iterable object that creates synthetic handwriting images on the fly. It does so by randomly picking a text and drawing it using a randomly picked font. Font size as well as other properties are sampled uniformly from a specified range of values.

Here is default configuration of image generator:
```
data_generator_options:
  bg_range: [ 200, 255 ] # background intensities
  color_range: [ 0, 50 ] # foreground (writing color) intensities
  stroke_fill_range: [ 0, 50 ] # intensities for stroke fill color
  font_size_range: [ 50, 100 ] # font sizes in pixels
  rotation_range: [ 0, 0 ] # rotation angles measured in degrees
  spaces_range: [ 0, 2 ] # the number of narrow spaces between word letters
```
