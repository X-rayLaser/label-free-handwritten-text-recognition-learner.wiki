## The model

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


## Synthetic Image Generator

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

## Text samplers

Samplers are callable objects that randomly produce a string of text on each call. Synthetic image generator uses sampler to sample a text used to generate an image.

All sampler classes are defined in lafhterlearn.word_samplers module.

To configure the sampler class, use the option named "word_sampler" which sets fully-qualified path to the sampler class in the lafhterlearn toolkit. Additionally, you need to set the option named "sampler_data_file" specifying the path to a data file that the sampler needs to operate. Finally, you can pass optional key-word arguments to a chosen sampler class using the option named "sampler_kwargs". Its value should a be a key-value mapping.

Each sampler expects its data file to be in a specific format. It also may take different set of optional key-word arguments.

These are the default options configuring the sampler:
```
word_sampler: lafhterlearn.word_samplers.FrequencyBasedSampler
sampler_data_file: word_distribution.csv
```

#### UniformSampler

With this sampler, words are taken from a uniform distribution over all dictionary words so 
that every word will appear with equal probability.

It requires plain text file listing words, one word per line.

Configuration example:
```
word_sampler: lafhterlearn.word_samplers.UniformSampler
sampler_data_file: words.txt
```

UniformSampler has no optional arguments.

#### FrequencyBasedSampler

As its name suggests, it samples words according to their probabilities/frequencies. Words with higher probability will appear more frequently.

The sampler requires a CSV file in which each line contains a word and its probability separated by a comma.

Toolkit has a command "word_distr" that automatically builds a word distribution from text corpora. The command expects a path to a directory containing plain text files. For instance, if you have a folder "corpora" in a current working directory, you can run the command to build a probability distribution over words and save it in the file "word_distribution.csv":
```
lafhterlearn word_distr word_distribution.csv --corpora-dir corpora --with-freq
```

FrequencyBasedSampler class has only one key-word argument called "sampling_batch_size". For efficiency purposes, the sampler generates a bunch of random values in a single bulk operation and puts them in a buffer. In consecutive calls, it retrieves them from the buffer until it becomes empty. The parameter defines how many values will be generated in one bulk operation.

Configuration example:
```
word_sampler: lafhterlearn.word_samplers.FrequencyBasedSampler
sampler_data_file: word_distribution.csv
sampler_kwargs:
  sampling_batch_size: 1024
```

#### NgramBasedSampler

This sampler generates text strings consisting of specified number of words or punctuation marks. It does so by using a n-gram language model trained on large text corpus. You should use this sampler if you wish to train a neural network to recognize entire handwritten lines rather than individual words.

The sampler requires an n-gram model file in HD5 format containing word probability distributions conditioned on prefixes/contexts. In order to build n-gram model, you can use a command "learn_ngrams". For example, the following command will create a trigram model from text corpora in the "corpora" folder and save it as "ngram_model.h5":
```
lafhterlearn learn_ngrams ngram_model.h5 corpora --n 3
```

NgramBasedSampler takes one optional key-word argument: num_words. It specifies the number of words/tokens each generated string will have.
Configuration example:
```
word_sampler: lafhterlearn.word_samplers.NgramBasedSampler
sampler_data_file: ngram_model.h5
sampler_kwargs:
  num_words: 10
```

## Tokenizer

Tokenizer is a class that implements two basic operations: encoding a character by converting it to integer, decoding integer back into a character. Internally, the tokenizer uses a character set to perform these operations. It has a few special tokens such as start of text token, end of text token, unknown character token.

You can define the charset with "charset" option. By default, the following charset is used:
```
charset:
  abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ
```

## Data augmentation

This component encapsulates augmentation using different transformations on images such as rotation, blurring, gaussian noise and others. The augmentation happens only during the pre-training phase by default. However, it can also be applied during fine-tuning phase.
Here is the default configuration
```
weak_augment_options:
  p_augment: 0.4                     # probability of applying any augmentation to an image
  target_height: 64                  # target height of an image after augmentation (e. g. rotation might make image taller)
  fill: 255                          # background color intensity to fill padded region of image
  rotation_degrees_range: [ -5, 5 ]  # uniform distribution of rotation angle defined on the range from -5 to 5 degrees
  blur_size: 3                       # Gaussian blur radius in pixels
  blur_sigma: [ 1, 1 ]               # Gaussian blur standard deviation
  noise_sigma: 10                    # Gaussian noise magnitude (standard deviation)
  should_fit_height: False           # when set, after rotation images will be resized to target_height whilst keeping the aspect ratio
```

## Loss Function

The toolkit uses a masked cross entropy loss with label smoothing. It is computed by first calculating element-wise cross entropy for every step of target and prediction sequences. Then, a boolean mask is applied to filter out values corresponding to padded regions of sequences. The final score is achieved by reducing those remaining entropy values by taking their sum or by averaging.

Internally, the loss function prepares its inputs by using LossTargetTransform class. That class instance converts all transcripts into token sequences, pads them and creates a mask which is which stores the original (unpadded) length of each token sequence.

The default configuration for the loss function looks as follows:
```
loss_conf:
  class: lafhterlearn.loss_functions.MaskedCrossEntropy                      # fully-qualified path to the loss function class
  kwargs: { reduction: sum, label_smoothing: 0.6 }                           # reduction operation and label smoothing passed as key-word args
  transform:                                                                 # configures transform function on loss inputs
    class: lafhterlearn.loss_functions.LossTargetTransform                     # fully-qualified path to the transform class
    kwargs: { charset: abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ }  # charset passed to transform function as key-word argument
```

## Optimizers

Encoder and decoder nets can be set up to use different optimizers. Each optimizer is some optimizer class in PyTorch.

These are the default optimizer configs:
```
optimizer_conf: &optimizer_conf
  class: torch.optim.Adam
  kwargs: { lr: 0.0001 }

encoder_optimizer: *optimizer_conf
decoder_optimizer: *optimizer_conf
```

## Metrics

To evaluate accuracy of the model, 2 metrics are used: Character Error Rate (CER) and Word Error Rate (WER). Both of them are implemented using torchmetrics package. Metrics are computed on 3 different sets of data: training, validation and test.

Training data consists of generated on the fly synthetic data containing random (image, transcript) pairs. Training data varies between epochs.

Validation data also consists of synthetic data. However, validation all examples are generated just once at the beginning of command launch. Thus, validation examples remain unchanged between epochs.

Test data represents real handwriting dataset consisting of real images handwriting images and transcripts. By default, it should be stored in tuning_data/labeled directory. However, test data is not necessary. If test data is not present in expected path, no validation on test data will be done.

You can specify which metrics to run on each part data split as well as their displayed names.
Here is the default configuration that sets up metrics to be evaluated on training, validation and test data:
```
training_metrics:
  loss: *loss_conf # masked cross entropy
  CER: *cer_conf   # Character Error Rate (CER)
  #WER: *wer_conf  # Word Error Rate (WER)

validation_metrics:
  val loss: *loss_conf
  val CER: *cer_conf
  #val WER: *wer_conf

test_metrics:
    test loss: *loss_conf
    test CER: *cer_conf
    #test WER: *wer_conf
```
By default, WER metrics will not be computed. You can uncomment corresponding lines if you wish to include them. You can also rename metrics. Special syntax using text prefixed with star (*) links previously defined metrics (in this case for loss, CER and WER). Here is their definitions:
```
loss_conf: &loss_conf
  class: lafhterlearn.loss_functions.MaskedCrossEntropy
  kwargs: { reduction: sum, label_smoothing: 0.6 }
  transform:
    class: lafhterlearn.loss_functions.LossTargetTransform
    kwargs: { charset: *charset }

# Define Character Error Rate (CER) metric
cer_conf: &cer_conf
  class: torchmetrics.CharErrorRate
  transform:
    class: lafhterlearn.decoding.DecodeBatchTransform
    kwargs: { charset: *charset }

# Define Word Error Rate (CER) metric
wer_conf: &wer_conf
  class: torchmetrics.WordErrorRate
  transform:
    class: lafhterlearn.decoding.DecodeBatchTransform
    kwargs: { charset: *charset }
```
DecodeBatchTransform is a callable that converts tensor of predictions into a list of transcripts. The toolkit uses this callable to prepare predictions tensor before sending it to metrics function.

The setting "close_loop_mode" specifies whether to run inference in close loop mode when calculating test metrics. It's value should be a dictionary that maps the name of the test metric to a boolean. When a given metric name associates with True, this metric will be computed in close loop mode. That means that decoder RNN will not have access to the right transcript. When a metric name associates with False, on each step decoder will be fed most likely token predicted by it on previous step.

Here is the default configuration for the setting:
```
close_loop_mode:
    test loss: False
    test CER: True
    #test WER: True
```

## Additional settings

### Image height

Set target height of all images using "image_height" setting. Depending on another parameter, all images be resized to that height whilst keeping their aspect ratio, or padded to that height. This setting is required. The default value is this:
```
image_height: 64
```

### Maximum width

Set maximum width of all images using "max_image_width" setting. This defines how images will be padded horizontally in order to form a batch. 
When set, images will be right padded using white background to be of max_image_width width.
Otherwise, (if it's value is set to null), all images within a given batch will be right-padded to have the width of the image with the largest width in that batch.

Default value of the setting:
```
max_image_width: null
```

### Image resizing

Specify which strategy to use to get all images in the batch to have the same height. "resize_images" is the right setting for that. When it is set to True, every image will be resized to the right height whilst keeping their aspect ratio. When it is set to False, there are 2 cases:
- if an image is taller than specified target height, it will be resized to the height (again, whilst preserving the aspect ratio of the image)
- otherwise, the image will be padded from the bottom using white background

Default value of the setting:
```
resize_images: False
```

### Device

You can specify which device to use to run training, evaluation and inference commands. The same device will be used for all commands.
To do that, use "device" setting. It's value must be a valid string passed to torch.device with 1 exception. Additional value "auto" instructs the toolkit to automatically choose GPU (cuda) device when it is available. Otherwise, it will choose CPU device.

Default value of the setting:
```
device: auto
``` 

### Fonts directory

By default, the toolkit looks for fonts (relative to the current working directory) in "fonts" folder. If you store fonts in a different location, you can specify it by setting "fonts_dir" setting.

Default value of the setting:
```
fonts_dir: fonts
```

### Training set size

Setting "training_set_size" defines the number of synthetic examples to generate (and train the network on) per epoch. It is important to remember that examples shown in previous epoch will not be reused in a consecutive ones. Each epoch will work with different synthetic training examples generated on the fly. In fact, the model will not see any image more than once. Thus, epochs are used here only for convenience to help track model performance and save checkpoints.

Default value of the setting:
```
training_set_size: 50000
```

### Validation set size

Setting "validation_set_size" defines the number of synthetic examples to use to compute metrics. Validation examples generated for previous epoch will be reused in consecutive ones.

Default value of the setting:
```
validation_set_size: 2500
```

### Batch size

Setting "batch_size" controls the batch size used for training and validation.

Default value of the setting:
```
batch_size: 32
```

### Session location

Session is the directory containing all the information about the training session such as model architecture parameters, checkpoints, training configuration, history, etc.
By default, session will be created and saved in "session" directory (relative to the current working directory when executing make_session command). You can change the session location with "session_dir" setting.

Default value of the setting:
```
session_dir: session
```

### Number of evaluation steps

You can specify number of steps/batches required to compute training, validation and test metrics using the "evaluation_steps" setting.
The value of the setting should be a dictionary associating fraction of steps with each data split part.

Default value of the setting:
```
evaluation_steps:
  training_set: 0.1
  validation_set: 1.0
  test_set: 0.5
```

That means, by default, to compute metrics, the toolkit will only use 10 % of training examples, all validation examples and half of all test examples (with real images).

### Number of epochs for pretraining phase
"epochs" setting defines the number of epochs for the first phase (training the model on synthetic images)

Default value of the setting:
```
epochs: 50
```

### Number of epochs for self-training

"tuning_epochs" setting defines the number of epochs for the second phase (synthetic-to-real adaptation)

Default value of the setting:
```
tuning_epochs: 50
```

### Real images location

Setting "tuning_data_dir" defines the path to the real image directory. The directory must contain at least one sub directory named "unlabeled" containing real handwriting images.

Default value of the setting:
```
tuning_data_dir: tuning_data
```

### Confidence threshold

Setting "confidence_threshold" defines a confidence threshold used in the second phase when the model is trained on images it labels by itself. It's value must be between 0 and 0.6.

Default value of the setting:
```
confidence_threshold: 0.4
```

### Tuning factory

Setting "tuning_trainer_factory" defines which trainer class to use during the second phase. If the value is not "simple_trainer", self-training procedure will involve consistency regularization.

Default value of the setting:
```
tuning_trainer_factory: simple_trainer
```