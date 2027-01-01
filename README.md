# Handwritten Digit Recogniser — Neural Network from Scratch in C++

I developed a fully connected neural network from scratch in C++ capable of recognising handwritten digits, achieving a peak accuracy of **93% on the MNIST testing dataset**.

My primary motivation for this project was to understand how neural networks work from first principles, both mathematically and computationally. Rather than relying on existing machine learning frameworks, I wanted to understand how mathematical expressions could be translated into software capable of learning.

I implemented the mathematical operations, forward propagation, backpropagation, gradient descent and dataset processing myself.

## Technical Report

Alongside the implementation, I wrote a technical report documenting the mathematical foundations of the neural network, my software design decisions, experimental results and the limitations I encountered.

**[Read my Technical Report (PDF)](report/report.pdf)**

In this report, I cover:

- The anatomy of the MNIST binary dataset.
- Mathematical modelling of the neural network.
- Forward propagation.
- Backpropagation and parameter derivatives.
- Gradient descent.
- Software architecture and implementation decisions.
- Experimental outcomes and limitations.

## Features

- Neural network implemented from scratch in C++.
- Custom matrix and vector operations.
- Analytically derived backpropagation equations.
- Gradient descent optimisation.
- Mean squared error loss function.
- Binary MNIST dataset parsing.
- Dynamic training data augmentation.
- Model serialisation and deserialisation.
- Interactive digit drawing interface using Raylib.
- Intensity-based soft brush strokes.

## Neural Network Architecture

I designed the network as a fully connected neural network consisting of an input layer, a single hidden layer and an outer layer.

| Layer | Neurons | Activation function |
|---|---:|---|
| Input | 784 | None |
| Hidden | 10 | ReLU |
| Outer | 10 | Sigmoid |

```text
Input Layer       Hidden Layer       Outer Layer
784 neurons  -->  10 neurons    -->  10 neurons
                      ReLU             Sigmoid
```

Each input represents a normalised pixel intensity from a 28 × 28 grayscale image. Each outer-layer neuron corresponds to a digit between 0 and 9.

I determine the predicted digit by identifying the neuron with the highest activated value in the outer layer.

The network contains 7,960 trainable parameters.

## Mathematical Foundations

One of the most challenging and rewarding aspects of this project was understanding the mathematics behind backpropagation.

Before implementing the training algorithm, I worked through the mathematical formulation of the network, deriving the gradients of the loss function with respect to the weights and biases of each layer.

This required me to develop my understanding of:

- Linear algebra.
- Multivariable calculus.
- Matrix and vector calculus.
- Gradient descent.
- The multivariable chain rule.
- Hadamard and outer products.

Rather than simply using established backpropagation equations, I wanted to understand why certain mathematical operators emerged throughout the derivation and why their order of application mattered.

I documented the resulting mathematical formulations in my [technical report](report/report.pdf).

## Software Design

I chose C++ because I wanted greater control over how mathematical structures were represented and manipulated in memory.

I also enjoy building software from the ground up, as doing so exposes weaknesses in my understanding and forces me to reconsider assumptions I may have made about a particular problem.

### Mathematical Abstraction

I designed a common matrix structure to represent the mathematical components of the neural network.

Rather than creating separate representations for matrices and vectors, I represented vectors as single-column matrices. This simplified the implementation and allowed me to reuse mathematical operations across different components of the network.

I separated the mathematical functionality from the neural network itself, implementing reusable operations such as matrix multiplication, transposition, the Hadamard product and the outer product.

### Neural Network Representation

Much of my software architecture was inspired directly by the mathematical formulation of the network.

I created two structures representing the hidden and outer layers. Each structure contains the mathematical components necessary for its respective layer to function, including:

- Weights.
- Biases.
- Weighted sums.
- Activated values.
- Parameter gradients.

My intention was to maintain a clear correspondence between the mathematical equations I derived and the code responsible for computing them.

## Dataset and Training

I trained the neural network using the MNIST handwritten digit dataset.

| Dataset | Number of images |
|---|---:|
| Training | 60,000 |
| Testing | 10,000 |
| Image dimensions | 28 × 28 |
| Number of classes | 10 |

Rather than relying on an existing dataset-processing library, I implemented my own parser for the MNIST binary file format.

This required me to understand the structure of the image and label files, extract individual images from their byte streams and normalise their pixel intensities.

### Training Procedure

For each training sample, my implementation performs the following operations:

1. Extract and normalise the image.
2. Apply data augmentation.
3. Perform forward propagation.
4. Compute parameter gradients through backpropagation.
5. Update the weights and biases through gradient descent.

Following training, I evaluate the network against the 10,000 images in the MNIST testing dataset.

### Data Augmentation

I implemented data augmentation to improve the network's ability to recognise digits with variations in their positioning and orientation.

My augmentation module contains implementations of:

- Horizontal translation.
- Vertical translation.
- Rotation.

The current training loop dynamically selects horizontal and vertical translations.

I chose to perform these transformations during training rather than generate an expanded dataset beforehand. This allows the network to encounter different variations of existing training images without requiring additional dataset storage.

### Model Serialisation

I implemented binary model serialisation to avoid having to retrain the neural network whenever I wanted to use it.

Following training, the weights and biases of both layers are written to `model.bin`.

The drawing application reconstructs the trained network from this file and performs inference using the previously learned parameters.

## Experimental Results

The highest accuracy I recorded on the MNIST testing dataset was 93%.

However, when I developed an interactive drawing interface to evaluate the network on manually drawn digits, I noticed a considerable reduction in accuracy.

| Evaluation method | Recorded accuracy |
|---|---:|
| MNIST testing dataset | 93% |
| Manually drawn digits | 69% |

I evaluated the drawing interface by manually drawing each digit 20 times, producing a total of 200 samples.

| Digit | Correct predictions | Accuracy |
|---|---:|---:|
| 0 | 14/20 | 70% |
| 1 | 4/20 | 20% |
| 2 | 16/20 | 80% |
| 3 | 17/20 | 85% |
| 4 | 18/20 | 90% |
| 5 | 18/20 | 90% |
| 6 | 8/20 | 40% |
| 7 | 19/20 | 95% |
| 8 | 9/20 | 45% |
| 9 | 15/20 | 75% |
| **Overall** | **138/200** | **69%** |

I attributed part of this discrepancy to differences between the images produced by my drawing interface and those contained within the MNIST dataset.

Initially, my drawing interface produced strokes with uniform pixel intensities. After examining MNIST images, I noticed that handwritten digits contained considerably greater variation in their pixel intensities.

To address this, I implemented a soft brush stroke that applies progressively lower intensities to the pixels surrounding the centre of the brush.

This improved recognition accuracy, although considerable differences between the two input distributions remain.

## How to Use

I have included a trained model in the repository, so the drawing application can be used without training the network from scratch.

### 1. Dependencies

- C++ compiler supporting C++17 or later.
- Git.
- Raylib.
- pkg-config.

Raylib is used for the graphical drawing interface. No external machine learning libraries are required.

### 2. Install Dependencies

On Arch Linux:

```bash
sudo pacman -S git gcc raylib pkgconf
```

For other operating systems, refer to the official [Raylib installation documentation](https://github.com/raysan5/raylib/wiki).

### 3. Clone the Repository

```bash
git clone https://github.com/adimemedovski/Digit-Recogniser.git
cd Digit-Recogniser
```

### 4. Compile the Application

From the root directory of the repository, run:

```bash
g++ -std=c++17 -O2 -Iinclude \
    src/main.cpp \
    src/math.cpp \
    src/neuralNetwork.cpp \
    -o digitRecogniser \
    $(pkg-config --cflags --libs raylib)
```

### 5. Run the Application

```bash
./digitRecogniser
```

Ensure that `model.bin` is present in the current working directory before launching the application.

### 6. Controls

| Control | Action |
|---|---|
| Left mouse button | Draw a digit |
| Enter | Classify the digit and clear the canvas |
| Escape | Close the application |

Draw a digit between 0 and 9 and press Enter to classify it. The predicted digit will be displayed at the bottom of the window.

For better results, draw near the centre of the canvas and avoid drawing along its outer edges.

## Training the Model from Scratch

If you would like to train the neural network yourself rather than use my pretrained model, follow the instructions below.

### 1. Compile the Training Program

```bash
g++ -std=c++17 -O2 -Iinclude \
    src/training.cpp \
    src/math.cpp \
    src/neuralNetwork.cpp \
    src/databaseParser.cpp \
    src/augmentation.cpp \
    -o train
```

### 2. Verify the Dataset

Ensure that the following MNIST files are present in the `trainingData/` directory:

```text
trainingData/
├── train-images-idx3-ubyte
├── train-labels-idx1-ubyte
├── t10k-images.idx3-ubyte
└── t10k-labels.idx1-ubyte
```

### 3. Train the Neural Network

```bash
./train
```

The program will initialise the network, train its parameters and evaluate its accuracy against the MNIST testing dataset.

The average loss is displayed following each training epoch.

Once training is complete, the newly trained parameters will be saved to `model.bin`.

**Note:** Training will overwrite the existing model. Make a backup beforehand if you wish to preserve my pretrained parameters.

## Repository Structure

```text
Digit-Recogniser/
├── include/
│   ├── augmentation.hpp
│   ├── databaseParser.hpp
│   ├── math.hpp
│   └── neuralNetwork.hpp
│
├── src/
│   ├── augmentation.cpp
│   ├── databaseParser.cpp
│   ├── main.cpp
│   ├── math.cpp
│   ├── neuralNetwork.cpp
│   └── training.cpp
│
├── report/
│   ├── report.pdf
│   └── report.tex
│
├── trainingData/
├── test/
├── model.bin
├── compile_flags.txt
└── README.md
```

| Component | Responsibility |
|---|---|
| `math` | Mathematical structures and operations |
| `neuralNetwork` | Neural network architecture and propagation |
| `databaseParser` | Binary MNIST dataset parsing |
| `augmentation` | Image transformations |
| `training.cpp` | Model training, evaluation and serialisation |
| `main.cpp` | Interactive drawing interface and inference |
| `model.bin` | Trained network parameters |
| `report/` | Technical documentation |

## Limitations and Future Improvements

### Generalisation

Although I achieved relatively high accuracy on the MNIST testing dataset, the network's performance on manually drawn digits remains a limitation.

I believe that more sophisticated image preprocessing and stroke generation could help reduce the discrepancy between the images produced by my drawing interface and the MNIST dataset.

### Automatic Differentiation

One limitation of my implementation is that the derivatives used during backpropagation are hardcoded.

While deriving and implementing these derivatives manually was valuable for developing my mathematical understanding, this approach becomes increasingly restrictive as the complexity of the network increases.

In future projects, I intend to implement an automatic differentiation system that can compute these derivatives programmatically.

### Computational Performance

My implementation currently relies entirely on the CPU for training.

Training for 50 epochs took approximately 10 minutes in my reported experiments. I intend to explore GPU parallelisation, more efficient mathematical operations and improved memory utilisation in future implementations.

### Network Architecture

This project was deliberately restricted to a relatively simple neural network architecture.

I intend to explore more sophisticated architectures, particularly convolutional neural networks, to develop a deeper understanding of computer vision and spatial feature extraction.

## Conclusion

This project was particularly challenging for me because I had never previously implemented a neural network or worked extensively with the matrix calculus involved in its construction.

What I found most rewarding was seeing how mathematical expressions, which initially seemed entirely abstract, could be translated into a functioning program capable of learning and recognising real-world patterns.

Building this network from scratch exposed several weaknesses in my mathematical understanding and challenged me to develop a more precise understanding of both mathematics and software engineering.

My next objective is to develop a computer vision model capable of recognising facial expressions in real time through a webcam. Through this project, I intend to explore convolutional neural networks, automatic differentiation and GPU-accelerated computation.

## Author

**Adi Memedovski**

Bachelor of Computer Science — Artificial Intelligence Specialisation, Monash University.

[GitHub](https://github.com/adimemedovski) | [LinkedIn](https://www.linkedin.com/in/adi-memedovski-291811459/)
