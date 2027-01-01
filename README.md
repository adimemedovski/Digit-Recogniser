


# Handwritten Digit Recogniser — Neural Network from Scratch in C++

I built a neural network from scratch in C++ to recognise handwritten digits, achieving a peak accuracy of **93% on the MNIST test dataset**, without using any external machine learning libraries.

My motivation for this project was to understand how neural networks work from the ground up. I particularly enjoyed deriving the mathematics behind backpropagation and seeing those mathematical expressions come to life through their implementation in C++.

## Technical Report

I wrote a report covering the mathematical modelling of the network, my software design decisions, experimental results and limitations.

**[Read my technical report (PDF)](report/report.pdf)**

## Network Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 784 | — |
| Hidden | 10 | ReLU |
| Output | 10 | Sigmoid |

The network consists of 7,960 trainable parameters and uses mean squared error as its loss function.

## Demonstration

A short demonstration of the trained neural network
recognising manually drawn digits in real time.


https://github.com/user-attachments/assets/8efa73a2-1e8d-4a7c-8c2b-c201c28ace14


## Implementation

- Custom matrix and vector operations.
- Forward propagation and backpropagation.
- Gradient descent.
- Binary MNIST dataset parsing.
- Dynamic data augmentation.
- Model serialisation and deserialisation.
- Interactive digit drawing interface using Raylib.

I designed much of the software around the mathematical formulation of the network, representing vectors as single-column matrices and implementing reusable mathematical operations.

## Results

| Evaluation | Accuracy |
|---|---:|
| MNIST test dataset (10,000 images) | 93% (peak) |
| Manually drawn digits (200 samples) | 69% |

One of the more interesting challenges I encountered was the significant drop in accuracy when testing the network on manually drawn digits.

I improved recognition by introducing soft brush strokes to better resemble the varying pixel intensities found in MNIST images, although there is still considerable room for improvement.

## How to Use

I have included a pretrained model (`model.bin`), so you do not need to train the network yourself to use the drawing application.

### 1. Install Dependencies

You will need a C++ compiler, Git, Raylib and pkg-config.

On Arch Linux:

```bash
sudo pacman -S git gcc raylib pkgconf
```

For other operating systems, refer to the [Raylib installation documentation](https://github.com/raysan5/raylib/wiki).

### 2. Clone the Repository

```bash
git clone https://github.com/adimemedovski/Digit-Recogniser.git
cd Digit-Recogniser
```

### 3. Compile

```bash
g++ -std=c++17 -O2 -Iinclude \
    src/main.cpp src/math.cpp src/neuralNetwork.cpp \
    -o digitRecogniser \
    $(pkg-config --cflags --libs raylib)
```

### 4. Run

```bash
./digitRecogniser
```

Make sure you run the application from the repository's root directory so that it can locate `model.bin`.

### Controls

| Control | Action |
|---|---|
| Left mouse button | Draw |
| Enter | Recognise digit and clear canvas |
| Escape | Exit |

Draw a digit near the centre of the canvas and press Enter to classify it. Avoid drawing along the outer edges.

## Training the Network

If you would like to train the network from scratch, compile the training program:

```bash
g++ -std=c++17 -O2 -Iinclude \
    src/training.cpp src/math.cpp src/neuralNetwork.cpp \
    src/databaseParser.cpp src/augmentation.cpp \
    -o train
```

Ensure the MNIST dataset files are present in `trainingData/`, then run:

```bash
./train
```

The program will display the average loss after each epoch and report its accuracy upon completion.

**Note:** Training will overwrite the existing `model.bin`.

## Repository Structure

```text
├── include/       # Headers and data structures
├── src/           # Implementation
├── trainingData/  # MNIST dataset
├── test/          # Testing
├── report/        # Technical report
├── model.bin      # Trained model
└── README.md
```

## Future Improvements

- Improve generalisation to manually drawn digits.
- Implement automatic differentiation.
- Introduce GPU-accelerated training.
- Explore convolutional neural network architectures.

## Final Thoughts

This was my first experience implementing a neural network and working extensively with matrix calculus. Building everything from scratch exposed gaps in my understanding that I otherwise might not have discovered.

Seeing a machine learn to recognise digits through mathematical operations that I had derived and implemented myself was easily the most rewarding part of this project.

For my next project, I intend to build a neural network capable of recognising facial expressions in real time.

## AI Acknowledgement

I place a great deal of importance on writing my own software and developing a genuine understanding of the problems I work on. The codebase, mathematical derivations and technical report were written by me, rather than generated by AI.

I primarily used ChatGPT as I would a textbook or supplementary learning resource. This included learning matrix calculus, revisiting mathematical concepts such as matrix differentiation, and discovering useful debugging tools such as AddressSanitizer.

I deliberately avoided using AI to generate software, as I believe that independently working through implementation problems, making mistakes and understanding their causes is fundamental to becoming a better software engineer. The purpose of this project was not simply to produce a functioning neural network, but to develop the knowledge and ability required to build one myself.

---

**Adi Memedovski**

Computer Science (Artificial Intelligence) — Monash University

[GitHub](https://github.com/adimemedovski) | [LinkedIn](https://www.linkedin.com/in/adi-memedovski-291811459/)
