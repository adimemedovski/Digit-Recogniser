#include "databaseParser.hpp"
#include "neuralNetwork.hpp"
#include "math.hpp"

/*
    The Neural Network Architecture:
        - We will have one hidden layer with 10 neurons, each
        of which will be receiving 784 inputs of intensities.
*/

float LossMSE(size_t correctDigit, float* predictions) {
    size_t expectedOutput[10] = {0};
    expectedOutput[correctDigit] = 1;
  
  
    float loss = 0;

    for (size_t i = 0; i < 10; i++) {
        loss += std::pow(expectedOutput[i] - predictions[i], 2);
    }

    for (int i = 0; i < 03 ;i)

    return loss;
}

int main(void) {
    ImageHeader imageHeader = ImageHeader();
    ImageInformation imageInformation = ImageInformation();

    uint8_t *x1   = getNextImage();

    /*
        We will have 10 neurons.
    */

    /*
        Our outer layer will also have 10 neurons.
    */    
    float outerLayerInput[10];
    for (size_t i = 0; i < 10; i++) {
        outerLayerInput[i] = hiddenLayer[i].activatedSum;
    }

    NeuronOuter outerLayer[10];

    for (size_t i = 0; i < 10; i++) {
        for (size_t j = 0; j < 10; j++) {
            NeuronOuter neuron = NeuronOuter(i, outerLayerInput, 10);
            outerLayer[i] = neuron;    
        }
    }

    float predictions[10];

    /*
        Now we have our first prediction vector.
    */
    for (size_t i = 0; i < 10; i++) {
        predictions[i] = outerLayer[i].activatedSum;
    }

    float loss = LossMSE(4, predictions);

    /*
        Now we begin back propagation.
    */

    Matrix w1 = Matrix(10, 784);
    Vector b1 = Vector(10);    
    Vector z1 = Vector(10);
    Vector a1 = Vector(10);
    
    Matrix w2 = Matrix(10, 10);
    Vector b2 = Vector(10);
    Vector z2 = Vector(10);
    Vector a2 = Vector(10);
    
    for (size_t row = 0; row < 10; row++) {
        for (size_t column = 0; column < 784; column++) {
            w1.matrix[row * 784 + column] =
                hiddenLayer[row].weights[column];
            
        }
    }

    for (size_t i = 0; i < 10; i++) {
        b1.elements[i] = hiddenLayer[i].bias;
    }

    for (size_t row = 0; row < 10; row++) {
        for (size_t column = 0; column < 10; column++) {
            w2.matrix[row * 10 + column] =
                outerLayer[row].weights[column];            
        }
    }

    for (size_t i = 0; i < 10; i++) {
        b2.elements[i] = outerLayer[i].bias;
    }

    for (size_t i = 0; i < 10; i++) {
        z1.elements[i] = hiddenLayer[i].weightedSum;
        a1.elements[i] = hiddenLayer[i].activatedSum;
    }

    for (size_t i = 0; i < 10; i++) {
        z2.elements[i] = outerLayer[i].weightedSum;
        a2.elements[i] = outerLayer[i].activatedSum;
    }

    /*
        This is the training loop.
    */

    NeuronHidden* hiddenLayer = feedImageToHiddenLayer(x1);
    Vector A1

    while (!noImagesLeft()) {
        uint8_t* x1 = getNextImage();

        NeuronHidden* hiddenLayer
       


    }

}
