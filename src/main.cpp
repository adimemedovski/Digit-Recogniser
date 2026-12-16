#include "databaseParser.hpp"
#include "NeuralNetwork.hpp"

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

    return loss;
}

int main(void) {
    ImageHeader imageHeader = ImageHeader();
    ImageInformation imageInformation = ImageInformation();

    /*
        Goal for today: We will feed one image into the neural network.
    */
    uint8_t *image   = getNextImage();

    /*
        We will have 10 neurons.
    */


    NeuronHidden hiddenLayer[10];

    for (size_t i = 0; i < 10; i++) {
        NeuronHidden neuron = NeuronHidden(i, image, 784);
        hiddenLayer[i] = neuron;
    }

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
    
    float weightMatrixHiddenLayer[784 * 10] = {0}; // 10 rows and 784 columns.
    for (size_t row = 0; row < 10; row++) {
        for (size_t column = 0; column < 784; column++) {
            weightMatrixHiddenLayer[row * 784 + column] =
                hiddenLayer[row].weights[column];
        }
    }

    float biasMatrixHiddenLayer[10] = {0};         // 10 columns.
    for (size_t i = 0; i < 10; i++) {
        biasMatrixHiddenLayer[i] = hiddenLayer[i].bias;
    }

    float weightMatrixOuterLayer[10 * 10]; // 10 rows and 10 columns.
    for (size_t row = 0; row < 10; row++) {
        for (size_t column = 0; column < 10; column++) {
            weightMatrixOuterLayer[row * 10 + column] =
                outerLayer[row].weights[column];            
        }
    }

    float biasMatrixOuterLayer[10] = {0};         // 10 columns.
    for (size_t i = 0; i < 10; i++) {
        biasMatrixOuterLayer[i] = outerLayer[i].bias;
    }

    
}

