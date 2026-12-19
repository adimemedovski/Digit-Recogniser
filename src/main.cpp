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

    for (int i = 0; i < 03 ;i)

    return loss;
}

int main(void) {
    ImageHeader imageHeader = ImageHeader();
    ImageInformation imageInformation = ImageInformation();

    /*
        Goal for today: We will feed one image into the neural network.
    */
    uint8_t *x1   = getNextImage();

    for (int i = 0; i < 30; i++) {
        
    }

    /*
        We will have 10 neurons.
    */
    NeuronHidden hiddenLayer[10];

    for (size_t i = 0; i < 10; i++) {
        NeuronHidden neuron = NeuronHidden(i, x1, 784);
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
    
    float w1[784 * 10] = {0}; // 10 rows and 784 columns.
    float b1[10] = {0};         // 10 columns.
    float z1[10] = {0};
    float a1[10] = {0};
    
    float w2[10 * 10]; // 10 rows and 10 columns.
    float b2[10] = {0};         // 10 columns.
    float z2[10] = {0};
    float a2[10] = {0};
    
    for (size_t row = 0; row < 10; row++) {
        for (size_t column = 0; column < 784; column++) {
            w1[row * 784 + column] =
                hiddenLayer[row].weights[column];
        }
    }

    for (size_t i = 0; i < 10; i++) {
        b1[i] = hiddenLayer[i].bias;
    }

    for (size_t row = 0; row < 10; row++) {
        for (size_t column = 0; column < 10; column++) {
            w2[row * 10 + column] =
                outerLayer[row].weights[column];            
        }
    }

    for (size_t i = 0; i < 10; i++) {
        b2[i] = outerLayer[i].bias;
    }

    for (size_t i = 0; i < 10; i++) {
        z1[i] = hiddenLayer[i].weightedSum;
        a1[i] = hiddenLayer[i].activatedSum;
    }

    for (size_t i = 0; i < 10; i++) {
        z2[i] = outerLayer[i].weightedSum;
        a2[i] = outerLayer[i].activatedSum;
    }

}
