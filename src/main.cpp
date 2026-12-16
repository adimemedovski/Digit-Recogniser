#include "databaseParser.hpp"
#include "NeuralNetwork.hpp"

/*
    The Neural Network Architecture:
        - We will have one hidden layer with 10 neurons, each
        of which will be receiving 784 inputs of intensities.
*/


int main(void) {
    ImageHeader imageHeader = ImageHeader();

    /*
        Goal for today: We will feed one image into the neural network.
    */
    uint8_t *image   = getNextImage();

    /*
        We will have 10 neurons.
    */


    Neuron hiddenLayer[10];

    for (size_t i = 0; i < 10; i++) {
        Neuron neuron = Neuron(i, image, true);
        hiddenLayer[i] = neuron;
    }

    /*
        Our outer layer will also have 10 neurons.
    */    

    Neuron outerLayer[10];

    for (size_t i = 0; i < 10; i++) {
        Neuron neuron = Neuron(i, image, false);
        hiddenLayer[i] = neuron;    
}

