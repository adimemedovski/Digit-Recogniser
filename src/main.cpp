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
        Neuron neuron = Neuron(i, image);
        hiddenLayer[i] = neuron;
    }

    /*
        We now have 10 neurons in our hidden layer, all receiving
        the input of the first image.


    */    
}
