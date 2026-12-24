#include "databaseParser.hpp"
#include "neuralNetwork.hpp"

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

    uint8_t *x1 = getNextImage();

    HiddenLayer hiddenLayer = HiddenLayer(x1);

    for (size_t i = 0; i < hiddenLayer.weights.size; i++) {
        std::cout << "Hidden Layer weights: " << hiddenLayer.weights.matrix[i] << std::endl;
    }

    for (size_t i = 0; i < hiddenLayer.bias.size; i++) {
        std::cout << "Hidden Layer bias: " << hiddenLayer.weights.matrix[i] << std::endl;
    }

    OuterLayer outerLayer = OuterLayer(hiddenLayer);

    for (size_t i = 0; i < outerLayer.weights.size; i++) {
        std::cout << "Outer Layer weights: " << outerLayer.weights.matrix[i] << std::endl;
    }

    for (size_t i = 0; i < outerLayer.bias.size; i++) {
        std::cout << "Outer Layer bias: " << outerLayer.weights.matrix[i] << std::endl;
    }

    
}
