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
    OuterLayer  outerLayer  = OuterLayer(hiddenLayer);

    /*
        This will be the training loop.
    */
    while (!noImagesLeft()) {
        uint8_t *x1 = getNextImage();

        
        
    }
}
