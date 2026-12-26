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

    double* x1 = getNextImage();

    HiddenLayer hiddenLayer = HiddenLayer(x1);
    OuterLayer  outerLayer  = OuterLayer(hiddenLayer);

    Matrix prediction = Matrix(10, 1);
    prediction.matrix[imageInformation.digits[0] - 1] = 1;   

    outerLayer.backPropagation(prediction, hiddenLayer.activatedValues);
    hiddenLayer.backPropagation(prediction, outerLayer.weights, outerLayer.activatedValues, outerLayer.weightedSums, outerLayer.dldb2);

    for (size_t i = 0; i < hiddenLayer.dldw1.size; i++) {
      if (hiddenLayer.dldw1.matrix[i] != 0) {
        std::cout << "Hidden Layer dldw1: " << hiddenLayer.dldw1.matrix[i]
                  << std::endl;
      }
    }

    for (size_t i = 0; i < hiddenLayer.bias.size; i++) {
      if (hiddenLayer.bias.matrix[i] != 0) {
        std::cout << "Hidden Layer dldb1: " << hiddenLayer.dldb1.matrix[i]
                  << std::endl;
      }
    }

    for (size_t i = 0; i < outerLayer.weights.size; i++) {
      if (outerLayer.dldw2.matrix[i] != 0) {
        std::cout << "Outer Layer dldw2: " << outerLayer.dldw2.matrix[i]
                  << std::endl;
      }
    }

    for (size_t i = 0; i < outerLayer.bias.size; i++) {
      if (outerLayer.bias.matrix[i] != 0) {
        std::cout << "Outer Layer dldb2: " << outerLayer.dldb2.matrix[i]
                  << std::endl;
      }
    }

    /*
        This will be the training loop.
    */
    //while (!noImagesLeft()) {
      //  float* x1 = getNextImage();

        
        
    //l}
}
