#include "databaseParser.hpp"
#include "neuralNetwork.hpp"


double LossMSE(size_t correctDigit, double* predictions) {
    size_t expectedOutput[10] = {0};
    expectedOutput[correctDigit] = 1;
    
    double loss = 0;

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
    OuterLayer outerLayer   = OuterLayer(hiddenLayer);
    
    Matrix prediction = Matrix(10, 1);
    prediction.matrix[imageInformation.digits[0]] = 1;   

    outerLayer.backPropagation(prediction, hiddenLayer.activatedValues);
    hiddenLayer.backPropagation(prediction, outerLayer.weights, outerLayer.activatedValues, outerLayer.weightedSums, outerLayer .dldb2);


    double start  = 0;
    double end = 0;

    size_t digitCount = 8;
    size_t iterations = 0;
    while(iterations != 10000) {
        Matrix prediction = Matrix(10, 1);
        prediction.matrix[imageInformation.digits[digitCount]] = 1;
       
        outerLayer.updateGradients();
        hiddenLayer.updateGradients();

        outerLayer.backPropagation(prediction, hiddenLayer.activatedValues);
        hiddenLayer.backPropagation(prediction, outerLayer.weights, outerLayer.activatedValues, outerLayer.weightedSums, outerLayer .dldb2);

        outerLayer.updateSums();
        hiddenLayer.updateSums();

        double loss = LossMSE(imageInformation.digits[digitCount], outerLayer.activatedValues.matrix); 

        if (iterations == 0) {
            start = loss;
        }

        if (iterations == 9999) {
            end = loss;
        }
        
        iterations++;
    }

    for (size_t i = 0; i < outerLayer.activatedValues.size; i++) {
        std::cerr << "Probability of digit " << i << ": " <<
        outerLayer.activatedValues.matrix[i] << std::endl;
    }

    std::cerr << "Start Loss Value: " << start << std::endl;
    std::cerr << "End Loss Value: " << end << std::endl;

    std::cerr << "Actual digit: " << imageInformation.digits[8] << std::endl;
}
