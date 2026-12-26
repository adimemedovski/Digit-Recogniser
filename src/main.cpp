#include "databaseParser.hpp"
#include "neuralNetwork.hpp"

double LossMSE(size_t correctDigit, double* predictions) {
    size_t expectedOutput[10] = {0};
    expectedOutput[correctDigit] = 1;
    
    double loss = 0;

    for (size_t i = 0; i < 10; i++) {
        loss += std::pow(expectedOutput[i] - predictions[i], 2);
    }

    return (double) loss / (double) 10.0f;
}

size_t getPredictedDigit(Matrix predictions) {
    double max = predictions.matrix[0];
    size_t digit;
    for (size_t i = 0; i < predictions.size; i++) {
        if (predictions.matrix[i] > max) {
            max = predictions.matrix[i];
            digit = i;
        }
    }

    return digit;
}
    

int main(void) {
    ImageHeader imageHeader = ImageHeader();
    ImageInformation trainingInformation = ImageInformation("trainingData/train-labels-idx1-ubyte");

    double* x1 = nullptr;
    HiddenLayer hiddenLayer = HiddenLayer();
    OuterLayer outerLayer = OuterLayer();
    size_t digitCount = 0;

    /*
        The training loop.
    */
    while (!noImagesLeftTraining()) {
        x1 = getNextImageTraining("trainingData/train-images-idx3-ubyte");

        Matrix prediction = Matrix(10, 1);
        prediction.matrix[trainingInformation.digits[digitCount]] = 1;

        hiddenLayer.feedInput(x1);
        outerLayer.feedInput(hiddenLayer.activatedValues);
   
        outerLayer.updateGradients();
        hiddenLayer.updateGradients();

        outerLayer.backPropagation(prediction, hiddenLayer.activatedValues);
        hiddenLayer.backPropagation(prediction, outerLayer.weights, outerLayer.activatedValues, outerLayer.weightedSums, outerLayer .dldb2);

        outerLayer.updateSums();
        hiddenLayer.updateSums();

        double loss = LossMSE(trainingInformation.digits[digitCount], outerLayer.activatedValues.matrix); 

        std::cerr << "Loss: " << loss << std::endl;
        digitCount++;
    }

    /*
        The testing loop.

        0.1647
    */
    ImageInformation testingInformation = ImageInformation("trainingData/t10k-labels.idx1-ubyte", true);
    double* t1;
    digitCount = 0;
    size_t correctPredictions = 0;
    size_t timesRan = 0;
    while (!noImagesLeftTesting()) {
        t1 = getNextImageTesting("trainingData/t10k-images.idx3-ubyte");

        Matrix prediction = Matrix(10, 1);
        prediction.matrix[testingInformation.digits[digitCount]] = 1;

        hiddenLayer.feedInput(t1);        
        outerLayer.feedInput(hiddenLayer.activatedValues);

        size_t predictedDigit = getPredictedDigit(outerLayer.activatedValues);

        if (predictedDigit == testingInformation.digits[digitCount]) {
            correctPredictions++;
        }

        digitCount++;
    }

    std::cerr << "Accuracy: " << (double) correctPredictions / (double) 10000 << std::endl;
}
