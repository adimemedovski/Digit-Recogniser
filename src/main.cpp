#include "databaseParser.hpp"
#include "neuralNetwork.hpp"

double LossMSE(size_t correctDigit, std::vector<double> predictions) {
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
    HiddenLayer hiddenLayer = HiddenLayer();
    OuterLayer outerLayer = OuterLayer();
    
    /*
        The training loop.
    */
    for (size_t i = 0; i < NUMBER_OF_EPOCHS; i++) {
        TrainingInformation trainingInfo = TrainingInformation("trainingData/train-images-idx3-ubyte");
        double* x1;
        ImageHeader imageHeader = ImageHeader();
        ImageInformation trainingInformation = ImageInformation("trainingData/train-labels-idx1-ubyte");
        size_t digitCount = 0;
        double loss;

        while (!trainingInfo.noImagesLeftTraining()) {
            x1 = trainingInfo.getNextImageTraining();
            std::vector<double> x1Vector(x1, x1 + IMAGE_AREA);

            Matrix prediction = Matrix(10, 1);
            prediction.matrix[trainingInformation.digits[digitCount]] = 1;

            hiddenLayer.feedInput(x1Vector);
            outerLayer.feedInput(hiddenLayer.activatedValues);
             // for (const double& val : outerLayer.input.matrix) {
             //   std::cerr << "A1: " << val << std::endl;
            //}
   
            outerLayer.updateGradients();
            hiddenLayer.updateGradients();

            outerLayer.backPropagation(prediction, hiddenLayer.activatedValues);
            hiddenLayer.backPropagation(prediction, outerLayer.weights, outerLayer.activatedValues, outerLayer.weightedSums, outerLayer .dldb2);

            outerLayer.updateSums();
            hiddenLayer.updateSums();

            loss = LossMSE(trainingInformation.digits[digitCount], outerLayer.activatedValues.matrix); 

            digitCount++;
            std::cerr << "Loss: " << loss << std::endl;

            delete[] x1;    
        }

        delete[] trainingInformation.digitsRaw;
        delete[] trainingInformation.digits;
        
    }

    /*
        The testing loop.
    */
    ImageInformation testingInformation = ImageInformation("trainingData/t10k-labels.idx1-ubyte", true);
    TestingInformation testingInfo = TestingInformation("trainingData/t10k-images.idx3-ubyte");
    double* t1;
    size_t digitCount = 0;
    size_t correctPredictions = 0;
    size_t timesRan = 0;
    while (!testingInfo.noImagesLeftTesting()) {
        t1 = testingInfo.getNextImageTesting();
        std::vector<double> t1Vector(t1, t1 + IMAGE_AREA);

        Matrix prediction = Matrix(10, 1);
        prediction.matrix[testingInformation.digits[digitCount]] = 1;

        hiddenLayer.feedInput(t1Vector);        
        outerLayer.feedInput(hiddenLayer.activatedValues);

        size_t predictedDigit = getPredictedDigit(outerLayer.activatedValues);

        if (predictedDigit == testingInformation.digits[digitCount]) {
            correctPredictions++;
        }

        digitCount++;
    }

    std::cerr << "Accuracy: " << (double) correctPredictions / (double) 10000 << std::endl;
}
