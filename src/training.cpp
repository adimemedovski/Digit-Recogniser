#include "databaseParser.hpp"
#include "neuralNetwork.hpp"
#include <fstream>
#include <random>
#include <string>
#include "augmentation.hpp"

using namespace m;

// 0.0118515

void randomlyAugmentData(double* image) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(5);

    int choice = dist(gen);
    if (choice < 0) {
        choice = 0;
    }

    choice = choice % 2;

    switch (choice) {
        case (0):
            horizontalTranslation(dist(gen), image);
            break;
        case (1):
            verticalTranslation(dist(gen), image);
            break;
        case (2):
            rotation(dist(gen) * 5, image);
            break;
    }
}

double LossMSE(size_t correctDigit, std::vector<double> predictions) {
    size_t expectedOutput[10]    = {0};
    expectedOutput[correctDigit] = 1;
    
    double loss = 0;

    for (size_t i = 0; i < 10; i++) {
        loss += std::pow(expectedOutput[i] - predictions[i], 2);
    }

    return (double) loss / (double) 10.0f;
}

size_t getPredictedDigit(Matrix predictions) {
    double max = predictions.matrix[0];
    size_t digit = 0;
    for (size_t i = 0; i < predictions.size; i++) {
        if (predictions.matrix[i] > max) {
            max = predictions.matrix[i];
            digit = i;
        }
    }

    return digit;
}

void serialiseModel(HiddenLayer hiddenLayer, OuterLayer outerLayer) {
    std::ofstream file("model.bin", std::ios::binary);

    /*
        First write W1 to binary file.
    */
    file.write(
        reinterpret_cast<char*>(hiddenLayer.weights.matrix.data()),
        sizeof(double) * hiddenLayer.weights.size
    );

    /*
        Write B1 to binary file.
    */
    file.write(
        reinterpret_cast<char*>(hiddenLayer.bias.matrix.data()),
        sizeof(double) * hiddenLayer.bias.size
    );

    /*
        Write W2 to binary file.
    */
    file.write(
        reinterpret_cast<char*>(outerLayer.weights.matrix.data()),
        sizeof(double) * outerLayer.weights.size
    );

    /*
        Write B2 to binary file.
    */
    file.write(
        reinterpret_cast<char*>(outerLayer.bias.matrix.data()),
        sizeof(double) * outerLayer.bias.size
    );

    file.close();
}

void testingLoop(HiddenLayer *hiddenLayer, OuterLayer *outerLayer) {
    ImageInformation testingInformation = ImageInformation  ("trainingData/t10k-labels.idx1-ubyte", true);
    TestingInformation testingInfo      = TestingInformation("trainingData/t10k-images.idx3-ubyte");
    size_t digitCount                   = 0;
    size_t correctPredictions           = 0;
    size_t timesRan                     = 0;
    double* t1;

    while (!testingInfo.noImagesLeftTesting()) {
        t1 = testingInfo.getNextImageTesting();
        std::vector<double> t1Vector(t1, t1 + IMAGE_AREA);

        Matrix prediction = Matrix(10, 1);
        prediction.matrix[testingInformation.digits[digitCount]] = 1;

        hiddenLayer -> feedInput(t1Vector);        
        outerLayer -> feedInput(hiddenLayer -> activatedValues);

        size_t predictedDigit = getPredictedDigit(outerLayer -> activatedValues);

        if (predictedDigit == testingInformation.digits[digitCount]) {
            correctPredictions++;
        }

        delete[] t1;
        digitCount++;
    }

    std::cerr << "Accuracy: " << (double) correctPredictions / (double) 10000 << std::endl;
    
}

void trainingLoop(HiddenLayer* hiddenLayer, OuterLayer* outerLayer) {
    ImageHeader imageHeader              = ImageHeader();
    ImageInformation trainingInformation = ImageInformation("trainingData/train-labels-idx1-ubyte");
    TrainingInformation trainingInfo = TrainingInformation("trainingData/train-images-idx3-ubyte");

    for (size_t i = 0; i < NUMBER_OF_EPOCHS; i++) {
        size_t digitCount                    = 0;
       
        trainingInfo.CURRENT_POS_TRAINING = 16;
        trainingInfo.IMAGES_READ_TRAINING = 0;
                
        int step = 0;
        double loss = 0;
        
        while (!trainingInfo.noImagesLeftTraining()) {
            double* x1 = trainingInfo.getNextImageTraining();
            randomlyAugmentData(x1);

            std::vector<double> x1Vector(x1, x1 + IMAGE_AREA);

            Matrix prediction = Matrix(10, 1);
            prediction.matrix[trainingInformation.digits[digitCount]] = 1;

            hiddenLayer -> feedInput(x1Vector);
            outerLayer  -> feedInput(hiddenLayer -> activatedValues);
   
            outerLayer  -> backPropagation(prediction, hiddenLayer -> activatedValues);
            hiddenLayer -> backPropagation(prediction, outerLayer -> weights, outerLayer -> activatedValues, outerLayer -> weightedSums, outerLayer -> dldb2);

            outerLayer  -> updateGradients();
            hiddenLayer -> updateGradients();

            outerLayer  -> updateSums();
            hiddenLayer -> updateSums();

            loss += LossMSE(trainingInformation.digits[digitCount], outerLayer -> activatedValues.matrix); 

            digitCount++;

            delete[] x1;    

            step++;
        }

        std::cerr << "Loss: " << (double) loss / (double) 60000 << std::endl;
    }

    serialiseModel(*hiddenLayer, *outerLayer);
    
}

void log_memory(int step) {
    std::ifstream status("/proc/self/status");
    std::string line, rss, hwm;

    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) rss = line;
        if (line.rfind("VmHWM:", 0) == 0) hwm = line;
    }

    std::cout << "Step: " << step << " | " << rss << " | " << hwm << std::endl;
}

    
int main(void) {
    HiddenLayer hiddenLayer = HiddenLayer();
    OuterLayer outerLayer   = OuterLayer();
    
    trainingLoop(&hiddenLayer, &outerLayer);
    testingLoop(&hiddenLayer, &outerLayer);
}
