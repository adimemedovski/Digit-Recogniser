
#include <random>
#include <iostream>


constexpr size_t INPUT_SIZE = 784;

struct Neuron {    
    std::mt19937 gen;
    std::uniform_real_distribution<double> dist;
    
    size_t id;
    uint8_t* image;
    /*
        One way to initialise the weights, is to just
        randomly assign a number from 0 to 784 for each
        entry in the matrix. We do this for all neurons.

        Another approach would be to have each neuron
        sort of look for certain digits, and init the weights
        to reflect its digit. The prior is what we will implement
        for now though.
    */
    float* weights; // There will be 784 weights.
    float bias;

    float weightedSum;
    float activatedSum;

    Neuron() {
        
    }

    Neuron(size_t id, uint8_t* image, bool isHidden) {
        if (isHidden) {
            std::random_device rd;
            gen = std::mt19937(rd());
            dist = std::uniform_real_distribution<double>(0.0, 1.0);
        
            this -> id = id;
            this -> image = image;

            weights = new float[INPUT_SIZE];
            initWeights();
            bias = 0;

            weightedSum = 0;
            computeWeightedSum();
            activatedSum = 0;
            computeActivatedSumReLU();
        } else {
            std::random_device rd;
            gen = std::mt19937(rd());
            dist = std::uniform_real_distribution<double>(0.0, 1.0);
        
            this -> id = id;
            this -> image = image;

            weights = new float[INPUT_SIZE];
            initWeights();
            bias = 0;

            weightedSum = 0;
            computeWeightedSum();
            activatedSum = 0;
            computeActivatedSumLinear();
            
        }
    }

    /*
        For now we will use the ReLU activation function.

        To-Do: Provide a parameter which is a pointer to
        any activation function.
    */
    void computeActivatedSumReLU() {
        if (weightedSum < 0) {
            activatedSum = 0;
        } else {
            activatedSum = weightedSum;
        }
    }

    void computeActivatedSumLinear() {
        return;
    }

    void computeWeightedSum() {
        for (size_t i = 0; i < INPUT_SIZE; i++) {
            weightedSum += weights[i] * image[i];
        }
    }

    /*
        To-Do: Add true randomistion.
    */
    void initWeights() {
        for (size_t i = 0; i < 784; i++) {
            weights[i] = dist(gen);
        }        
    }
};
