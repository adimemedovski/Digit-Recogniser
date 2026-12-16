#include <random>
#include <iostream>
#include <cmath>
#include <numbers>

 struct NeuronHidden {    
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;
    
    size_t id;
    uint8_t* input;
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

    size_t inputSize;

    NeuronHidden() {
        
    }

    NeuronHidden(size_t id, uint8_t* input, size_t inputSize) {
        this -> input = input;
        std::random_device rd;
        gen = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(0, 1);
        this -> inputSize = inputSize;
        weightedSum = 0;
        this -> id = id;
        weights = new float[inputSize];
        initWeights();
        bias = 0;
        computeWeightedSum();
        activatedSum = 0;

        computeActivatedSumReLU();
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

    void computeWeightedSum() {
        for (size_t i = 0; i < inputSize; i++) {
            weightedSum += weights[i] * input[i];
        }

    }

    void initWeights() {
        for (size_t i = 0; i < inputSize; i++) {
            weights[i] = dist(gen);
        }        
    }
};

struct NeuronOuter {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;

    double e = std::exp(1.0);
    
    size_t id;
    float* input;

    float* weights; // There will be 784 weights.
    float bias;

    float weightedSum;
    float activatedSum;

    size_t inputSize;

    NeuronOuter() {
        
    }

    NeuronOuter(size_t id, float* input, size_t inputSize) {
        this -> input = input;
        std::random_device rd;
        gen = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(0, 1);
        this -> inputSize = inputSize;
        weightedSum = 0;
        this -> id = id;
        weights = new float[inputSize];
        initWeights();
        bias = 0;
        computeWeightedSum();
        activatedSum = 0;

        computeActivatedSumSigmoid(); 
            
        
    }

    void computeActivatedSumSigmoid() {
        activatedSum = (float) 1.0 / (1.0 + (float) std::exp(-weightedSum));
    }

    void computeWeightedSum() {
        for (size_t i = 0; i < inputSize; i++) {
            weightedSum += weights[i] * input[i];
            std::cerr << "weighted sum: " << weightedSum  << std::endl;
        }
        std::cerr << "Final outer weighted sum: " << weightedSum  << std::endl;
    }

    void initWeights() {
        for (size_t i = 0; i < inputSize; i++) {
            weights[i] = dist(gen);
        }        
    }
};
