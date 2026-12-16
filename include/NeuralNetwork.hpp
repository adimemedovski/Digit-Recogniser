#include <iostream>

constexpr size_t INPUT_SIZE = 784;

struct Neuron {    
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

    Neuron(size_t id, uint8_t* image) {
        this -> id = id;
        this -> image = image;

        weights = new float[INPUT_SIZE];
        initWeights();
        bias = 0;

        weightedSum = 0;
        computeWeightedSum();
        activatedSum = 0;
        computeActivatedSum();
    }

    /*
        For now we will use the ReLU activation function.

        To-Do: Provide a parameter which is a pointer to
        any activation function.
    */
    void computeActivatedSum() {
        if (weightedSum < 0) {
            activatedSum = 0;
        } else {
            activatedSum = weightedSum;
        }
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
        size_t element = 0;
        
        for (size_t i = 0; i < 784; i++) {
            if (element % 70 == 0) {
                element = 0;
            }

            weights[i] = element;
            element++;
        }        
    }
};
