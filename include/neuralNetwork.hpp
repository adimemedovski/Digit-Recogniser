#include <random>
#include "math.hpp"
#include <iostream>
#include <vector>
#include <cmath>

constexpr size_t NEURONS_HIDDEN_LAYER = 10;
constexpr size_t NEURONS_OUTER_LAYER  = 10;
constexpr size_t HIDDEN_LAYER_INPUT_SIZE = 784;
constexpr size_t OUTER_LAYER_INPUT_SIZE = 10;
constexpr double LEARNING_RATE = 0.05;


struct HiddenLayer {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;

    /*
        This should be storing the intensity values
        from 0-255 of each pixel, and there are
        784 pixels.

        If program doesn't work, check back on the structure of the input matrix.

        Maybe its structure should be build around the same structure of the image,
        28 x 28.
    */
    Matrix input;           // 784 x 1

    /*
        Each row in the weights matrix corresponds
        to a neuron.

        So, row 1 represents neuron 1; row 2 represents
        neuron 2, and so on.

        The same idea applies to the bias matrix.

        Note: I represent the input and bias structures as matrices,
        as in a practical sense although they are vectors, they can be
        depicted as matrices with one row.
    */
    Matrix weights;         // 10 x 784
    Matrix bias;            // 10 x 1

    Matrix weightedSums;    // 10 x 1
    Matrix activatedValues; // 10 x 1

    Matrix dldw1;
    Matrix dldb1;

    HiddenLayer() {
        
    }
    
    HiddenLayer(double* input) {
        std::random_device rd;
        gen = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(-std::sqrt((double) 6.0 / 784.0), std::sqrt((double) 6.0 / 784.0));
        Matrix inputMatrix = Matrix(HIDDEN_LAYER_INPUT_SIZE, 1);        

        for (size_t i = 0; i < 784; i++) {
            inputMatrix.matrix[i] = static_cast<double>(input[i]);
        }

        this -> input = inputMatrix;
        initHiddenLayer();
    }

    /*
        Randomise weights and biases, and compute
        weighted sums alongside activated values.
    */
    void initHiddenLayer() {
        weights = Matrix(NEURONS_HIDDEN_LAYER, HIDDEN_LAYER_INPUT_SIZE);
        bias    = Matrix(NEURONS_HIDDEN_LAYER, 1);

        for (size_t i = 0; i < weights.size; i++) {
            weights.matrix[i] = dist(gen);
        }

        for (size_t i = 0; i < bias.size; i++) {
            bias.matrix[i]    = dist(gen);
        }

        weightedSums    = matrixMultiplication(weights, input);

        weightedSums    = addMatrices(weightedSums, bias);
        activatedValues = applyReLUtoWeightedSumMatrix(weightedSums);

    }

    void backPropagation(Matrix prediction, Matrix W2, Matrix A2, Matrix Z2, Matrix dldb2) {
        dldw1 = matrixMultiplication(transpose(W2), subtractMatrices(A2, prediction));
        dldw1 = hadamardProduct(dldw1, applySigmoidToWeightedSumMatrix(Z2));
        dldw1 = hadamardProduct(dldw1, applyReLUtoWeightedSumMatrix(weightedSums));
        dldw1 = outerProduct(dldw1, input);

        for (size_t i = 0; i < dldw1.size; i++) {
            dldw1.matrix[i] = (double) dldw1.matrix[i] * (double) (2.0 / (double) dldw1.size);
        }

        dldb1 = matrixMultiplication(W2, dldb2);
        dldb1 = hadamardProduct(dldb1, applySigmoidToWeightedSumMatrix(weightedSums));      
    }

    void updateGradients() {
        Matrix tempOne = Matrix(dldw1.rows, dldw1.columns);
        for (size_t i = 0; i < dldw1.size; i++) {
            tempOne.matrix[i] = dldw1.matrix[i] * LEARNING_RATE;
        }

        weights = subtractMatrices(weights, tempOne); 


        Matrix tempTwo = Matrix(dldb1.rows, dldb1.columns);
        for (size_t i = 0; i < dldb1.size; i++) {
            tempTwo.matrix[i] = dldb1.matrix[i] * LEARNING_RATE;
        }

        bias = subtractMatrices(bias, tempTwo);
    }

    void updateSums() {
        weightedSums = matrixMultiplication(weights, input);
        weightedSums = addMatrices(weightedSums, bias);
        activatedValues = applySigmoidToWeightedSumMatrix(weightedSums);
    }
};

struct OuterLayer {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;

    Matrix input;           // 10 x 1  
    Matrix weights;         // 10 x 10
    Matrix bias;            // 10 x 1

    Matrix weightedSums;    // 10 x 1
    Matrix activatedValues; // 10 x 1

    HiddenLayer hiddenLayer;
    Matrix dldw2;
    Matrix dldb2;
    
    OuterLayer() {
        
    }
    
    OuterLayer(HiddenLayer hiddenLayer) {
        std::random_device rd;
        gen  = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(-std::sqrt((double) 6.0 / 10.0), std::sqrt((double) 6.0 / 10.0));

        this -> hiddenLayer = hiddenLayer;
        this -> input = hiddenLayer.activatedValues;

        initOuterLayer();        
    }

    void initOuterLayer() {
        weights = Matrix(NEURONS_OUTER_LAYER, OUTER_LAYER_INPUT_SIZE);
        bias = Matrix(NEURONS_OUTER_LAYER, 1);

        for (size_t i = 0; i < weights.size; i++) {
            weights.matrix[i] = dist(gen);
        }

        for (size_t i = 0; i < bias.size; i++) {
            bias.matrix[i] = dist(gen);
        }

        weightedSums   = matrixMultiplication(weights, input);
        weightedSums   = addMatrices(weightedSums, bias);
        activatedValues = applySigmoidToWeightedSumMatrix(weightedSums); 
    }

    void backPropagation(Matrix prediction, Matrix A1) {
        dldw2 = subtractMatrices(activatedValues, prediction);
        dldw2 = hadamardProduct(dldw2, applyDerivativeSigmoidWeightedSum(weightedSums));
        dldw2 = outerProduct(dldw2, A1); 

        for (size_t i = 0; i < dldw2.size; i++) {
            dldw2.matrix[i] = (double) (2.0 / (double) weights.size) * (double) dldw2.matrix[i];
        }

        dldb2 = hadamardProduct(subtractMatrices(activatedValues, prediction), applyDerivativeSigmoidWeightedSum(weightedSums));

        for (size_t i = 0; i < dldb2.size; i++) {
            dldb2.matrix[i] = (double) (2.0 / (double) weights.size) * (double) dldb2.matrix[i];
        }
    }

    void updateGradients() {
        Matrix tempOne = Matrix(dldw2.rows, dldw2.columns);
        for (size_t i = 0; i < dldw2.size; i++) {
            tempOne.matrix[i] = dldw2.matrix[i] * LEARNING_RATE;
        }

        weights = subtractMatrices(weights, tempOne); 

        Matrix tempTwo = Matrix(dldb2.rows, dldb2.columns);
        for (size_t i = 0; i < dldb2.size; i++) {
            tempTwo.matrix[i] = dldb2.matrix[i] * LEARNING_RATE;
        }

        bias = subtractMatrices(bias, tempTwo);
    }

    void updateSums() {
        weightedSums = matrixMultiplication(weights, input);
        weightedSums = addMatrices(weightedSums, bias);
        activatedValues = applySigmoidToWeightedSumMatrix(weightedSums);
    }
};

