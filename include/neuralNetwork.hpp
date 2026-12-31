#include <random>
#include "math.hpp"
#include <iostream>
#include <cmath>

constexpr size_t NEURONS_HIDDEN_LAYER    = 10;
constexpr size_t NEURONS_OUTER_LAYER     = 10;
constexpr size_t HIDDEN_LAYER_INPUT_SIZE = 784;
constexpr size_t OUTER_LAYER_INPUT_SIZE  = 10;
constexpr double LEARNING_RATE           = 0.05;
constexpr size_t NUMBER_OF_EPOCHS        = 30;


struct HiddenLayer {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;
    m::Matrix input;           // 784 x 1
    m::Matrix weights;         // 10  x 784
    m::Matrix bias;            // 10  x 1
    m::Matrix weightedSums;    // 10  x 1
    m::Matrix activatedValues; // 10  x 1
    m::Matrix dldw1;           // 10  x 784
    m::Matrix dldb1;           // 10  x 1

    HiddenLayer(std::vector<double> W1, std::vector<double> B1) {
        this -> weights = m::Matrix(10, 784, W1);
        this -> bias    = m::Matrix(10, 1, B1);
    }

    HiddenLayer() {
        std::random_device rd;
        gen  = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(-std::sqrt((double) 6.0 / (double) HIDDEN_LAYER_INPUT_SIZE),
                                                      std::sqrt((double) 6.0 / (double) HIDDEN_LAYER_INPUT_SIZE));
        initParams();
    }
    
    HiddenLayer(double* input) {
        std::random_device rd;
        gen  = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(-std::sqrt((double) 6.0 / (double) HIDDEN_LAYER_INPUT_SIZE),
                                                      std::sqrt((double) 6.0 / (double) HIDDEN_LAYER_INPUT_SIZE));

        m::Matrix inputMatrix = m::Matrix(HIDDEN_LAYER_INPUT_SIZE, 1);        

        for (size_t i = 0; i < HIDDEN_LAYER_INPUT_SIZE; i++) {
            inputMatrix.matrix[i] = static_cast<double>(input[i]);
        }

        this -> input = inputMatrix;
        initHiddenLayer();
    }

    void initParams() {
        weights = m::Matrix(NEURONS_HIDDEN_LAYER, HIDDEN_LAYER_INPUT_SIZE);
        bias    = m::Matrix(NEURONS_HIDDEN_LAYER, 1);
        dldw1   = m::Matrix(weights.rows, weights.columns);
        dldb1   = m::Matrix(bias.rows, bias.columns);

        for (size_t i = 0; i < weights.size; i++) {
            weights.matrix[i] = dist(gen);
        }

        for (size_t i = 0; i < bias.size; i++) {
            bias.matrix[i]    = dist(gen);
        }
    }

    void initHiddenLayer() {
        weights = m::Matrix(NEURONS_HIDDEN_LAYER, HIDDEN_LAYER_INPUT_SIZE);
        bias    = m::Matrix(NEURONS_HIDDEN_LAYER, 1);

        for (size_t i = 0; i < weights.size; i++) {
            weights.matrix[i] = dist(gen);
        }

        for (size_t i = 0; i < bias.size; i++) {
            bias.matrix[i]    = dist(gen);
        }

        weightedSums    = m::matrixMultiplication(weights, input);
        weightedSums    = m::addMatrices(weightedSums, bias);
        activatedValues = m::applyReLUtoWeightedSumMatrix(weightedSums);
    }

    void backPropagation(m::Matrix prediction, m::Matrix W2, m::Matrix A2, m::Matrix Z2, m::Matrix dldb2) {
        dldw1 = m::subtractMatrices    (A2, prediction);
        dldw1 = m::hadamardProduct     (dldw1, m::applyDerivativeSigmoidWeightedSum(Z2));
        dldw1 = m::matrixMultiplication(m::transpose(W2), dldw1);
        dldw1 = m::hadamardProduct     (dldw1, m::applyDerivativeReLUWeightedSum(weightedSums));
        dldw1 = m::outerProduct        (dldw1, input);

        for (size_t i = 0; i < dldw1.size; i++) {
            dldw1.matrix[i] = (double) dldw1.matrix[i] * (double) (2.0 / (double) NEURONS_OUTER_LAYER);
        }

        dldb1 = m::matrixMultiplication(m::transpose(W2), dldb2);
        dldb1 = m::hadamardProduct     (dldb1, m::applyDerivativeReLUWeightedSum(weightedSums));      
    }

    void updateGradients() {
        m::Matrix tempOne = m::Matrix(dldw1.rows, dldw1.columns);
        for (size_t i = 0; i < dldw1.size; i++) {
            tempOne.matrix[i] = dldw1.matrix[i] * LEARNING_RATE;
        }

        weights = m::subtractMatrices(weights, tempOne); 

        m::Matrix tempTwo = m::Matrix(dldb1.rows, dldb1.columns);
        for (size_t i = 0; i < dldb1.size; i++) {
            tempTwo.matrix[i] = dldb1.matrix[i] * LEARNING_RATE;
        }

        bias = m::subtractMatrices(bias, tempTwo);
    }

    void updateSums() {
        weightedSums    = m::matrixMultiplication(weights, input);
        weightedSums    = m::addMatrices(weightedSums, bias);
        activatedValues = m::applyReLUtoWeightedSumMatrix(weightedSums);
    }

    void feedInput(const std::vector<double>& nextInput) {
        m::Matrix newInput = m::Matrix(HIDDEN_LAYER_INPUT_SIZE, 1, nextInput);
        input = newInput;
        updateSums();
    }
};

struct OuterLayer {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;

    m::Matrix   input;            // 10 x 1  
    m::Matrix   weights;          // 10 x 10 
    m::Matrix   bias;             // 10 x 1
    m::Matrix   weightedSums;     // 10 x 1
    m::Matrix   activatedValues;  // 10 x 1
    m::Matrix   dldw2;            // 10 x 10
    m::Matrix   dldb2;            // 10 x 1
    HiddenLayer hiddenLayer;  

    OuterLayer(std::vector<double> W2, std::vector<double> B2) {
        this -> weights = m::Matrix(10, 10, W2);
        this -> bias    = m::Matrix(10, 1, B2);
    }
    
    OuterLayer() {
        std::random_device rd;
        gen  = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(-std::sqrt((double) 6.0 / (double) NEURONS_HIDDEN_LAYER),
                                                      std::sqrt((double) 6.0 / (double) NEURONS_HIDDEN_LAYER));
        initParams();
    }
    
    OuterLayer(HiddenLayer hiddenLayer) {
        std::random_device rd;
        gen  = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(-std::sqrt((double) 6.0 / (double) NEURONS_HIDDEN_LAYER),
                                                      std::sqrt((double) 6.0 / (double) NEURONS_HIDDEN_LAYER));
        this -> hiddenLayer = hiddenLayer;
        this -> input = hiddenLayer.activatedValues;

        initOuterLayer();        
    }

    void initParams() {
        weights = m::Matrix(NEURONS_OUTER_LAYER, OUTER_LAYER_INPUT_SIZE);
        bias    = m::Matrix(NEURONS_OUTER_LAYER, 1);
        dldw2   = m::Matrix(weights.rows, weights.columns);
        dldb2   = m::Matrix(bias.rows, bias.columns);

        for (size_t i = 0; i < weights.size; i++) {
            weights.matrix[i] = dist(gen);
        }

        for (size_t i = 0; i < bias.size; i++) {
            bias.matrix[i]    = dist(gen);
        }
    }

    void initOuterLayer() {
        weights = m::Matrix(NEURONS_OUTER_LAYER, OUTER_LAYER_INPUT_SIZE);
        bias    = m::Matrix(NEURONS_OUTER_LAYER, 1);

        for (size_t i = 0; i < weights.size; i++) {
            weights.matrix[i] = dist(gen);
        }

        for (size_t i = 0; i < bias.size; i++) {
            bias.matrix[i]   = dist(gen);
        }

        weightedSums    = m::matrixMultiplication(weights, input);
        weightedSums    = m::addMatrices(weightedSums, bias);
        activatedValues = m::applySigmoidToWeightedSumMatrix(weightedSums); 
    }

    void backPropagation(m::Matrix prediction, m::Matrix A1) {
        dldw2 = m::subtractMatrices(activatedValues, prediction);
        dldw2 = m::hadamardProduct (dldw2, m::applyDerivativeSigmoidWeightedSum(weightedSums));
        dldw2 = m::outerProduct    (dldw2, A1); 

        for (size_t i = 0; i < dldw2.size; i++) {
            dldw2.matrix[i] *= (double) (2.0 / (double) weights.size) * (double) NEURONS_OUTER_LAYER;
        }

        dldb2 = m::hadamardProduct(m::subtractMatrices(activatedValues, prediction), m::applyDerivativeSigmoidWeightedSum(weightedSums));

        for (size_t i = 0; i < dldb2.size; i++) {
            dldb2.matrix[i] *= (double) (2.0 / (double) weights.size) * (double) NEURONS_OUTER_LAYER;
        }
    }

    void updateGradients() {
        m::Matrix tempOne = m::Matrix(dldw2.rows, dldw2.columns);
        for (size_t i = 0; i < dldw2.size; i++) {
            tempOne.matrix[i] = dldw2.matrix[i] * LEARNING_RATE;
        }

        weights = m::subtractMatrices(weights, tempOne); 


        m::Matrix tempTwo = m::Matrix(dldb2.rows, dldb2.columns);
        for (size_t i = 0; i < dldb2.size; i++) {
            tempTwo.matrix[i] = dldb2.matrix[i] * LEARNING_RATE;
        }

        bias = m::subtractMatrices(bias, tempTwo);
    }

    void updateSums() {
        weightedSums    = m::matrixMultiplication(weights, input);
        weightedSums    = m::addMatrices(weightedSums, bias);
        activatedValues = m::applySigmoidToWeightedSumMatrix(weightedSums);
    }

    void feedInput(m::Matrix nextInput) {
        input = nextInput;
        updateSums();
    }
};

