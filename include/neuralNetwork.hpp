#include <random>
#include "math.hpp"
#include <iostream>
#include <vector>

constexpr size_t NEURONS_HIDDEN_LAYER = 10;
constexpr size_t NEURONS_OUTER_LAYER  = 10;
constexpr size_t HIDDEN_LAYER_INPUT_SIZE = 784;
constexpr size_t OUTER_LAYER_INPUT_SIZE = 10;

struct HiddenLayer {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;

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
    
    /*
        We pass the input as an uint8_t type,
        meaning the values will be integers.

        Be careful here.

        This could be the reason for the weighted sums all being 0.
    */
    HiddenLayer(uint8_t* input) {
        std::random_device rd;
        gen = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(0, 1);

        Matrix inputMatrix = Matrix(HIDDEN_LAYER_INPUT_SIZE, 1);        
        /*
            Issue of dldw1 being all 0 is likely come from here.

            Trying to take the values from uint8_t* input and store them
            inside of a float array.
        */
        for (size_t i = 0; i < 784; i++) {
            inputMatrix.matrix[i] = static_cast<float>(input[i]);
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

        /*
            Note: The reason that weighted sums is 0 before adding the biases, has
            to do with how we have stored the inputs in the matrix.

            Recall that this matrix is supposed to contain the intensities of each pixel,
            
        */
        weightedSums    = addMatrices(weightedSums, bias);
        activatedValues = applyReLUtoWeightedSumMatrix(weightedSums);
    }

    void backPropagation(Matrix prediction, Matrix W2, Matrix A2, Matrix Z2, Matrix dldb2) {
        dldw1 = matrixMultiplication(transpose(W2), subtractMatrices(A2, prediction));
        dldw1 = hadamardProduct(dldw1, applySigmoidToWeightedSumMatrix(Z2));
        dldw1 = hadamardProduct(dldw1, applyReLUtoWeightedSumMatrix(weightedSums));
        /*
            Outer product makes all entries of dldw1 0.

            This is because the input values are uint8_t types.

        
        */
        dldw1 = outerProduct(dldw1, input);

        for (size_t i = 0; i < dldw1.size; i++) {
            dldw1.matrix[i] = (float) dldw1.matrix[i] * (float) (2.0 / (float) dldw1.size);
        }

        dldb1 = matrixMultiplication(W2, dldb2);
        dldb1 = hadamardProduct(dldb1, applySigmoidToWeightedSumMatrix(weightedSums));      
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
        gen = std::mt19937(rd());
        dist = std::uniform_real_distribution<float>(0, 1);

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

        weightedSums    = matrixMultiplication(weights, input);
        weightedSums = addMatrices(weightedSums, bias);

        activatedValues = applySigmoidToWeightedSumMatrix(weightedSums); 
    }

    void backPropagation(Matrix prediction, Matrix A1) {
        dldw2 = subtractMatrices(activatedValues, prediction);
        dldw2 = hadamardProduct(dldw2, applyDerivativeSigmoidWeightedSum(weightedSums));

        
         dldw2 = outerProduct(dldw2, A1); 

         for (size_t i = 0; i < dldw2.size; i++) {
            dldw2.matrix[i] = (float) (2.0 / (float) weights.size) * (float) dldw2.matrix[i];
         }

        dldb2 = hadamardProduct(subtractMatrices(activatedValues, prediction), applyDerivativeSigmoidWeightedSum(weightedSums));

        for (size_t i = 0; i < dldb2.size; i++) {
            dldb2.matrix[i] = (float) (2.0 / (float) weights.size) * (float) dldb2.matrix[i];
        }

    }
};

