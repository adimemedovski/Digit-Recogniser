#include "neuralNetwork.hpp"

void ReLUactivation(HiddenLayer *hiddenLayer, size_t n, size_t x) {
    for (size_t i = 0; i < n; i++) {
        if (hiddenLayer -> preActivationVector[i] > 0) {
            continue;
        }

        hiddenLayer -> preActivationVector[i] = 0;
    }
}

void linearOutputActivation(OutputLayer *outputLayer, size_t n, size_t x) {
    HiddenLayer<n, x> hiddenLayer = outputLayer -> hiddenLayer;
    for (size_t i = 0; i < n; i++) {
        if (i == n - 1) {
            outputLayer -> outputActivationValue += outputLayer -> bias;
            break;
        }

        outputLayer -> outputActivationValue +=
            hiddenLayer -> activationVector[i] * hiddenLayer -> weights[i];
    }
}
