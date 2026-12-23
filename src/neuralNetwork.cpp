#include "neuralNetwork.hpp"
#include "math.hpp"

NeuronHidden* feedImageToHiddenLayer(uint8_t* x1) {
    NeuronHidden* hiddenLayer = new NeuronHidden[NEURONS_HIDDEN_LAYER];

    for (size_t i = 0; i < NEURONS_HIDDEN_LAYER; i++) {
        NeuronHidden neuron = NeuronHidden(i, x1, 784);
        hiddenLayer[i] = neuron;
    }

    return hiddenLayer;
}

NeuronOuter* feedA1ToOuterLayer(Vector a1) {
    NeuronOuter* outerLayer = new NeuronOuter[NEURONS_OUTER_LAYER];

    for (size_t i = 0; i < NEURONS_OUTER_LAYER; i++) {
        NeuronOuter neuron = NeuronOuter(i, a1, i);
        outerLayer[i] = neuron;
    }
}
