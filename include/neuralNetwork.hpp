#include <stddef.h>

/*
    n refers to the number of input variables this layer
    will receive.
*/
template<size_t n> 
struct InputLayer {
    float inputs[n];

    /*
        These inputs must be ordered in sequential order.
    */
    InputLayer(float *inputs) {
        this -> inputs = inputs;  
    }
};

/*
    n refers to the number of input variables this layer
    will receive.
*/
template<size_t n>
struct Neuron {
    float inputs[n];  
    float weights[n - 1]; 
    float bias;

    Neuron(float *inputs, float *weights, float bias) {
        this -> inputs  = inputs;
        this -> weights = weights;
        this -> bias    = bias;
    }

    float weightedSum() {
        float sum = 0;
        for (size_t i = 0; i < n; i++) {
            if (i == n - 1) {
                sum += bias;     
                break;
            }

            sum += inputs[i] * weights[i];  
        }

        return sum;
    }
};

/*
    n refers to the number of neurons this layer
    will receive.

    x refers to the number of inputs each neuron will receive.
*/
template<size_t n, size_t x>
struct HiddenLayer {
    Neuron<x> neurons[n];
    float preActivationVector[n];
    float activationVector[n];

    HiddenLayer(Neuron<x> *neurons) {
        this -> neurons = neurons;
    }

    void computePreActivationVector() {
        for (size_t i = 0; i < n; i++) {
            preActivationVector[i] = neurons[i].weightedSum();
        }   
    }

    void applyActivationFunction(void (*activationFunction)(HiddenLayer, int, int)) {
        activationFunction(this, n, x);
    }
};

/*
    n refers to the number of neurons this layer
    will receive.

    x refers to the number of inputs each neuron will receive.
*/
template<size_t n, size_t x>
struct OutputLayer {
    HiddenLayer<n, x> hiddenLayer;
    float weights[n];
    float bias;
    float outputActivationValue;
    
    OutputLayer(HiddenLayer<n, x> hiddenLayer) {
        this -> hiddenLayer = hiddenLayer;
    }

    void computeOutputActivation() {
        
    }
};

struct NeuralNetwork {


    
};
