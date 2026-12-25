#include <stddef.h>

struct Matrix {
    size_t rows;
    size_t columns;    
    size_t size;
    float* matrix;

    Matrix() {
        rows    = 0;
        columns = 0;
        size    = 0;
        matrix  = nullptr;
    }
    
    Matrix(size_t rows, size_t columns, float* matrix) {
        this -> rows    = rows;
        this -> columns = columns;
        this -> size    = rows * columns;
        this -> matrix  = matrix;
    }

    Matrix(size_t rows, size_t columns) {
        this -> rows    = rows;
        this -> columns = columns;
        this -> size    = rows * columns;
        matrix = new float[rows * columns]{0.0f};
    }
};

struct Vector {
    float* elements;
    size_t size;  

    Vector() {
        
    }

    Vector(size_t size) {
        this -> size = size;
        elements = new float[size] {0};
    }

    Vector(float* elements, size_t size) {
        this -> elements = elements;
        this -> size = size;
    }
};

Matrix hadamardProduct(Matrix A, Matrix B);

Matrix matrixMultiplication(Matrix A, Matrix B);

float dotProduct(Vector A, Vector B);

Matrix outerProduct(Matrix A, Matrix B);

Matrix addMatrices(Matrix A, Matrix B);

Matrix subtractMatrices(Matrix A, Matrix B);

Matrix transpose(Matrix A);

size_t* getEntry(Matrix A, size_t index);

Matrix diagonal(Vector A);

Matrix applyReLUtoWeightedSumMatrix(Matrix A);

Matrix applySigmoidToWeightedSumMatrix(Matrix A);

float sigmoidFunction(float x);

Matrix applyDerivativeSigmoidWeightedSum(Matrix A);

Matrix applyDerivativeReLUWeightedSum(Matrix A);

Matrix squareEntries(Matrix A);
