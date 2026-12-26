#include <cmath>
#include "math.hpp"
#include <assert.h>
#include <iostream>


Matrix hadamardProduct(Matrix A, Matrix B) {
    assert(A.rows    == B.rows);
    assert(A.columns == B.columns);

    Matrix result = Matrix(A.rows, A.columns, nullptr);
    double* matrix = new double[A.size];
     
    for (size_t i = 0; i < A.size; i++) {
        matrix[i] = A.matrix[i] * B.matrix[i];
    }

    result.matrix = matrix;
    return result;
}

/*
    We need to test whether we can multiply a matrix with another
    matrix which is js really a vector.
*/
Matrix matrixMultiplication(Matrix A, Matrix B) {
    assert(A.columns == B.rows);

    size_t resultRows    = A.rows;
    size_t resultColumns = B.columns;
    Matrix result = Matrix(resultRows, resultColumns, nullptr);

    /*
        This is a work around to the error of not
        being able to intilise a variable-sized object.
    */
    double* matrixResult = new double[resultRows * resultColumns] {0}; 

    for (size_t i = 0; i < A.rows; i++) {
        for (size_t j = 0; j < B.columns; j++) {
            float sum = 0;

            for (size_t k = 0; k < A.columns; k++) {
                sum += static_cast<double>(A.matrix[i * A.columns + k]) *
                       static_cast<double>(B.matrix[k * B.columns + j]);
            }

            matrixResult[i * result.columns + j] = sum;
        }
    }

    result.matrix = matrixResult;

    return result;
}

double dotProduct(Vector A, Vector B) {
    double result = 0;
    
    for (size_t i = 0; i < std::min(A.size, B.size); i++) {
        result += A.elements[i] * B.elements[i];
    }

    return result;
}

Matrix outerProduct(const Matrix& A, const Matrix& B) {
    Matrix result = Matrix(A.size, B.size, nullptr);
    double* resultMatrix = new double[result.size] {0};

    for (size_t i = 0; i < A.size; i++) {
        for (size_t j = 0; j < B.size; j++) {
            /*
                Why when I call A.matrix[i] and B.matrix[j] I get 0's?
            */
            resultMatrix[i * result.columns + j] = (double) A.matrix[i] * (double) B.matrix[j];           
            //std::cerr << "A[i]" << A.matrix[i] << std::endl;
            //std::cerr << "B[j]" << B.matrix[j] << std::endl;
        }
    }

    result.matrix = resultMatrix;
    return result;
}

Matrix addMatrices(Matrix A, Matrix B) {
    assert(A.rows    == B.rows);
    assert(A.columns == B.columns);

    double* resultMatrix = new double[A.rows * A.columns];    
    Matrix result = Matrix(A.rows, A.columns, resultMatrix);
    
    for (size_t i = 0; i < A.size; i++) {
        resultMatrix[i] = A.matrix[i] + B.matrix[i];
    }

    return result;
}

Matrix subtractMatrices(Matrix A, Matrix B) {
    assert(A.rows    == B.rows);
    assert(A.columns == B.columns);

    double* resultMatrix = new double[A.rows * A.columns];    
    Matrix result = Matrix(A.rows, A.columns, resultMatrix);
    
    for (size_t i = 0; i < A.size; i++) {
        resultMatrix[i] = (double) A.matrix[i] - (double) B.matrix[i];
    }

    return result;
}

/*
    Returns an array of size two, where
    the 0th index represents the row number,
    and the 1th index represents the column
    number.

    Come back to optimise this, as we shouldnt
    be allocating this much to the heap.

    It seems redundant and like a waste of memory.
    We also have to deal with freeing this memory later
    if we stick to this strategy.
*/
size_t* getEntry(Matrix A, size_t index) {
    size_t* result = new size_t[2] {0};

    size_t row    = (index) /  A.columns;
    size_t column = (index) % A.columns;

    result[0] = row;
    result[1] = column;

    return result;
}

Matrix transpose(Matrix A) {
    double* resultMatrix = new double[A.size] {0};
    Matrix result = Matrix(A.columns, A.rows, resultMatrix);

    for (size_t i = 0; i < A.size; i++) {
        size_t* entry = getEntry(A, i);        
        resultMatrix[entry[1] * result.columns + entry[0]] = A.matrix[i];
        delete entry;
    }

    return result;
}

Matrix diagonal(Vector A) {
    double* resultMatrix = new double[A.size * A.size] {0};
    Matrix result = Matrix(A.size, A.size, resultMatrix);

    for (size_t i = 0; i < A.size; i++) {
        resultMatrix[i * result.columns + i] = A.elements[i];
    }

    return result;
}

Matrix applyReLUtoWeightedSumMatrix(Matrix A) {
    Matrix result = Matrix(A.rows, A.columns);
    
    for (size_t i = 0; i < A.size; i++) {
        if (A.matrix[i] < 0) {
            result.matrix[i] = (double) 0.0;        
        } else {
            result.matrix[i] = A.matrix[i];
        }
    }

    return result;
}

Matrix applySigmoidToWeightedSumMatrix(Matrix A) {
    Matrix result = Matrix(A.size, 1);

    for (size_t i = 0; i < A.size; i++) {
        result.matrix[i] =  (double) (1.0 / (1.0 + std::exp(-A.matrix[i])));
    }

    return result;
}

double sigmoidFunction(double x) {
    return (double) 1.0 / (1.0 + (double) std::exp(-x));    
}

Matrix applyDerivativeSigmoidWeightedSum(Matrix A) {
    Matrix result = Matrix(A.size, 1);

    for (size_t i = 0; i < A.size; i++) {
        result.matrix[i] = (float) sigmoidFunction(A.matrix[i]) * (float) (1.0 - sigmoidFunction(A.matrix[i]));
    }

    return result;
}



Matrix applyDerivativeReLUWeightedSum(Matrix A) {
    Matrix result = Matrix(A.size, 1);

    for (size_t i = 0; i < A.size; i++) {
        if (A.matrix[i] > 0) {
            result.matrix[i] = (float) 1.0;
        } else {
            result.matrix[i] = (float) 0.0;
        }
    }

    return result;
}

Matrix squareEntries(Matrix A) {
    Matrix result = Matrix(A.rows, A.columns);

    for (size_t i = 0; i < A.size; i++) {
        result.matrix[i] = A.matrix[1] * A.matrix[i];
    }

    return result;
}
