#include "math.hpp"
#include <assert.h>
#include <iostream>

Matrix hadamardProduct(Matrix A, Matrix B) {
    assert(A.rows    == B.rows);
    assert(A.columns == B.columns);

    Matrix result = Matrix(A.rows, A.columns, nullptr);
    float* matrix = new float[A.size];
     
    for (size_t i = 0; i < A.size; i++) {
        matrix[i] = A.matrix[i] * B.matrix[i];
    }

    result.matrix = matrix;
    return result;
}

Matrix matrixMultiplication(Matrix A, Matrix B) {
    assert(A.columns == B.rows);

    size_t resultRows    = A.rows;
    size_t resultColumns = B.columns;
    Matrix result = Matrix(resultRows, resultColumns, nullptr);

    /*
        This is a work around to the error of not
        being able to intilise a variable-sized object.
    */
    float* matrixResult = new float[resultRows * resultColumns] {0}; 

    for (size_t i = 0; i < A.rows; i++) {
        for (size_t j = 0; j < B.columns; j++) {
            size_t sum = 0;

            for (size_t k = 0; k < A.columns; k++) {
                sum += A.matrix[i * A.columns + k] * B.matrix[k * B.columns + j];
            }

            matrixResult[i * result.columns + j] = sum;
        }
    }

    result.matrix = matrixResult;

    return result;
}

float dotProduct(Vector A, Vector B) {
    float result = 0;
    
    for (size_t i = 0; i < std::min(A.size, B.size); i++) {
        result += A.elements[i] * B.elements[i];
    }

    return result;
}

/*
    The result matrix will have B.size columns
    and A.size rows.
*/
Matrix outerProduct(Matrix A, Matrix B) {
    Matrix result = Matrix(A.size, B.size, nullptr);
    float* resultMatrix = new float[result.size];

    for (size_t row = 0; row < result.rows; row++) {
        for (size_t column = 0; row < result.columns; column++) {
                      
        }
    }

}
