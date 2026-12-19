#include "math.hpp"
#include <assert.h>
#include <iostream>

void testHadamardProduct() {
    float matrixA[5] = {1, 2, 3, 4, 5};
    float matrixB[5] = {2, 2, 2, 2, 2};

    Matrix resultA = Matrix(1, 5, matrixA);
    Matrix resultB = Matrix(1, 5, matrixB);

    
    Matrix result = hadamardProduct(resultA, resultB);
    float expected[5] = {2, 4, 6, 8, 10};


    for (size_t i = 0; i < 5; i++) {
        assert(result.matrix[i] == expected[i]);
    }
}

void testMatrixMultiplication() {
    float matrixA[9] = {4, 3, 1, 2, 5, 6, 1, 2, 3};
    float matrixB[3] = {1, 4, 5};

    Matrix resultA = Matrix(3, 3, matrixA);
    Matrix resultB = Matrix(3, 1, matrixB);

    float expected[3] = {21, 52, 24};
    Matrix result = matrixMultiplication(resultA, resultB);
    
    for (size_t i = 0; i < 3; i++) {
        assert(result.matrix[i] == expected[i]);
    }
}

void testDotProduct() {
    float elementsA[4] = {1, 2, 3, 4};
    Vector A = Vector(elementsA, 4);

    float elementsB[3] = {2, 2, 2};
    Vector B = Vector(elementsB, 3);

    float expected = 12;
    float result = dotProduct(A, B);

    assert(expected == result);
}

int main(void) {
    testHadamardProduct();
    testMatrixMultiplication();
    testDotProduct();
    
    return 1;
}
