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

void testOuterProduct() {
    float matrixA[4] = {2, 1, 3, 4};
    float matrixB[4] = {1, 2, 1, 1};

    Matrix A = Matrix(2, 2, matrixA);
    Matrix B = Matrix(2, 2, matrixB);

    Matrix result = outerProduct(A, B);
    float expected[16] = {2, 4, 2, 2, 1, 2, 1, 1, 3, 6, 3, 3, 4, 8, 4, 4};
    
    assert(result.columns = B.size);
    assert(result.rows = A.size);

    for (size_t i = 0; i < result.size; i++) {
        assert(expected[i] == result.matrix[i]);
    }
}

void testAddMatrices() {
    float matrixA[4] = {2, 1, 3, 4};
    float matrixB[4] = {1, 2, 1, 1};

    Matrix A = Matrix(2, 2, matrixA);
    Matrix B = Matrix(2, 2, matrixB);

    Matrix result = addMatrices(A, B);
    float expected[4] = {3, 3, 4, 5};

    for (size_t i = 0; i < A.size; i++) {
        assert(result.matrix[i] == expected[i]);
    }
}

void testSubtractMatrices() {
    float matrixA[4] = {2, 1, 3, 4};
    float matrixB[4] = {1, 2, 1, 1};

    Matrix A = Matrix(2, 2, matrixA);
    Matrix B = Matrix(2, 2, matrixB);

    Matrix result = subtractMatrices(A, B);
    float expected[4] = {1, -1, 2, 3};

    for (size_t i = 0; i < A.size; i++) {
        assert(result.matrix[i] == expected[i]);
    }
}

void testGetEntry() {
    float matrixA[9] = {4, 5, 6, 2, 1, 3, 5, 5, 2};
    Matrix A = Matrix(3, 3, matrixA);

    size_t expected[2] = {1, 0};
    size_t* result = getEntry(A, 3);
    
    for (size_t i = 0; i < 2; i++) {
        assert(expected[i] == result[i]);
    }
}

void testTranspose() {
    float matrixA[4] = {2, 1, 3, 4};
    Matrix A = Matrix(2, 2, matrixA);

    float expected[4] = {2, 3, 1, 4};
    Matrix result = transpose(A);    

    for (size_t i = 0; i < A.size; i++) {
        assert(expected[i] == result.matrix[i]);
    }
}

void testDiagonal() {
    float elements[4] = {2, 1, 3, 4};
    Vector vector = Vector(elements, 4);

    Matrix result = diagonal(vector);
    assert(result.columns == 4);
    assert(result.rows    == 4);

    float expected[16] = {2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4};

    for (size_t i = 0; i < result.size; i++) {
        assert(result.matrix[i] == expected[i]);
    }
}

void testingWeightedBatchCalculation() {
    float elementsOne[3] = {1, 3, 4};
    Matrix x = Matrix(1, 3, elementsOne);

    float elementsTwo[9] = {1, 3, 4, 2, 4, 1, 3, 4, 7};
    Matrix w = Matrix(3, 3);
    w.matrix = elementsTwo;

    Matrix result = matrixMultiplication(x, w);

    for (size_t i = 0; i < 3; i++) {
        std::cout << result.matrix[i] << std::endl;
    } 

}

int main(void) {
    testHadamardProduct();
    testMatrixMultiplication();
    testDotProduct();
    testOuterProduct();
    testAddMatrices();
    testSubtractMatrices();
    testGetEntry();
    testTranspose();
    testDiagonal();
    testingWeightedBatchCalculation();
    
    return 1;
}
