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
};

Matrix hadamardProduct(Matrix A, Matrix B);

Matrix matrixMultiplication(Matrix A, Matrix B);
