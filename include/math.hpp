#include <stddef.h>
#include <vector>

namespace m {
    struct Matrix {
        size_t rows;
        size_t columns;    
        size_t size;
        std::vector<double> matrix;

        Matrix() {
            rows    = 0;
            columns = 0;
            size    = 0;
        }
    
        Matrix(size_t rows, size_t columns, const std::vector<double>& M)
            : matrix(M)
        {
            this -> rows = rows;
            this -> columns = columns;
            this -> size = rows * columns;
        }

        Matrix(size_t rows, size_t columns)
            : matrix(rows * columns, 0.0f)
        {
            this -> rows    = rows;
            this -> columns = columns;
            this -> size    = rows * columns;
        }

    };

    struct Vector {
        double* elements;
        size_t size;  

        Vector() {
        
        }

        ~Vector() {
            delete[] elements;
        }

        Vector(size_t size) {
            this -> size = size;
            elements = new double[size] {0};
        }

        Vector(double* elements, size_t size) {
            this -> elements = elements;
            this -> size = size;
        }
    };

    Matrix hadamardProduct(Matrix A, Matrix B);

    Matrix matrixMultiplication(Matrix A, Matrix B);

    double dotProduct(Vector A, Vector B);

    Matrix outerProduct(const Matrix& A, const Matrix& B);

    Matrix addMatrices(Matrix A, Matrix B);

    Matrix subtractMatrices(Matrix A, Matrix B);

    Matrix transpose(Matrix A);

    std::vector<size_t> getEntry(Matrix A, size_t index);

    Matrix diagonal(Vector A);

    Matrix applyReLUtoWeightedSumMatrix(Matrix A);

    Matrix applySigmoidToWeightedSumMatrix(Matrix A);

    double sigmoidFunction(double x);

    Matrix applyDerivativeSigmoidWeightedSum(Matrix A);

    Matrix applyDerivativeReLUWeightedSum(Matrix A);

    Matrix squareEntries(Matrix A);
}

